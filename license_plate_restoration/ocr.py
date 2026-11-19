"""Step 6 -- reading a (restored) plate with Tesseract.

Tesseract is the *measuring instrument*, not part of the restoration: every
restoration method is scored by how well the same fixed OCR reads its output.
So the preprocessing here is frozen once (chosen on clean plates of the
tuning split, see ``experiments/run_ocr_gate.py``) and applied identically to
every method and to the clean baseline.

Pipeline for a line read (:func:`read_line`):

1. **Crop** to the plate interior (:func:`crop_interior`).  Synthetic plates:
   just inside the 2 px black frame, which otherwise sits ~3 px from the
   glyphs and is read as ``I``/``1``.  CCPD plates: inside the 8 px grey
   margin.  The crop scales with the downsample factor.
2. **Polarity**: make the text dark on light (:func:`to_dark_on_light`).
   CCPD plates are white text on blue (dark in grey), Tesseract wants black
   on white.  Decided per image with Otsu: the smaller class is the ink.
3. Optional **binarisation** (team Otsu, ``binarizer.binarize``) and
   **morphology** (team opening / closing).
4. **Upscale** (bilinear, NumPy) so the plate interior is
   ``target_height`` px tall -- Tesseract's LSTM likes glyphs ~30-40 px.
5. **White border** of ``border`` px (NumPy) -- Tesseract segments badly
   when ink touches the image edge.
6. ``tesseract --oem 1 --psm <psm>`` (LSTM; 7 = single line, 13 = raw
   line) with hOCR output and ``hocr_char_boxes=1``, so every character
   comes back with its own confidence.

Confidence.  ``OCRResult.confidence`` is the **minimum per-character
confidence over the characters that are scored** (all of them for
synthetic plates; the last 6 alphanumerics for CCPD).  Tesseract's
word-level confidence was tried first and is unusable on CCPD: the
province glyph is read as junk (``G``, ``R``, a replacement char) glued
to the first word, and the word confidence collapses to 0 even when every
scored character is at 73-99 (median word confidence on clean CCPD test
plates: 0).  Scoring drops that glyph, so the confidence must drop it too.

The word confidence is still returned (:attr:`OCRResult.word_confidence`)
because it catches one failure the character confidences miss: on an
all-white image Tesseract hallucinates ``OO`` with character confidences
~83 but word confidence 0.  Which of the two drives the outcome classifier
is decided on *degraded* tuning plates in step 7 (clean plates have almost
no failures to rank).

Character set.  The obvious ``tessedit_char_whitelist=A-Z0-9`` breaks the
LSTM engine on Tesseract 5.4: space is not in the list, so the whole line
comes back as one "word" with confidence **0** (measured: ``AR07AE8132``,
conf 0, against four words at 95-96 without it).  The equivalent
restriction is done the other way round: ASCII punctuation and lowercase
are *blacklisted* (space stays allowed), and :func:`normalize_text` drops
whatever else survives (the double quote, single quote and backslash, which
cannot be passed on the command line, and non-ASCII symbols).

Only NumPy is used for the image operations; ``pytesseract`` is imported
lazily so the package imports without it.
"""

from __future__ import annotations

import os
import re
import shutil
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from license_plate_restoration.binarizer import binarize, closing, opening, otsu_threshold, square_kernel
from license_plate_restoration.renderer import BORDER_PX, MARGIN
from license_plate_restoration.scoring import CCPD_SCORED_CHARS, normalize_text

WHITELIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"      # the alphabet scored
# Everything printable-ASCII outside A-Z0-9 and space, minus the three
# characters that cannot survive pytesseract's shlex-split config string.
BLACKLIST = "!#$%&()*+,-./:;<=>?@[]^_`{|}~abcdefghijklmnopqrstuvwxyz"
SYNTHETIC_INTERIOR = MARGIN + BORDER_PX      # 10 px: grey margin + black frame
CCPD_INTERIOR = 8                             # grey margin added by ccpd_loader
_WINDOWS_TESSERACT = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


@dataclass(frozen=True)
class OCRConfig:
    """Frozen preprocessing for line reads (selected on the tuning split).

    target_height:
        Height in px of the cropped plate after upscaling; ``None`` keeps the
        native size.  Defining the scale by the *output* height (not a fixed
        factor) gives factor-1 and factor-2 plates the same glyph size.
    border:
        White padding in px added on every side after upscaling.
    crop:
        Crop to the plate interior (frame / margin removed).
    inset:
        Extra px removed inside the crop, at full resolution (scaled with the
        downsample factor like the crop itself).
    binarize:
        Otsu-binarise (team ``binarize``) before upscaling.
    stretch:
        Min-max contrast stretch to ``[0, 1]`` after cropping (CCPD plates
        span only ~0.15-0.6 in grey).
    morphology:
        ``None``, ``"open"`` or ``"close"`` with a 3x3 square (binary only).
    psm:
        Tesseract page-segmentation mode (7 = single text line).
    """

    target_height: int | None = 64
    border: int = 10
    crop: bool = True
    inset: int = 0
    stretch: bool = False
    binarize: bool = False
    morphology: str | None = None
    psm: int = 7


DEFAULT_CONFIG = OCRConfig()

# Frozen per-source settings, selected on the clean *tuning* plates by
# experiments/run_ocr_gate.py (coordinate descent, objective = mean character
# accuracy over factors 1 and 2) and copied here from
# experiments/results/ocr/ocr_config.json.  Do not retune on test plates.
SYNTHETIC_CONFIG = OCRConfig(target_height=64, border=10, crop=True, inset=0,
                             stretch=False, binarize=False, morphology=None, psm=7)
CCPD_CONFIG = OCRConfig(target_height=100, border=5, crop=True, inset=6,
                        stretch=True, binarize=False, morphology=None, psm=13)


def config_for(source: str) -> OCRConfig:
    """The frozen OCR setting for ``"synthetic"`` or any ``"ccpd_*"`` source."""
    return CCPD_CONFIG if source.startswith("ccpd") else SYNTHETIC_CONFIG


@dataclass
class OCRResult:
    """Output of :func:`read_line` / :func:`read_character`.

    raw_text:
        Words joined by spaces, exactly as Tesseract returned them.
    text:
        :func:`scoring.normalize_text` of ``raw_text`` (``A-Z0-9`` only).
    confidence:
        Min per-character confidence in ``[0, 100]`` over the scored
        characters (see module docstring); ``0`` when nothing was read.
    char_confidences:
        One confidence per character of ``text`` (aligned index by index).
    words, word_confidences:
        Raw words and Tesseract's own word confidences.
    """

    raw_text: str
    text: str
    confidence: float
    char_confidences: tuple[float, ...] = ()
    words: tuple[str, ...] = ()
    word_confidences: tuple[float, ...] = ()
    image: np.ndarray | None = field(default=None, repr=False)

    @property
    def word_confidence(self) -> float:
        """Min of Tesseract's word confidences (``0`` when nothing was read)."""
        return float(min(self.word_confidences)) if self.word_confidences else 0.0


# --------------------------------------------------------------------------- #
# Tesseract discovery
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def tesseract_cmd() -> str | None:
    """Path of the tesseract binary: ``$TESSERACT_CMD``, ``PATH``, then the
    default Windows install location (a fresh install is not on the PATH of
    shells that were already open)."""
    for candidate in (os.environ.get("TESSERACT_CMD"), shutil.which("tesseract"),
                      _WINDOWS_TESSERACT):
        if candidate and os.path.isfile(candidate):
            return candidate
    return None


def tesseract_available() -> bool:
    try:
        import pytesseract  # noqa: F401
    except ImportError:
        return False
    return tesseract_cmd() is not None


def _pytesseract():
    import pytesseract
    cmd = tesseract_cmd()
    if cmd is None:
        raise RuntimeError("tesseract binary not found; install it or set TESSERACT_CMD")
    pytesseract.pytesseract.tesseract_cmd = cmd
    return pytesseract


# --------------------------------------------------------------------------- #
# Image preparation (NumPy only)
# --------------------------------------------------------------------------- #
def crop_interior(img: np.ndarray, source: str, factor: int = 1, inset: int = 0) -> np.ndarray:
    """Remove the margin (and, for synthetic plates, the black frame).

    ``source`` is ``"synthetic"`` or anything starting with ``"ccpd"``.  The
    full-resolution width (10 px synthetic, 8 px CCPD, plus ``inset``) is
    divided by ``factor`` and rounded **up**, so a block that mixes frame and
    interior after decimation is also removed.
    """
    image = np.asarray(img)
    width = (SYNTHETIC_INTERIOR if source == "synthetic" else CCPD_INTERIOR) + int(inset)
    c = -(-width // int(factor))               # ceil division
    rows, cols = image.shape
    if rows <= 2 * c or cols <= 2 * c:
        raise ValueError(f"crop of {c} px leaves nothing of a {image.shape} image")
    return image[c:rows - c, c:cols - c]


def to_dark_on_light(img: np.ndarray) -> np.ndarray:
    """Invert when the ink is light: Otsu split, the smaller class is the ink."""
    image = np.asarray(img, dtype=np.float32)
    if float(image.max() - image.min()) < 1e-6:
        return image                       # flat: no ink to decide on
    cut = otsu_threshold(image)
    bright = int((image > cut).sum())
    return (1.0 - image) if bright < image.size - bright else image


def resize_bilinear(img: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Bilinear resize with half-pixel centres (``cv2.resize`` convention).

    Output pixel ``y`` samples the input at ``(y + 0.5) * in_h / out_h - 0.5``,
    clamped to the image, and blends the 4 neighbours.
    """
    image = np.asarray(img, dtype=np.float64)
    in_h, in_w = image.shape
    ys = np.clip((np.arange(out_h) + 0.5) * in_h / out_h - 0.5, 0, in_h - 1)
    xs = np.clip((np.arange(out_w) + 0.5) * in_w / out_w - 0.5, 0, in_w - 1)
    y0 = np.minimum(np.floor(ys).astype(np.int64), in_h - 2 if in_h > 1 else 0)
    x0 = np.minimum(np.floor(xs).astype(np.int64), in_w - 2 if in_w > 1 else 0)
    y1, x1 = np.minimum(y0 + 1, in_h - 1), np.minimum(x0 + 1, in_w - 1)
    fy, fx = (ys - y0)[:, None], (xs - x0)[None, :]
    top = image[y0][:, x0] * (1 - fx) + image[y0][:, x1] * fx
    bottom = image[y1][:, x0] * (1 - fx) + image[y1][:, x1] * fx
    return (top * (1 - fy) + bottom * fy).astype(np.float32)


def pad_constant(img: np.ndarray, width: int, value: float = 1.0) -> np.ndarray:
    """Surround ``img`` with a ``width``-px constant border."""
    image = np.asarray(img)
    width = int(width)
    if width <= 0:
        return image.copy()
    out = np.full((image.shape[0] + 2 * width, image.shape[1] + 2 * width), value,
                  dtype=image.dtype)
    out[width:-width, width:-width] = image
    return out


def prepare_line(img: np.ndarray, source: str, factor: int = 1,
                 config: OCRConfig = DEFAULT_CONFIG) -> np.ndarray:
    """Steps 1-5 of the module docstring; returns a ``uint8`` image for Tesseract."""
    image = np.clip(np.asarray(img, dtype=np.float32), 0.0, 1.0)
    if config.crop:
        image = crop_interior(image, source, factor, config.inset)
    image = to_dark_on_light(image)
    if config.stretch:
        low, high = float(image.min()), float(image.max())
        if high > low:
            image = (image - low) / (high - low)
    if config.binarize:
        # Polarity is already dark-on-light, so "dark" is the right ink rule.
        binary = binarize(image, polarity="dark", margin=0)
        if config.morphology == "open":
            binary = opening(binary, square_kernel(3))
        elif config.morphology == "close":
            binary = closing(binary, square_kernel(3))
        elif config.morphology is not None:
            raise ValueError(f"unknown morphology {config.morphology!r}")
        image = binary.astype(np.float32) / 255.0
    elif config.morphology is not None:
        raise ValueError("morphology needs binarize=True")
    if config.target_height is not None:
        scale = config.target_height / image.shape[0]
        image = resize_bilinear(image, config.target_height,
                                max(1, int(round(image.shape[1] * scale))))
    image = pad_constant(image, config.border, 1.0)
    return np.round(np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)


# --------------------------------------------------------------------------- #
# Tesseract calls
# --------------------------------------------------------------------------- #
_XHTML = "{http://www.w3.org/1999/xhtml}"


def _title_value(title: str, key: str) -> float:
    match = re.search(rf"{key} ([\d.]+)", title or "")
    return float(match.group(1)) if match else 0.0


def parse_hocr(hocr: bytes | str) -> list[tuple[float, list[tuple[str, float]]]]:
    """``[(word_conf, [(char, char_conf), ...]), ...]`` from Tesseract hOCR.

    Needs ``-c hocr_char_boxes=1`` so every glyph is an ``ocrx_cinfo`` span
    with its own ``x_conf``.
    """
    root = ET.fromstring(hocr)
    words = []
    for span in root.iter(f"{_XHTML}span"):
        if span.get("class") != "ocrx_word":
            continue
        chars = [(c.text or "", _title_value(c.get("title"), "x_conf"))
                 for c in span.iter(f"{_XHTML}span") if c.get("class") == "ocrx_cinfo"]
        if chars:
            words.append((_title_value(span.get("title"), "x_wconf"), chars))
    return words


def _tesseract(image_u8: np.ndarray, psm: int) -> list[tuple[float, list[tuple[str, float]]]]:
    pt = _pytesseract()
    config = (f"--oem 1 --psm {int(psm)} -c hocr_char_boxes=1 "
              f"-c tessedit_char_blacklist={BLACKLIST}")
    return parse_hocr(pt.image_to_pdf_or_hocr(image_u8, extension="hocr", config=config))


def _result(words: list[tuple[float, list[tuple[str, float]]]], scored_tail: int | None,
            image: np.ndarray | None) -> OCRResult:
    """Build an :class:`OCRResult`; ``scored_tail`` = how many trailing
    characters are scored (``None`` = all), which sets the confidence."""
    raw_words, text_chars, confs = [], [], []
    for _, chars in words:
        raw_words.append("".join(c for c, _ in chars))
        for c, conf in chars:
            for kept in normalize_text(c):        # drops non-alphanumerics
                text_chars.append(kept)
                confs.append(conf)
    scored = confs if scored_tail is None else confs[-scored_tail:]
    return OCRResult(raw_text=" ".join(raw_words), text="".join(text_chars),
                     confidence=float(min(scored)) if scored else 0.0,
                     char_confidences=tuple(confs),
                     words=tuple(raw_words),
                     word_confidences=tuple(w for w, _ in words), image=image)


def read_line(img: np.ndarray, source: str, factor: int = 1,
              config: OCRConfig = DEFAULT_CONFIG, keep_image: bool = False) -> OCRResult:
    """Read a whole plate as one text line (``config.psm``).

    ``confidence`` is the minimum over the characters that are *scored* for
    this ``source`` (CCPD: the last 6, see ``scoring.scored_prediction``).
    """
    prepared = prepare_line(img, source, factor, config)
    tail = CCPD_SCORED_CHARS if source.startswith("ccpd") else None
    return _result(_tesseract(prepared, config.psm), tail, prepared if keep_image else None)


def read_character(crop: np.ndarray, pad: int = 6, target_height: int | None = 40) -> OCRResult:
    """Read one segmented glyph (``--psm 10``).

    ``crop`` is a binarised character (``uint8``, ink 0 on 255, as produced
    by ``binarizer.segment_characters``; used as is -- a tight glyph box is
    mostly ink, so the "smaller class is ink" rule would invert it) or a
    float grey crop in ``[0, 1]`` (polarity fixed by
    :func:`to_dark_on_light`).  It is upscaled to ``target_height`` px when
    smaller (factor-2 glyphs are only ~20 px) and padded with ``pad`` px of
    white.
    """
    image = np.asarray(crop)
    if image.dtype == np.uint8:
        image = image.astype(np.float32) / 255.0
    else:
        image = to_dark_on_light(np.clip(image.astype(np.float32), 0.0, 1.0))
    if target_height is not None and image.shape[0] < target_height:
        scale = target_height / image.shape[0]
        image = resize_bilinear(image, target_height, max(1, int(round(image.shape[1] * scale))))
    image = pad_constant(image, pad, 1.0)
    prepared = np.round(np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)
    return _result(_tesseract(prepared, psm=10), None, None)


def read_by_characters(img: np.ndarray, factor: int = 1) -> OCRResult:
    """Character mode: team binarise -> ``segment_characters`` -> one
    ``read_character`` (``--psm 10``) per glyph, left to right.

    Unlike :func:`read_line` this depends on step 5's segmentation, so
    comparing the two separates segmentation errors from recognition errors.
    ``char_confidences`` holds one confidence per character of ``text``;
    ``confidence`` is their mean (the caller re-takes it over the scored
    characters).  ``words`` holds each glyph's raw read.
    """
    from license_plate_restoration.binarizer import segment_characters

    margin = -(-CCPD_INTERIOR // int(factor))     # grey margin at this resolution
    crops = segment_characters(binarize(np.clip(np.asarray(img, dtype=np.float32), 0, 1),
                                        margin=margin))
    texts, chars, confs = [], [], []
    for crop in crops:
        res = read_character(crop)
        texts.append(res.raw_text)
        for c, conf in zip(res.text, res.char_confidences):
            chars.append(c)
            confs.append(conf)
    return OCRResult(raw_text=" ".join(texts), text="".join(chars),
                     confidence=float(np.mean(confs)) if confs else 0.0,
                     char_confidences=tuple(confs), words=tuple(texts),
                     word_confidences=())
