"""Tests for step 6 -- OCR preprocessing (always) and Tesseract reads (if installed)."""

from __future__ import annotations

import numpy as np
import pytest

from license_plate_restoration.degradation import downsample
from license_plate_restoration.ocr import (
    BLACKLIST,
    OCRConfig,
    crop_interior,
    pad_constant,
    prepare_line,
    read_character,
    read_line,
    resize_bilinear,
    tesseract_available,
    to_dark_on_light,
)
from license_plate_restoration.renderer import render_plate

needs_tesseract = pytest.mark.skipif(not tesseract_available(),
                                     reason="tesseract / pytesseract not installed")


@pytest.fixture(scope="module")
def plate() -> np.ndarray:
    return render_plate("MH 12 AB 3456")


# --------------------------------------------------------------------------- #
# NumPy preprocessing
# --------------------------------------------------------------------------- #
def test_synthetic_crop_is_just_inside_the_frame(plate: np.ndarray) -> None:
    inner = crop_interior(plate, "synthetic")
    assert inner.shape == (76, 316)
    # frame removed: the outer rows/cols of the crop are white plate, not black
    assert inner[0].min() == 1.0 and inner[-1].min() == 1.0
    assert inner[:, 0].min() == 1.0 and inner[:, -1].min() == 1.0
    # one px further out is the black frame
    assert plate[9, 50] == 0.0 and plate[10, 50] == 1.0


def test_crop_scales_with_factor(plate: np.ndarray) -> None:
    small = downsample(plate, 2)                       # 48 x 168
    assert crop_interior(small, "synthetic", 2).shape == (38, 158)   # ceil(10/2) = 5
    ccpd = np.zeros((46, 128), dtype=np.float32)
    assert crop_interior(ccpd, "ccpd_base", 2).shape == (38, 120)    # ceil(8/2) = 4
    assert crop_interior(ccpd, "ccpd_base", 2, inset=2).shape == (36, 118)
    with pytest.raises(ValueError):
        crop_interior(np.zeros((10, 10)), "synthetic")


def test_resize_bilinear_matches_opencv() -> None:
    cv2 = pytest.importorskip("cv2")
    img = np.random.default_rng(1).random((23, 57)).astype(np.float32)
    for shape in ((64, 150), (46, 114), (12, 30)):
        ours = resize_bilinear(img, *shape)
        ref = cv2.resize(img, shape[::-1], interpolation=cv2.INTER_LINEAR)  # tests only
        assert np.abs(ours - ref).max() < 1e-5


def test_resize_identity_and_constant() -> None:
    img = np.random.default_rng(2).random((8, 9)).astype(np.float32)
    assert np.allclose(resize_bilinear(img, 8, 9), img)
    assert np.allclose(resize_bilinear(np.full((5, 7), 0.3), 20, 33), 0.3)


def test_pad_constant() -> None:
    img = np.zeros((3, 4), dtype=np.float32)
    out = pad_constant(img, 2, 1.0)
    assert out.shape == (7, 8) and out[2:5, 2:6].max() == 0.0
    assert out.sum() == 7 * 8 - 12
    assert np.array_equal(pad_constant(img, 0), img)


def test_polarity_makes_text_dark(plate: np.ndarray) -> None:
    inner = crop_interior(plate, "synthetic")
    assert np.array_equal(to_dark_on_light(inner), inner)                  # already dark text
    assert np.allclose(to_dark_on_light(1.0 - inner), inner)               # CCPD-like flips


def test_prepare_line_output(plate: np.ndarray) -> None:
    out = prepare_line(plate, "synthetic", 1, OCRConfig(target_height=64, border=10))
    assert out.dtype == np.uint8
    assert out.shape[0] == 64 + 20
    assert (out[:10] == 255).all() and (out[:, -10:] == 255).all()
    with pytest.raises(ValueError):
        prepare_line(plate, "synthetic", 1, OCRConfig(morphology="open"))   # needs binarize
    binary = prepare_line(plate, "synthetic", 1,
                          OCRConfig(target_height=None, binarize=True, morphology="close"))
    assert set(np.unique(binary)) <= {0, 255}


def test_blacklist_keeps_the_scored_alphabet_and_space() -> None:
    assert not set(BLACKLIST) & set("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ")
    assert set("abcxyz.-·"[:-1]) <= set(BLACKLIST)


# --------------------------------------------------------------------------- #
# Tesseract (skipped when not installed)
# --------------------------------------------------------------------------- #
@needs_tesseract
def test_reads_a_clean_synthetic_plate(plate: np.ndarray) -> None:
    res = read_line(plate, "synthetic")
    assert res.text == "MH12AB3456"
    assert 50.0 < res.confidence <= 100.0
    assert len(res.char_confidences) == len(res.text)
    assert res.confidence == min(res.char_confidences)
    assert res.word_confidence == min(res.word_confidences) > 50.0


@needs_tesseract
def test_reads_a_clean_plate_at_factor_two(plate: np.ndarray) -> None:
    assert read_line(downsample(plate, 2), "synthetic", 2).text == "MH12AB3456"


@needs_tesseract
def test_blank_plate_quirk_is_caught_by_word_confidence_only() -> None:
    """Known instrument quirk, pinned: on an all-white image Tesseract 5.4
    (LSTM, psm 7) hallucinates a short string ("OO").  Its character
    confidences look fine; only the word confidence (0) flags it.  This is
    why both confidences are kept."""
    res = read_line(np.ones((96, 336), dtype=np.float32), "synthetic")
    assert len(res.text) <= 2
    assert res.word_confidence == 0.0
    assert res.confidence > 50.0


def test_ccpd_confidence_covers_only_the_last_six_characters() -> None:
    """Pure bookkeeping on a hand-made hOCR result; no Tesseract needed."""
    from license_plate_restoration.ocr import _result
    words = [(0.0, [("G", 10.0), ("A", 90.0), ("4", 80.0)]),
             (0.0, [("9", 99.0), ("9", 99.0), ("8", 99.0), ("4", 95.0), ("\\", 5.0)])]
    res = _result(words, 6, None)
    assert res.text == "GA49984"                 # backslash dropped by normalisation
    assert res.char_confidences == (10.0, 90.0, 80.0, 99.0, 99.0, 99.0, 95.0)
    assert res.confidence == 80.0                # min over A49984, not the "G"
    assert _result(words, None, None).confidence == 10.0
    assert res.word_confidence == 0.0


@needs_tesseract
def test_character_mode_reads_a_single_glyph(plate: np.ndarray) -> None:
    from license_plate_restoration.binarizer import binarize, segment_characters
    crops = segment_characters(binarize(plate))
    assert len(crops) == 10
    # uint8 crops are ink-majority; they must not be inverted
    assert "".join(read_character(c).text for c in crops) == "MH12AB3456"


def test_frozen_configs_match_the_gate_selection() -> None:
    import json
    from dataclasses import asdict
    from pathlib import Path
    from license_plate_restoration.ocr import CCPD_CONFIG, SYNTHETIC_CONFIG, config_for
    path = Path(__file__).resolve().parents[1] / "experiments/results/ocr/ocr_config.json"
    if not path.exists():
        pytest.skip("gate has not been run")
    chosen = json.loads(path.read_text())
    assert asdict(SYNTHETIC_CONFIG) == chosen["synthetic"]
    assert asdict(CCPD_CONFIG) == chosen["ccpd_base"]
    assert config_for("ccpd_blur") is CCPD_CONFIG and config_for("synthetic") is SYNTHETIC_CONFIG


@needs_tesseract
def test_character_mode_reads_a_whole_plate(plate: np.ndarray) -> None:
    from license_plate_restoration.ocr import read_by_characters
    res = read_by_characters(plate)
    assert res.text == "MH12AB3456"
    assert len(res.char_confidences) == len(res.text)
    assert len(res.words) == 10                    # one read per segmented glyph
