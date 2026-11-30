"""Step 3 -- blind motion-PSF estimation from a single degraded plate.

Given only ``g = D(h * f) + n``, estimate the motion-blur kernel ``h`` by
reading two signatures that linear motion leaves in the spectrum:

* **Angle.**  A motion smear of ``N`` px along a unit direction ``d`` is a
  box along ``d``.  Its transfer function is a sinc of ``f . d`` and vanishes
  on the lines ``f . d = k / N``: parallel dark stripes in ``log|G|`` whose
  *normal* is ``d``.  Rotating the log-spectrum so that ``d`` lies along +x and
  summing over rows integrates along the stripes, so the column profile
  oscillates strongly.  The angle whose projection has the largest variance
  is the blur direction.
* **Length.**  ``log|G| = log|F| + log|H|`` and ``log|H|`` repeats with
  period ``1/N`` along ``d``.  The inverse FFT of the log-spectrum (the
  *cepstrum*) therefore has a negative dip at lag ``N`` along ``d``.

Conventions (frozen, see ``__init__``): angles are degrees CCW from +x with
the direction vector ``(cos t, -sin t)`` in ``(col, row)`` order, because rows
grow downwards.  ``make_motion_psf(length, angle)`` takes a *half*-length: its
kernel is a trapezoid whose flat part is ``2 * length`` px wide, so the
cepstral dip lands at ``2 * length`` and the reported smear is
``2 * length + 1`` px.

Limitation -- it always answers "motion".  The estimator has no notion of
"no blur" or "defocus": it returns the strongest stripe direction and the
deepest cepstral dip in the search range whatever the image.  On the test
plates it invents a median 18 px smear on unblurred plates and 17 px on
pure-defocus plates (factor 1), with confidence (median 1.8-2.0 over all
such plates) inside the range of genuine motion estimates.  Callers that may see non-motion
blur must not trust the kernel without a separate blur-type decision.

Only NumPy (FFT) and the whitelisted OpenCV rotation
(``getRotationMatrix2D`` + ``warpAffine``) are used.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from license_plate_restoration.psf_builder import make_motion_psf

DEFAULT_L_MIN = 3          # smallest cepstral lag searched (px)
DEFAULT_L_MAX = 45         # largest cepstral lag searched (px); grid max is 42
ANGLE_STEP = 1.0           # degrees
_INNER_RADIUS = 4          # spectral bins around DC excluded from the angle score
_NEIGHBOUR_NEAR = 2        # dip depth is measured against lags dip +/- 2..4
_NEIGHBOUR_FAR = 4


@dataclass
class PSFEstimate:
    """Result of :func:`estimate_motion_psf`.

    Attributes
    ----------
    psf:
        ``make_motion_psf(half_length, angle)``; odd-sized, centred, sums to 1.
    half_length:
        Integer ``L`` passed to ``make_motion_psf`` (``round(dip / 2)``).
    smear_length:
        ``2 * half_length + 1`` px, the kernel width along the motion.
    dip_lag:
        Cepstral lag (px) of the dip, before rounding to a half-length.
    angle:
        Blur direction, degrees CCW from +x, in ``[0, 180)``.
    confidence:
        Strength of the stripe signature: z-score of the best angle's
        projection variance against all tested angles,
        ``(max - mean) / std`` of ``angle_scores``.  A sharp, isolated peak
        means clear parallel stripes.  Chosen among four candidates on the
        tuning plates only (experiments/splits.py); on the held-out test
        plates it ranks successes above failures with AUC 0.94 / 0.89 (pure
        motion x1 / x2) and 0.84 / 0.85 (mixed); the cepstral dip depth is
        near chance (0.44-0.60).  It ranks motion estimates against each
        other; it is **not** a blur / no-blur detector (see below).
    dip_depth:
        Local depth of the cepstral dip: mean of the profile 2..4 lags either
        side of the dip, minus the dip value (cepstrum units).  Diagnostic.
    angle_scores, length_profile:
        Diagnostics: projection variance per tested angle, and the cepstrum
        sampled along the estimated direction (index = lag in px).
    """

    psf: np.ndarray
    half_length: int
    smear_length: int
    dip_lag: int
    angle: float
    confidence: float
    dip_depth: float
    angle_scores: np.ndarray = field(repr=False)
    length_profile: np.ndarray = field(repr=False)


# --------------------------------------------------------------------------- #
# Preprocessing
# --------------------------------------------------------------------------- #
def hann_1d(n: int) -> np.ndarray:
    """Symmetric Hann window ``0.5 - 0.5 cos(2 pi k / (n - 1))``, from scratch."""
    n = int(n)
    if n < 1:
        raise ValueError(f"window length must be >= 1, got {n}")
    if n == 1:
        return np.ones(1, dtype=np.float64)
    k = np.arange(n, dtype=np.float64)
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * k / (n - 1))


def hann2d(shape: tuple[int, int]) -> np.ndarray:
    """Separable 2-D Hann window (outer product of two 1-D windows)."""
    rows, cols = shape
    return np.outer(hann_1d(rows), hann_1d(cols))


def padded_size(shape: tuple[int, int]) -> int:
    """Side of the square power-of-two canvas that holds ``shape``."""
    return 1 << int(np.ceil(np.log2(max(shape))))


def preprocess(img: np.ndarray, pad_to: int | None = None) -> np.ndarray:
    """Mean-subtract, Hann-window and zero-pad ``img`` onto a square canvas.

    * Removing the mean kills the huge DC term that would dominate the log.
    * The window suppresses the edge discontinuity, which would otherwise
      draw a bright cross through the spectrum along the axes.
    * Padding to a *square* makes the frequency grid isotropic, so a stripe at
      angle t in the spectrum really is at angle t.  The plates are short and
      wide (96 x 336), so the padding interpolates the vertical frequency axis
      most.
    """
    img = np.asarray(img, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError(f"expected a 2-D image, got shape {img.shape}")
    size = padded_size(img.shape) if pad_to is None else int(pad_to)
    if size < max(img.shape):
        raise ValueError(f"pad_to={size} is smaller than the image {img.shape}")
    canvas = np.zeros((size, size), dtype=np.float64)
    h, w = img.shape
    canvas[:h, :w] = (img - img.mean()) * hann2d(img.shape)
    return canvas


def log_spectrum(img: np.ndarray, pad_to: int | None = None) -> np.ndarray:
    """``fftshift(log(1 + |FFT|))`` of the preprocessed image (origin centred)."""
    return np.fft.fftshift(np.log1p(np.abs(np.fft.fft2(preprocess(img, pad_to)))))


def cepstrum(img: np.ndarray, pad_to: int | None = None) -> np.ndarray:
    """Real cepstrum ``real(IFFT(log(1 + |FFT|)))``, shifted so lag 0 is centred."""
    spectrum = np.log1p(np.abs(np.fft.fft2(preprocess(img, pad_to))))
    return np.fft.fftshift(np.real(np.fft.ifft2(spectrum)))


# --------------------------------------------------------------------------- #
# Angle
# --------------------------------------------------------------------------- #
def estimate_angle(log_spec: np.ndarray,
                   angles: np.ndarray | None = None) -> tuple[float, np.ndarray]:
    """Blur direction from the orientation of the spectral stripes.

    For each candidate ``t`` the log-spectrum is rotated by ``-t`` (clockwise
    by ``t`` on screen) so that a blur direction at ``t`` lands on +x; the
    stripes then run vertically and summing over rows adds them coherently.
    The score is the variance of that column profile.

    Only an annulus is scored: the bins nearest DC carry the plate's own
    low-frequency structure, and the corners of the square would rotate in
    and out of view and bias the score with angle.

    Returns
    -------
    (angle, scores):
        Best angle in ``[0, 180)`` degrees and the score for every candidate.
    """
    spec = np.asarray(log_spec, dtype=np.float64)
    if spec.ndim != 2 or spec.shape[0] != spec.shape[1]:
        raise ValueError(f"log_spec must be square, got {spec.shape}")
    if angles is None:
        angles = np.arange(0.0, 180.0, ANGLE_STEP)
    size = spec.shape[0]
    centre = size / 2.0

    yy, xx = np.mgrid[:size, :size]
    radius = np.hypot(yy - centre, xx - centre)
    annulus = (radius > _INNER_RADIUS) & (radius < centre - 1)
    masked = np.where(annulus, spec - spec[annulus].mean(), 0.0).astype(np.float32)

    scores = np.empty(len(angles), dtype=np.float64)
    for i, theta in enumerate(angles):
        rot = cv2.getRotationMatrix2D((centre, centre), -float(theta), 1.0)
        rotated = cv2.warpAffine(masked, rot, (size, size), flags=cv2.INTER_LINEAR)
        scores[i] = rotated.sum(axis=0).var()
    best = float(angles[int(np.argmax(scores))]) % 180.0
    return best, scores


# --------------------------------------------------------------------------- #
# Length
# --------------------------------------------------------------------------- #
def _sample_along(image: np.ndarray, angle: float, n_max: int) -> np.ndarray:
    """Bilinearly sample ``image`` at lags ``0..n_max`` from its centre along ``angle``.

    Equivalent to rotating the image by ``-angle`` and reading the centre row
    to the right of the origin, without interpolating the whole array.
    """
    size = image.shape[0]
    centre = size // 2                      # fftshift puts lag 0 at index size//2
    theta = np.deg2rad(angle)
    lags = np.arange(n_max + 1, dtype=np.float64)
    xs = centre + lags * np.cos(theta)
    ys = centre - lags * np.sin(theta)
    x0 = np.clip(np.floor(xs).astype(np.int64), 0, size - 2)
    y0 = np.clip(np.floor(ys).astype(np.int64), 0, size - 2)
    fx, fy = xs - x0, ys - y0
    return (image[y0, x0] * (1 - fx) * (1 - fy) + image[y0, x0 + 1] * fx * (1 - fy)
            + image[y0 + 1, x0] * (1 - fx) * fy + image[y0 + 1, x0 + 1] * fx * fy)


def estimate_length(cep: np.ndarray, angle: float, l_min: int = DEFAULT_L_MIN,
                    l_max: int = DEFAULT_L_MAX) -> tuple[int, float, np.ndarray]:
    """Cepstral lag of the motion dip along ``angle``.

    Returns
    -------
    (dip_lag, dip_depth, profile):
        ``dip_lag`` in px within ``[l_min, l_max]``; ``dip_depth`` is the
        local dip depth (see :class:`PSFEstimate`); ``profile[n]`` is the
        cepstrum at lag ``n`` (``0 <= n <= l_max``).
    """
    l_min, l_max = int(l_min), int(l_max)
    if not 1 <= l_min < l_max:
        raise ValueError(f"need 1 <= l_min < l_max, got {l_min}, {l_max}")
    if l_max + _NEIGHBOUR_FAR >= cep.shape[0] // 2 - 1:
        raise ValueError(f"l_max={l_max} too large for a {cep.shape[0]} px cepstrum")
    profile = _sample_along(np.asarray(cep, dtype=np.float64), angle, l_max + _NEIGHBOUR_FAR)
    window = profile[l_min:l_max + 1]
    dip = l_min + int(np.argmin(window))
    # Local dip depth: mean of the neighbours 2..4 lags away on both sides,
    # minus the dip value.  The profile carries a decaying positive trend from
    # the plate content, so a global z-score would mostly measure that trend.
    near = np.r_[dip - _NEIGHBOUR_FAR:dip - _NEIGHBOUR_NEAR + 1,
                 dip + _NEIGHBOUR_NEAR:dip + _NEIGHBOUR_FAR + 1]
    near = near[(near >= 0) & (near < profile.size)]
    depth = float(profile[near].mean() - profile[dip])
    return dip, depth, profile[:l_max + 1]


def stripe_confidence(angle_scores: np.ndarray) -> float:
    """z-score of the winning angle's projection variance: ``(max - mean) / std``."""
    scores = np.asarray(angle_scores, dtype=np.float64)
    spread = float(scores.std())
    return float((scores.max() - scores.mean()) / spread) if spread > 0 else 0.0


# --------------------------------------------------------------------------- #
# Full estimate
# --------------------------------------------------------------------------- #
def estimate_motion_psf(img: np.ndarray, *, l_min: int = DEFAULT_L_MIN,
                        l_max: int | None = None,
                        pad_to: int | None = None) -> PSFEstimate:
    """Blindly estimate a linear motion PSF from a degraded plate.

    Parameters
    ----------
    img:
        Degraded plate, ``float32`` in ``[0, 1]`` (any resolution).
    l_min, l_max:
        Cepstral lag search range in px.  ``l_max`` defaults to
        ``min(45, min(img.shape) // 2)``: 45 covers the grid's largest smear
        (42 px flat part) at full resolution, and half the short side keeps the
        search inside the image at factor 2.
    pad_to:
        Square FFT size; default is the next power of two.

    Returns
    -------
    PSFEstimate
        The PSF is built with the team's ``make_motion_psf`` from the
        half-length ``round(dip / 2)``, so it obeys every PSF convention.
    """
    img = np.asarray(img, dtype=np.float64)
    if l_max is None:
        l_max = min(DEFAULT_L_MAX, min(img.shape) // 2)
    size = padded_size(img.shape) if pad_to is None else int(pad_to)

    angle, scores = estimate_angle(log_spectrum(img, size))
    dip, depth, profile = estimate_length(cepstrum(img, size), angle, l_min, l_max)
    half = max(1, int(np.floor(dip / 2.0 + 0.5)))
    return PSFEstimate(psf=make_motion_psf(half, angle), half_length=half,
                       smear_length=2 * half + 1, dip_lag=dip, angle=angle,
                       confidence=stripe_confidence(scores), dip_depth=depth,
                       angle_scores=scores, length_profile=profile)


def angle_error(estimate: float, truth: float) -> float:
    """Absolute angular difference modulo 180 degrees, in ``[0, 90]``."""
    diff = abs(float(estimate) - float(truth)) % 180.0
    return min(diff, 180.0 - diff)
