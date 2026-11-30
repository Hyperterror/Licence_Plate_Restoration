"""Tests for step 3 -- blind motion-PSF estimation."""

from __future__ import annotations

import numpy as np
import pytest

from license_plate_restoration.degradation import add_noise, blur_fft
from license_plate_restoration.psf_builder import make_motion_psf, psf_is_valid
from license_plate_restoration.psf_estimation import (
    angle_error,
    cepstrum,
    estimate_angle,
    estimate_length,
    estimate_motion_psf,
    hann_1d,
    hann2d,
    log_spectrum,
    padded_size,
    preprocess,
)
from license_plate_restoration.renderer import generate_plates


@pytest.fixture(scope="module")
def plate() -> np.ndarray:
    return generate_plates(1, seed=3)[0][0]


# --------------------------------------------------------------------------- #
# Building blocks
# --------------------------------------------------------------------------- #
def test_hann_matches_textbook_definition() -> None:
    n = 9
    k = np.arange(n)
    expected = 0.5 * (1 - np.cos(2 * np.pi * k / (n - 1)))
    assert np.allclose(hann_1d(n), expected)
    assert hann_1d(n)[0] == 0.0 and hann_1d(n)[n // 2] == pytest.approx(1.0)
    assert np.allclose(hann_1d(n), np.hanning(n))        # cross-check (tests only)
    assert hann2d((4, 6)).shape == (4, 6)


def test_preprocess_pads_to_square_power_of_two() -> None:
    img = np.random.default_rng(0).random((96, 336)).astype(np.float32)
    out = preprocess(img)
    assert out.shape == (512, 512) and padded_size((48, 168)) == 256
    img64 = img.astype(np.float64)
    expected = (img64 - img64.mean()) * hann2d(img.shape)
    assert np.allclose(out[:96, :336], expected)
    assert np.all(out[96:, :] == 0) and np.all(out[:, 336:] == 0)
    with pytest.raises(ValueError):
        preprocess(img, pad_to=128)


def test_angle_error_wraps_modulo_180() -> None:
    assert angle_error(179.0, 1.0) == pytest.approx(2.0)
    assert angle_error(0.0, 90.0) == pytest.approx(90.0)
    assert angle_error(10.0, 190.0) == pytest.approx(0.0)
    assert angle_error(45.5, 44.0) == pytest.approx(1.5)


# --------------------------------------------------------------------------- #
# Convention pin against make_motion_psf
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("angle", [0.0, 30.0, 45.0, 90.0, 135.0, 160.0])
def test_angle_convention_matches_make_motion_psf(plate: np.ndarray, angle: float) -> None:
    """Blur with make_motion_psf(L, angle); the estimator must return that angle.

    A sign error (rows growing downward) would return 180 - angle, which is
    distinguishable from angle for every case except 0 and 90; 30, 45, 135
    and 160 catch it.
    """
    psf = make_motion_psf(10, angle)
    est, _ = estimate_angle(log_spectrum(blur_fft(plate, psf)))
    assert angle_error(est, angle) <= 1.0
    if angle not in (0.0, 90.0):
        assert angle_error(est, 180.0 - angle) > 3.0


def test_kernel_direction_is_cos_minus_sin(plate: np.ndarray) -> None:
    """Independent of the estimator: at 45 deg the kernel runs bottom-left to top-right."""
    k = make_motion_psf(5, 45.0)
    c = 5
    assert k[c - 4, c + 4] > 0 and k[c + 4, c - 4] > 0     # up-right and down-left lit
    assert k[c - 4, c - 4] == 0 and k[c + 4, c + 4] == 0   # the other diagonal is dark


# --------------------------------------------------------------------------- #
# Noise-free recovery
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("half, angle", [
    (3, 60.0), (5, 0.0), (8, 170.0), (10, 30.0), (12, 100.0), (15, 45.0), (21, 8.0),
])
def test_noise_free_recovery(plate: np.ndarray, half: int, angle: float) -> None:
    est = estimate_motion_psf(blur_fft(plate, make_motion_psf(half, angle)))
    assert abs(est.half_length - half) <= 1
    assert abs(est.smear_length - (2 * half + 1)) <= 2
    assert angle_error(est.angle, angle) <= 3.0


def test_cepstral_dip_sits_at_twice_the_half_length(plate: np.ndarray) -> None:
    """The trapezoid's flat part is 2L wide, so the dip is at lag 2L (not 2L+1)."""
    g = blur_fft(plate, make_motion_psf(10, 0.0))
    dip, confidence, profile = estimate_length(cepstrum(g), 0.0)
    assert dip == 20
    assert confidence > 0.0
    assert profile[20] < 0


def test_recovery_with_mild_noise(plate: np.ndarray) -> None:
    g = add_noise(blur_fft(plate, make_motion_psf(12, 25.0)), 40.0, seed=0)
    est = estimate_motion_psf(g)
    assert abs(est.half_length - 12) <= 1
    assert angle_error(est.angle, 25.0) <= 3.0


def test_factor_two_resolution(plate: np.ndarray) -> None:
    """A decimated plate gives about half the half-length at its own resolution."""
    from license_plate_restoration.degradation import downsample
    g = downsample(blur_fft(plate, make_motion_psf(16, 20.0)), 2)
    est = estimate_motion_psf(g)
    assert abs(est.half_length - 8) <= 1
    assert angle_error(est.angle, 20.0) <= 3.0


# --------------------------------------------------------------------------- #
# Output contract
# --------------------------------------------------------------------------- #
def test_estimate_psf_is_valid(plate: np.ndarray) -> None:
    est = estimate_motion_psf(blur_fft(plate, make_motion_psf(7, 75.0)))
    assert psf_is_valid(est.psf)
    assert est.psf.dtype == np.float32
    assert est.psf.shape == (est.smear_length, est.smear_length)
    assert est.smear_length == 2 * est.half_length + 1
    assert 0.0 <= est.angle < 180.0
    assert est.angle_scores.shape == (180,)
    assert np.allclose(est.psf, make_motion_psf(est.half_length, est.angle))


def test_stripe_confidence_definition() -> None:
    from license_plate_restoration.psf_estimation import stripe_confidence
    assert stripe_confidence(np.ones(180)) == 0.0                 # no preferred angle
    spike = np.ones(180)
    spike[40] = 10.0
    expected = (10.0 - spike.mean()) / spike.std()
    assert stripe_confidence(spike) == pytest.approx(expected)


def test_known_limitation_sharp_plate_is_not_flagged(plate: np.ndarray) -> None:
    """Documented limitation, pinned so it is not forgotten.

    A sharp plate's own text rows and frame put axis-aligned structure in the
    spectrum, so the estimator still reports a confident angle-0 "blur".  The
    confidence ranks motion estimates against each other; it is not a
    blur / no-blur detector.
    """
    sharp = estimate_motion_psf(add_noise(plate, 30.0, seed=1))
    assert angle_error(sharp.angle, 0.0) <= 1.0
    assert sharp.confidence > 2.0
    assert np.isfinite(sharp.dip_depth)


def test_length_search_bounds_validated(plate: np.ndarray) -> None:
    cep = cepstrum(plate)
    with pytest.raises(ValueError):
        estimate_length(cep, 0.0, l_min=10, l_max=5)
    with pytest.raises(ValueError):
        estimate_length(cep, 0.0, l_min=3, l_max=400)
