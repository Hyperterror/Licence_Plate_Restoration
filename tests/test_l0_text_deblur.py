"""Tests for the from-scratch L0 text deblurring kernel estimator."""

from __future__ import annotations

import numpy as np
import pytest

from license_plate_restoration.degradation import blur_fft
from license_plate_restoration.l0_text_deblur import (
    L0Params,
    background_level,
    centre_exact,
    centre_kernel,
    estimate_kernel_l0,
    kernel_similarity,
    kernel_step,
    polarity_normalise,
    resize_bilinear,
)
from license_plate_restoration.psf_builder import make_defocus_psf, make_motion_psf, psf_is_valid


def _text_like(rows: int = 72, cols: int = 200) -> np.ndarray:
    """Dark strokes on a light background with a dark frame, like a plate."""
    rng = np.random.default_rng(5)
    f = np.full((rows, cols), 0.9)
    f[4:6, 4:-4] = f[-6:-4, 4:-4] = 0.1
    f[4:-4, 4:6] = f[4:-4, -6:-4] = 0.1
    for c0 in range(18, cols - 30, 26):
        h = int(rng.integers(3, 6))
        f[16:56, c0:c0 + h] = 0.1                          # vertical stroke
        f[16 + int(rng.integers(0, 30)):][:h, c0:c0 + 14] = 0.1   # horizontal bar
        f[16:56, c0 + 12:c0 + 12 + 2] = 0.1
    return f


def test_recovers_synthetic_motion_kernel_on_clean_plate() -> None:
    f = _text_like()
    h = make_motion_psf(5, 30.0)
    y = blur_fft(f, h)
    res = estimate_kernel_l0(y, 21)
    assert kernel_similarity(res.psf, h) > 0.85
    # a delta (no deblurring) is clearly worse
    delta = np.zeros((1, 1)) + 1.0
    assert kernel_similarity(delta, h) < 0.5


def test_output_kernel_is_valid() -> None:
    f = _text_like()
    for h in (make_motion_psf(3, 100.0), make_defocus_psf(2.0)):
        res = estimate_kernel_l0(blur_fft(f, h), 15)
        assert res.psf.shape == (19, 19)          # 15 + 2 px of centring room per side
        assert psf_is_valid(res.psf)


def test_deterministic_with_fixed_seed() -> None:
    rng = np.random.default_rng(7)
    f = _text_like()
    y = np.clip(blur_fft(f, make_motion_psf(4, 60.0)) + 0.01 * rng.standard_normal(f.shape),
                0, 1)
    a = estimate_kernel_l0(y, 17, seed=3)
    b = estimate_kernel_l0(y, 17, seed=3)
    np.testing.assert_array_equal(a.psf, b.psf)
    assert a.info["seed"] == 3


def test_kernel_step_with_the_true_latent_recovers_the_kernel() -> None:
    f = _text_like()
    h = make_motion_psf(4, 45.0)
    y = blur_fft(f, h)
    z, s, b = polarity_normalise(y)
    k = kernel_step(s * (f - b), z, 13, L0Params())
    assert kernel_similarity(k, h) > 0.9   # Tikhonov + pruning cost a little


def test_helpers() -> None:
    h = make_motion_psf(3, 20.0)
    assert kernel_similarity(h, h) == pytest.approx(1.0)
    big = np.zeros((15, 15))
    big[2:2 + h.shape[0], 4:4 + h.shape[1]] = h
    assert kernel_similarity(big, h) == pytest.approx(1.0)      # translation invariant
    c = centre_kernel(big)
    assert psf_is_valid(c)
    np.testing.assert_allclose(resize_bilinear(np.full((10, 20), 0.3), (7, 13)), 0.3)
    img = np.full((40, 60), 0.8)
    img[10:30, 10:20] = 0.1
    assert background_level(img) == pytest.approx(0.8, abs=0.02)
    z, s, b = polarity_normalise(img)
    assert s == -1 and z.max() == pytest.approx(0.7, abs=0.02)


def test_kernel_is_exactly_centred_so_rl_accepts_it() -> None:
    from license_plate_restoration.restoration import psf_centre_offset, richardson_lucy_filter
    rng = np.random.default_rng(11)
    k = np.zeros((15, 15))
    k[5:8, 6:11] = rng.random((3, 5))                  # off-centre blob
    c = centre_exact(k)
    off = psf_centre_offset(c)
    assert abs(off[0]) < 1e-6 and abs(off[1]) < 1e-6
    assert psf_is_valid(c) and c.min() >= 0
    img = np.full((40, 60), 0.5)
    img[10:30, 20:25] = 0.1
    out = richardson_lucy_filter(img, c, iterations=3)   # raised before the fix
    assert np.isfinite(out).all()


def test_centring_does_not_lose_mass_at_the_border() -> None:
    from license_plate_restoration.restoration import psf_centre_offset
    k = np.zeros((9, 9))
    k[0, 3:7] = 1.0                                   # mass on the top row
    k[4, 4] = 0.5
    c = centre_exact(k)
    off = psf_centre_offset(c)
    assert abs(off[0]) < 1e-6 and abs(off[1]) < 1e-6
    assert c.sum() == pytest.approx(1.0) and psf_is_valid(c)
