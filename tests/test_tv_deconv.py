"""Tests for the from-scratch TV deconvolution (``tv_deconv``)."""

from __future__ import annotations

import numpy as np
import pytest

from license_plate_restoration.degradation import blur_fft
from license_plate_restoration.psf_builder import make_motion_psf
from license_plate_restoration.tv_deconv import (
    TV_ITERATIONS,
    TV_LAMBDAS,
    decode_tv,
    encode_tv,
    total_variation,
    tv_deconvolve,
    tv_filter,
)

INNER = (slice(10, -10), slice(10, -10))


def _plate_like(rows: int = 64, cols: int = 128) -> np.ndarray:
    """Piecewise-constant toy plate: dark bars on a light background, 10 px margin."""
    f = np.full((rows, cols), 0.85)
    f[18:46, 20:28] = 0.1
    f[18:46, 40:60] = 0.15
    f[30:34, 40:100] = 0.1
    f[18:46, 92:100] = 0.1
    return f


def _rmse(a, b) -> float:
    return float(np.sqrt(((np.asarray(a, float) - b)[INNER] ** 2).mean()))


def test_noise_free_recovery_with_known_kernel() -> None:
    f = _plate_like()
    psf = make_motion_psf(4, 0.0)
    g = blur_fft(f, psf)
    restored = tv_filter(g, psf, 1e-4, 300)
    assert _rmse(g, f) > 0.08                     # the blur is substantial
    assert _rmse(restored, f) < 0.02              # and TV undoes it
    assert _rmse(restored, f) < 0.2 * _rmse(g, f)


def test_objective_decreases() -> None:
    rng = np.random.default_rng(0)
    f = _plate_like()
    psf = make_motion_psf(3, 30.0)
    g = np.clip(blur_fft(f, psf) + 0.02 * rng.standard_normal(f.shape), 0, 1)
    res = tv_deconvolve(g, psf, 1e-2, 100, track_objective=True)
    obj = np.asarray(res.objective)
    assert len(obj) == 100
    assert obj[9] < obj[0] and obj[29] < obj[9] and obj[99] <= obj[29] + 1e-9 * obj[0]
    # ADMM is not guaranteed monotone; here it is, to rounding, after the first steps
    assert (np.diff(obj[5:]) <= 1e-6 * obj[0]).mean() > 0.95


def test_matches_reference_tv_denoising_with_identity_kernel() -> None:
    """With h = delta the problem is ROF denoising; compare with Chambolle's
    algorithm from scikit-image (reference only, tests may import it)."""
    skr = pytest.importorskip("skimage.restoration")
    rng = np.random.default_rng(1)
    f = _plate_like()
    g = np.clip(f + 0.05 * rng.standard_normal(f.shape), 0, 1)
    for weight in (0.02, 0.05, 0.1):
        ref = skr.denoise_tv_chambolle(g, weight=weight, max_num_iter=2000, eps=1e-6)
        ours = tv_filter(g, np.ones((1, 1)), weight, 500)
        assert _rmse(ours, ref) < 0.003, weight


def test_more_regularisation_lowers_total_variation() -> None:
    rng = np.random.default_rng(2)
    f = _plate_like()
    psf = make_motion_psf(2, 0.0)
    g = np.clip(blur_fft(f, psf) + 0.03 * rng.standard_normal(f.shape), 0, 1)
    tvs = [total_variation(tv_filter(g, psf, lam, 50)) for lam in (1e-3, 1e-2, 1e-1)]
    assert tvs[0] > tvs[1] > tvs[2]


def test_snapshots_equal_shorter_runs_and_output_range() -> None:
    rng = np.random.default_rng(3)
    g = rng.random((40, 60))
    psf = make_motion_psf(2, 45.0)
    long = tv_deconvolve(g, psf, 3e-3, 30, checkpoints=(10, 30))
    short = tv_deconvolve(g, psf, 3e-3, 10)
    np.testing.assert_allclose(long.snapshots[10], short.image, atol=1e-6)
    np.testing.assert_allclose(long.snapshots[30], long.image, atol=0)
    assert long.image.dtype == np.float32
    assert long.image.min() >= 0 and long.image.max() <= 1


def test_constant_image_is_a_fixed_point() -> None:
    g = np.full((32, 48), 0.6)
    out = tv_filter(g, make_motion_psf(3, 10.0), 1e-2, 20)
    np.testing.assert_allclose(out, 0.6, atol=1e-5)


def test_parameter_codes_round_trip_and_validation() -> None:
    for lam in TV_LAMBDAS:
        for k in TV_ITERATIONS:
            assert decode_tv(encode_tv(lam, k)) == (lam, k)
    with pytest.raises(ValueError):
        encode_tv(0.5, 10)
    with pytest.raises(ValueError):
        tv_filter(np.zeros((8, 8)), np.ones((1, 1)), 0.0, 10)
    with pytest.raises(ValueError):
        tv_filter(np.zeros((8, 8)), np.ones((1, 1)), 1e-2, 0)
