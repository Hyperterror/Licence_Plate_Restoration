"""Unsharp-masking baseline (license_plate_restoration.sharpening)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from license_plate_restoration.sharpening import (
    UNSHARP_ALPHAS,
    UNSHARP_SIGMAS,
    decode_unsharp,
    encode_unsharp,
    gaussian_blur,
    gaussian_kernel,
    unsharp_mask,
)


def _reference_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Direct separable convolution with reflect padding (tests may use np.convolve)."""
    k = gaussian_kernel(sigma)
    g1 = k.sum(axis=1)
    r = len(g1) // 2
    p = np.pad(img, r, mode="reflect")
    tmp = np.apply_along_axis(lambda m: np.convolve(m, g1, mode="valid"), 1, p)
    return np.apply_along_axis(lambda m: np.convolve(m, g1, mode="valid"), 0, tmp)


@pytest.mark.parametrize("sigma", UNSHARP_SIGMAS)
def test_fft_gaussian_blur_matches_direct_convolution(sigma) -> None:
    img = np.random.default_rng(0).random((96, 336))
    assert np.abs(gaussian_blur(img, sigma) - _reference_blur(img, sigma)).max() < 1e-10


def test_kernel_is_normalised_and_symmetric() -> None:
    k = gaussian_kernel(2.0)
    assert k.shape == (25, 25) and abs(k.sum() - 1.0) < 1e-12
    assert np.allclose(k, k.T) and np.allclose(k, k[::-1, ::-1])


def test_constant_image_and_zero_alpha_are_identities() -> None:
    flat = np.full((48, 168), 0.4)
    assert np.allclose(gaussian_blur(flat, 3.0), 0.4)
    assert np.allclose(unsharp_mask(flat, 3.0, 2.0), 0.4, atol=1e-6)
    img = np.random.default_rng(1).random((48, 168)).astype(np.float32)
    assert np.allclose(unsharp_mask(img, 0.0, 1.0), img, atol=1e-6)


def test_unsharp_increases_edge_contrast_and_clips() -> None:
    step = np.full((40, 80), 0.2)
    step[:, 40:] = 0.8
    blurred = gaussian_blur(step, 2.0)
    out = unsharp_mask(blurred, 2.0, 2.0)
    assert out.dtype == np.float32 and out.min() >= 0.0 and out.max() <= 1.0
    # steeper edge: larger jump across the centre than in the blurred input
    assert (out[:, 41] - out[:, 38]).mean() > (blurred[:, 41] - blurred[:, 38]).mean()


def test_rejects_bad_parameters() -> None:
    img = np.zeros((20, 20))
    with pytest.raises(ValueError):
        unsharp_mask(img, -1.0, 1.0)
    with pytest.raises(ValueError):
        gaussian_blur(img, 0.0)


def test_parameter_code_round_trips_and_is_unique() -> None:
    codes = [encode_unsharp(a, s) for a, s in itertools.product(UNSHARP_ALPHAS, UNSHARP_SIGMAS)]
    assert len(set(codes)) == 12
    for a, s in itertools.product(UNSHARP_ALPHAS, UNSHARP_SIGMAS):
        assert decode_unsharp(encode_unsharp(a, s)) == (a, s)
