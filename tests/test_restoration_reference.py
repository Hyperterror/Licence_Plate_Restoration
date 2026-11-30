"""Cross-check the from-scratch restoration and metrics against scikit-image.

scikit-image is used **only here, in tests/** (the package itself may not
import it; tests/test_integration.py guards that).  Toy cases are chosen so
that both implementations solve the same problem:

* Wiener with a constant K  == ``skimage.restoration.wiener(reg=[[1]])``
* CLS with the 4-neighbour Laplacian == ``skimage.restoration.wiener`` with its
  default (Laplacian) regulariser and ``balance = lambda``
* Richardson-Lucy == ``skimage.restoration.richardson_lucy`` started from the
  same constant 0.5 estimate, on an image whose zero border is wider than
  twice the kernel radius, so circular (ours) and zero-padded (skimage)
  convolution agree wherever the ratio g / (h * f) is non-zero.
* interior SSIM == ``skimage.metrics.structural_similarity`` with Gaussian
  weights, sigma 1.5, population covariance (Wang et al. 2004).
"""

from __future__ import annotations

import numpy as np
import pytest

skr = pytest.importorskip("skimage.restoration")
skm = pytest.importorskip("skimage.metrics")

from experiments.stage8_utils import compute_interior_ssim, crop_interior  # noqa: E402
from license_plate_restoration.psf_builder import make_motion_psf  # noqa: E402
from license_plate_restoration.restoration import (  # noqa: E402
    cls_filter,
    psf_frequency_response,
    richardson_lucy_filter,
    wiener_filter,
)


def _circular(img: np.ndarray, psf: np.ndarray) -> np.ndarray:
    H = psf_frequency_response(psf, img.shape)
    return np.real(np.fft.ifft2(np.fft.fft2(img) * H))


@pytest.fixture(scope="module")
def toy() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(3)
    img = 0.2 + 0.6 * rng.random((40, 56))
    psf = make_motion_psf(3, 30.0).astype(np.float64)          # 7 x 7, odd
    return img, psf


@pytest.mark.parametrize("K", [1e-4, 1e-2])
def test_wiener_constant_k_matches_skimage(toy, K) -> None:
    img, psf = toy
    g = np.clip(_circular(img, psf), 0, 1)
    ours = wiener_filter(g, psf, K=K)
    ref = skr.wiener(g, psf, balance=K, reg=np.array([[1.0]]), clip=False)
    assert np.abs(ours - np.clip(ref, 0, 1)).max() < 1e-5


@pytest.mark.parametrize("lam", [1e-3, 1e-1])
def test_cls_matches_skimage_laplacian_wiener(toy, lam) -> None:
    img, psf = toy
    g = np.clip(_circular(img, psf), 0, 1)
    ours = cls_filter(g, psf, regularization=lam)
    ref = skr.wiener(g, psf, balance=lam, clip=False)        # default reg = Laplacian
    assert np.abs(ours - np.clip(ref, 0, 1)).max() < 1e-5


@pytest.mark.parametrize("iterations", [1, 10, 50])
def test_richardson_lucy_matches_skimage(iterations) -> None:
    psf = make_motion_psf(3, 30.0).astype(np.float64)          # radius 3
    rng = np.random.default_rng(4)
    img = np.zeros((48, 64))
    img[12:-12, 12:-12] = 0.2 + 0.7 * rng.random((24, 40))   # zero border 12 > 2 * 3
    g = _circular(img, psf)
    g[g < 1e-9] = 0.0
    start = np.full(g.shape, 0.5)
    ours = richardson_lucy_filter(g, psf, iterations=iterations, initial_estimate=start)
    ref = skr.richardson_lucy(g, psf, num_iter=iterations, clip=False, filter_epsilon=1e-12)
    assert np.abs(ours - np.clip(ref, 0, 1)).max() < 1e-5


def test_richardson_lucy_uses_the_flipped_kernel() -> None:
    """An asymmetric kernel distinguishes correlation (correct adjoint) from a
    second convolution: one iteration must equal f * (h^T (g / (h f)))."""
    psf = np.zeros((5, 5))
    psf[2, 2], psf[2, 4], psf[0, 3] = 0.5, 0.3, 0.2                # not symmetric
    rng = np.random.default_rng(5)
    g = 0.3 + 0.5 * rng.random((32, 32))
    f0 = np.full(g.shape, 0.5)
    pred = _circular(f0, psf)
    ratio = g / pred
    H = psf_frequency_response(psf, g.shape, centre="pixel")
    adjoint = np.real(np.fft.ifft2(np.conj(H) * np.fft.fft2(ratio)))    # correlation
    wrong = np.real(np.fft.ifft2(H * np.fft.fft2(ratio)))               # convolution
    ours = richardson_lucy_filter(g, psf, iterations=1, initial_estimate=f0,
                                  centre="pixel")
    assert np.abs(ours - np.clip(f0 * adjoint, 0, 1)).max() < 1e-6
    assert np.abs(ours - np.clip(f0 * wrong, 0, 1)).max() > 1e-2


def test_interior_ssim_matches_skimage() -> None:
    rng = np.random.default_rng(6)
    a = rng.random((96, 336))
    b = np.clip(a + 0.1 * rng.standard_normal(a.shape), 0, 1)
    ours = compute_interior_ssim(a, b, margin=12)
    ref = skm.structural_similarity(crop_interior(a, 12), crop_interior(b, 12),
                                    data_range=1.0, gaussian_weights=True, sigma=1.5,
                                    use_sample_covariance=False)
    assert abs(ours - ref) < 1e-6
