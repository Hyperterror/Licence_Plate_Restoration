"""The TV smoothing control: a 1 x 1 delta kernel makes TV deconvolution pure TV denoising."""

import numpy as np

from experiments.run_tv_benchmark import DISK_RADII, modes_for
from license_plate_restoration.tv_deconv import total_variation, tv_deconvolve


def test_delta_control_modes():
    row = {"source": "ccpd_blur_real"}
    assert modes_for({**row, "_modes": "delta"}) == ["delta"]
    assert modes_for(row) == ["blind", *[f"disk{r:g}" for r in DISK_RADII]]


def test_delta_kernel_is_denoising():
    rng = np.random.default_rng(0)
    clean = np.full((32, 64), 0.3)
    clean[8:24, 16:48] = 0.7
    noisy = clean + 0.05 * rng.standard_normal(clean.shape)
    out = tv_deconvolve(noisy, np.ones((1, 1)), 0.05, 100).image
    assert out.shape == noisy.shape
    assert total_variation(out) < total_variation(noisy)
    assert np.sqrt(np.mean((out - clean) ** 2)) < np.sqrt(np.mean((noisy - clean) ** 2))
