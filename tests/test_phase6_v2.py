"""Phase 6 v2: the centred x2 kernel (review H1/M2) and the selection rules (M3)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from experiments.analyze_ocr_benchmark import _best
from experiments.kernels import effective_psf_centred, true_psf
from license_plate_restoration.restoration import psf_centre_offset, richardson_lucy_filter


@pytest.mark.parametrize("length,radius", [(0, 1), (0, 2), (2, 0), (6, 0), (7, 3), (21, 5)])
def test_centred_x2_kernel_is_odd_centred_non_negative(length, radius) -> None:
    full = true_psf(length, 37.0, radius)
    k = effective_psf_centred(full, 2)
    r = full.shape[0] // 2
    assert k.shape == (2 * -(-r // 2) + 1,) * 2           # odd: 2 * ceil(r / 2) + 1
    assert k.min() >= 0.0 and abs(float(k.sum()) - 1.0) < 1e-5
    assert psf_centre_offset(k) == (0.0, 0.0)
    assert k.size > 1                                     # a 3x3 disc no longer becomes a delta


def test_centred_kernel_identity_cases() -> None:
    delta = np.array([[1.0]], dtype=np.float32)
    assert np.array_equal(effective_psf_centred(delta, 2), delta)
    k = true_psf(4, 10.0, 0)
    assert np.array_equal(effective_psf_centred(k, 1), k)


def test_rl_does_not_collapse_with_the_centred_kernel() -> None:
    """The H1 case: defocus R = 2 at x2 was a 2x2 box and RL went to all zeros."""
    rng = np.random.default_rng(0)
    img = 0.2 + 0.6 * rng.random((48, 168))
    k = effective_psf_centred(true_psf(0, 0.0, 2), 2)
    H = np.fft.fft2(np.roll(np.pad(k, ((0, 48 - k.shape[0]), (0, 168 - k.shape[1]))),
                            (-(k.shape[0] // 2), -(k.shape[1] // 2)), axis=(0, 1)))
    g = np.clip(np.real(np.fft.ifft2(np.fft.fft2(img) * H)), 0, 1)
    out = richardson_lucy_filter(g, k, iterations=200)
    # the old 2x2 kernel drove every pixel to exactly 0 by iteration ~17
    assert abs(float(out.mean()) - float(img.mean())) < 0.02
    assert (out > 0).mean() > 0.99


def _records(values_by_key: dict[str, dict[float, float]]) -> pd.DataFrame:
    rows = [{"key": k, "param_value": v, "char_acc": a, "psnr": 10 * a}
            for k, d in values_by_key.items() for v, a in d.items()]
    return pd.DataFrame(rows)


def test_best_ignores_values_measured_on_part_of_the_pool() -> None:
    # k = 500 exists only on the long-smear image and scores 1.0 there; it must not win.
    d = _records({"short": {1.0: 0.9, 200.0: 0.5},
                  "long": {1.0: 0.2, 200.0: 0.8, 500.0: 1.0}})
    assert _best(d).acc_best == 200.0                    # mean 0.65 vs 0.55 for k = 1


def test_best_respects_the_target_cells_values() -> None:
    d = _records({"a": {1.0: 0.2, 500.0: 0.9}, "b": {1.0: 0.3, 500.0: 0.8}})
    assert _best(d).acc_best == 500.0
    assert _best(d, allowed={1.0, 200.0}).acc_best == 1.0  # the cell has no k = 500
