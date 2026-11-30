"""E5 helpers (experiments/run_wrong_kernel.py)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments.kernels import true_psf
from experiments.run_wrong_kernel import (
    ANGLE_DELTAS,
    LENGTH_DELTAS,
    perturbations,
    signed_angle_error,
)

DEGRADED = Path(__file__).resolve().parents[1] / "license_plate_restoration/data/degraded"


def test_perturbations_one_at_a_time_and_never_below_half_length_one() -> None:
    p = perturbations(2)
    assert p[0] == ("none", 0)
    assert {d for k, d in p if k == "length"} == {d for d in LENGTH_DELTAS if 2 + d >= 1}
    assert {d for k, d in p if k == "angle"} == set(ANGLE_DELTAS)
    assert len(perturbations(10)) == 1 + len(LENGTH_DELTAS) + len(ANGLE_DELTAS)


def test_signed_angle_error_wraps_at_90() -> None:
    est = np.array([10.0, 175.0, 5.0, 100.0, 0.0])
    true = np.array([5.0, 5.0, 175.0, 10.0, 90.0])
    assert np.allclose(signed_angle_error(est, true), [5.0, -10.0, 10.0, 90.0, 90.0])


def test_unperturbed_kernel_is_the_stored_x1_kernel() -> None:
    if not (DEGRADED / "degraded.npz").exists():
        pytest.skip("degraded grid not generated")
    log = pd.read_csv(DEGRADED / "degraded.csv")
    rows = log[(log.downsample_factor == 1) & (log.blur_length > 0)
               & (log.defocus_radius == 0)].head(20)
    with np.load(DEGRADED / "degraded.npz") as arc:
        for r in rows.itertuples():
            assert np.array_equal(true_psf(r.blur_length, r.angle, 0), arc[f"{r.key}_psf"])
