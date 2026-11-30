"""Tests for the plate-border blur estimator (``border_psf``)."""

from __future__ import annotations

import numpy as np

from license_plate_restoration.border_psf import (
    MARGIN,
    MARGIN_LEVEL,
    edge_profiles,
    estimate_border_psf,
    line_spread,
)
from license_plate_restoration.degradation import blur_fft
from license_plate_restoration.psf_builder import make_defocus_psf, make_motion_psf, psf_is_valid


def _plate(rows: int = 96, cols: int = 336) -> np.ndarray:
    """Margin of 0.5, a dark 2-px frame, light plate, a few dark strokes."""
    f = np.full((rows, cols), MARGIN_LEVEL)
    f[MARGIN:-MARGIN, MARGIN:-MARGIN] = 0.95
    f[MARGIN:MARGIN + 2, MARGIN:-MARGIN] = f[-MARGIN - 2:-MARGIN, MARGIN:-MARGIN] = 0.05
    f[MARGIN:-MARGIN, MARGIN:MARGIN + 2] = f[MARGIN:-MARGIN, -MARGIN - 2:-MARGIN] = 0.05
    for c0 in range(40, cols - 40, 34):
        f[26:70, c0:c0 + 5] = 0.1
        f[26:31, c0:c0 + 18] = 0.1
    return f


def _angle_err(a: float, b: float) -> float:
    d = abs(a - b) % 180
    return min(d, 180 - d)


def test_motion_blur_is_recovered() -> None:
    est = estimate_border_psf(blur_fft(_plate(), make_motion_psf(6, 30.0)))
    assert est.kind == "motion"
    assert abs(est.half_length - 6) <= 1
    assert _angle_err(est.angle, 30.0) <= 5
    assert psf_is_valid(est.psf)


def test_motion_angle_sign_is_resolved() -> None:
    est = estimate_border_psf(blur_fft(_plate(), make_motion_psf(7, 140.0)))
    assert est.kind == "motion"
    assert _angle_err(est.angle, 140.0) <= 5


def test_defocus_is_recovered() -> None:
    est = estimate_border_psf(blur_fft(_plate(), make_defocus_psf(3.0)))
    assert est.kind == "disk"
    assert abs(est.radius - 3.0) <= 0.5
    assert psf_is_valid(est.psf)


def test_no_blur_gives_delta() -> None:
    est = estimate_border_psf(_plate())
    assert est.kind == "none"
    assert est.psf.shape == (1, 1)


def test_line_spread_of_a_step_edge_is_the_projection() -> None:
    """Plate of one level: the derivative of the blurred border profile is
    (plate - margin) times the kernel's projection onto the edge normal."""
    f = np.full((96, 336), MARGIN_LEVEL)
    f[MARGIN:-MARGIN, MARGIN:-MARGIN] = 0.9
    h = make_motion_psf(3, 0.0).astype(np.float64)     # horizontal: P_x is a box
    prof = edge_profiles(blur_fft(f, h))["left"]
    lsf = line_spread(prof)
    px = h.sum(axis=0)
    w = len(px) // 2
    # the step sits between samples MARGIN-1 and MARGIN; its LSF is centred there
    got = lsf[MARGIN - 1 - w:MARGIN + w]
    np.testing.assert_allclose(got, (0.9 - MARGIN_LEVEL) * px, atol=1e-4)


def test_x2_image_runs() -> None:
    from license_plate_restoration.degradation import downsample
    est = estimate_border_psf(downsample(blur_fft(_plate(), make_defocus_psf(4.0)), 2), 2)
    assert est.kind == "disk"
    assert psf_is_valid(est.psf)
