"""Blur estimation from the plate border (edge spread functions).

Every plate image in this project is a rectified plate surrounded by a margin
of constant grey (``MARGIN_LEVEL`` = 0.5, ``MARGIN`` = 8 px at x1).  On the
degraded grid the blur is applied after padding, so the margin / plate boundary
is a long, straight, known edge on all four sides, blurred by the unknown PSF.

Edge spread function -> line spread function -> PSF model
---------------------------------------------------------
* **ESF.**  The profile across a vertical border (left / right), averaged along
  the border (rows away from the corners), depends only on the PSF's
  projection onto x, ``P_x(c) = sum_r h(r, c)``; across a horizontal border
  (top / bottom) only on ``P_y``.  Its derivative, the line spread function, is
  that projection (for a step edge).
* **Forward model.**  The clean averaged profile is the margin (known level)
  for ``x < m`` and unknown plate values beyond.  The image is reflect-padded
  before blurring (``degradation.blur_fft``), so the model is too.  For a
  candidate projection ``P`` the blurred profile is linear in the plate values,
  which are solved by ridge-regularised least squares pulled towards the
  observed profile (default ``plate_model="free"``, ``ridge=1e-3``); the
  residual measures how well ``P`` explains the edge, and it is the known
  margin that pins the kernel.  (A two-level plate model, ``"levels"``, was
  tried first: averaged along the border the plate side is far from piecewise
  constant, so that model fitted plate texture with long smears.  Choice made
  on 44 grid tuning images, stratified by group.)
* **Line spread function.**  :func:`line_spread` differentiates a profile; for
  a step edge it equals ``(plate - margin) * P`` (tested), which is what the
  fit matches implicitly through the blurred step.
* **Models.**  Motion ``(L, theta)`` (``make_motion_psf``) and disc ``R``
  (``make_defocus_psf``), each fitted jointly to all four borders over a grid;
  a delta (no blur) is the ``L = 0`` / ``R = 0`` member of both.  The model with
  the smaller residual wins.
* **Angle sign.**  ``theta`` and ``180 - theta`` have the same projections on
  both axes.  The tie is broken by a 2-D fit of the margin pixels of the four
  corner patches (clean model: margin level outside, three plate rings with
  their own levels inside, blurred with each candidate kernel by
  ``blur_fft``).

Limitation: the method needs the border to have been blurred together with the
plate.  On the captured ccpd_blur plates the margin was added *after* capture,
so their margin / plate boundary is sharp and only the plate-side profile
carries blur.

NumPy only (FFT through ``degradation.blur_fft``, element-wise arithmetic).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from license_plate_restoration.degradation import blur_fft
from license_plate_restoration.psf_builder import make_defocus_psf, make_motion_psf

MARGIN = 8               # px at x1
MARGIN_LEVEL = 0.5
FRAME = 2                # px of the first plate-side segment at x1
DEPTH = 24               # plate-side profile length at x1
CORNER_SKIP = 16         # profiles are averaged away from the corners (x1)
ANGLES = tuple(range(0, 91, 3))


@dataclass
class BorderEstimate:
    kind: str                         # "motion", "disk" or "none"
    psf: np.ndarray
    half_length: int = 0
    angle: float = 0.0
    radius: float = 0.0
    rss_motion: float = np.nan
    rss_disk: float = np.nan
    rss_none: float = np.nan
    info: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Profiles
# --------------------------------------------------------------------------- #
def edge_profiles(image: np.ndarray, factor: int = 1) -> dict[str, np.ndarray]:
    """Averaged profiles from the image boundary inwards, one per side."""
    img = np.asarray(image, dtype=np.float64)
    h, w = img.shape
    m, depth, skip = MARGIN // factor, DEPTH // factor, CORNER_SKIP // factor
    n = m + depth
    rows = slice(m + skip, h - m - skip)
    cols = slice(m + skip, w - m - skip)
    return {"left": img[rows, :n].mean(axis=0),
            "right": img[rows, ::-1][:, :n].mean(axis=0),
            "top": img[:n, cols].mean(axis=1),
            "bottom": img[::-1, cols][:n].mean(axis=1)}


def line_spread(profile: np.ndarray) -> np.ndarray:
    """Derivative of an edge profile (forward difference): the line spread function."""
    return np.diff(np.asarray(profile, dtype=np.float64))


@lru_cache(maxsize=4096)
def _projections(kind: str, a: float, b: float) -> tuple[np.ndarray, np.ndarray]:
    """``(P_x, P_y)`` of a candidate kernel (sum over rows / over columns)."""
    k = (make_motion_psf(int(a), float(b)) if kind == "motion"
         else make_defocus_psf(float(a))).astype(np.float64)
    return k.sum(axis=0), k.sum(axis=1)


def _blur_basis(n: int, m: int, frame: int, proj: np.ndarray) -> np.ndarray:
    """Blurred profiles (n x 3) of the indicator functions margin / frame /
    interior on a reflect-padded half line (columns: margin, b1, b2)."""
    w = len(proj) // 2
    x = np.arange(-w, n + w)
    xr = np.where(x < 0, -x - 1, x)                     # reflect padding at the boundary
    seg = np.stack([xr < m, (xr >= m) & (xr < m + frame), xr >= m + frame], axis=1)
    win = np.lib.stride_tricks.sliding_window_view(seg.astype(np.float64), len(proj), axis=0)
    # win: (n, 3, len(proj)); correlation with the flipped projection = convolution
    return win @ proj[::-1]


def _blur_matrix(n: int, w: int) -> np.ndarray:
    """(n x (n + 2w)) matrix of a convolution with a (2w+1)-tap kernel, used with
    the clean profile on the extended domain [-w, n + w)."""
    rows = np.arange(n)[:, None]
    cols = np.arange(n + 2 * w)[None, :]
    return (cols - rows).astype(int)          # tap index j = col - row in [0, 2w]


def _fit_profiles(profiles: dict[str, np.ndarray], px: np.ndarray, py: np.ndarray,
                  m: int, frame: int, fit_depth: int | None = None,
                  plate_model: str = "levels", ridge: float = 1e-2) -> float:
    """Total least-squares residual over the four sides for projections (px, py).

    ``plate_model = "levels"``: plate side = two constant levels (frame, interior).
    ``plate_model = "free"``: every plate-side pixel of the clean profile is free,
    pulled towards the observed profile by a ridge of weight ``ridge``; only the
    known margin level then pins the kernel.  ``fit_depth`` limits the residual
    to the first ``m + fit_depth`` samples."""
    total = 0.0
    for side, prof in profiles.items():
        proj = px if side in ("left", "right") else py
        if side in ("right", "bottom"):
            proj = proj[::-1]
        n = len(prof) if fit_depth is None else min(len(prof), m + fit_depth)
        if plate_model == "levels":
            basis = _blur_basis(len(prof), m, frame, proj)[:n]
            target = prof[:n] - MARGIN_LEVEL * basis[:, 0]
            coef, *_ = np.linalg.lstsq(basis[:, 1:], target, rcond=None)
            r = target - basis[:, 1:] @ coef
            total += float(r @ r)
            continue
        w = len(proj) // 2
        N = len(prof)
        x = np.arange(-w, N + w)
        xr = np.where(x < 0, -x - 1, x)                     # reflect padding
        taps = _blur_matrix(N, w)
        conv = np.where((taps >= 0) & (taps <= 2 * w),
                        proj[::-1][np.clip(taps, 0, 2 * w)], 0.0)      # N x (N + 2w)
        # columns -> clean samples; fold reflected / beyond-N samples onto unknowns
        idx = np.minimum(xr, N - 1)
        margin = idx < m
        u_ids = np.unique(idx[~margin])
        M = np.zeros((N, len(u_ids)))
        for j, u in enumerate(u_ids):
            M[:, j] = conv[:, idx == u].sum(axis=1)
        y = prof - MARGIN_LEVEL * conv[:, margin].sum(axis=1)
        prior = prof[u_ids]
        A = M[:n]
        lhs = A.T @ A + ridge * np.eye(len(u_ids))
        u = np.linalg.solve(lhs, A.T @ y[:n] + ridge * prior)
        r = y[:n] - A @ u
        total += float(r @ r) + ridge * float((u - prior) @ (u - prior))
    return total


RING_DEPTHS = (0, 2, 6)        # plate rings (px from the border, x1) with their own level


def _corner_residual(image: np.ndarray, psf: np.ndarray, m: int, size: int,
                     factor: int = 1) -> float:
    """2-D residual of the four corner patches for one kernel (sign test).

    Only margin pixels count: there the image is the known margin level plus the
    plate's spill.  The plate near its border is modelled as three rings (depth
    0-2, 2-6 and >= 6 px: frame / rim, near interior, interior) with one level
    each, fitted by least squares per corner; the spill pattern differs between
    theta and 180 - theta.  (One plate level was too crude: on a framed plate it
    fitted the true kernel worse than the mirrored one.)"""
    img = np.asarray(image, dtype=np.float64)
    h, w = img.shape
    rr, cc = np.mgrid[:h, :w]
    depth = np.minimum.reduce([rr - m, h - m - 1 - rr, cc - m, w - m - 1 - cc])
    inside = depth >= 0
    outside = blur_fft((~inside).astype(np.float64), psf) * MARGIN_LEVEL
    edges = [d // factor for d in RING_DEPTHS] + [10 ** 6]
    rings = [blur_fft(((depth >= lo) & (depth < hi)).astype(np.float64), psf)
             for lo, hi in zip(edges[:-1], edges[1:])]
    sl = [(slice(0, size), slice(0, size)), (slice(0, size), slice(w - size, w)),
          (slice(h - size, h), slice(0, size)), (slice(h - size, h), slice(w - size, w))]
    total = 0.0
    for rs, cs in sl:
        keep = (~inside[rs, cs]).ravel()
        basis = np.stack([r[rs, cs].ravel()[keep] for r in rings], axis=1)
        t = (img[rs, cs] - outside[rs, cs]).ravel()[keep]
        coef, *_ = np.linalg.lstsq(basis, t, rcond=None)
        r = t - basis @ coef
        total += float(r @ r)
    return total


def estimate_border_psf(image, factor: int = 1, max_half_length: int | None = None,
                        radii=None, fit_depth: int | None = None,
                        plate_model: str = "free", ridge: float = 1e-3) -> BorderEstimate:
    """Fit motion and disc models to the four border ESFs; keep the better."""
    m, frame = MARGIN // factor, max(1, FRAME // factor)
    max_l = max_half_length if max_half_length is not None else 22 // factor
    radii = radii if radii is not None else tuple(np.arange(0.5, 6.01 / factor, 0.5))
    profiles = edge_profiles(image, factor)
    delta = np.ones(1)
    rss_none = _fit_profiles(profiles, delta, delta, m, frame, fit_depth, plate_model, ridge)

    best_m = (rss_none, 0, 0.0)
    for length in range(1, max_l + 1):
        for angle in ANGLES:
            px, py = _projections("motion", length, angle)
            rss = _fit_profiles(profiles, px, py, m, frame, fit_depth, plate_model, ridge)
            if rss < best_m[0]:
                best_m = (rss, length, float(angle))
    if best_m[1] > 0:                  # refine: 1 degree and +-1 px around the coarse optimum
        l0, a0 = best_m[1], best_m[2]
        for length in range(max(1, l0 - 1), min(max_l, l0 + 1) + 1):
            for angle in range(int(a0) - 2, int(a0) + 3):
                if not 0 <= angle <= 90:
                    continue
                px, py = _projections("motion", length, float(angle))
                rss = _fit_profiles(profiles, px, py, m, frame, fit_depth, plate_model, ridge)
                if rss < best_m[0]:
                    best_m = (rss, length, float(angle))
    best_d = (rss_none, 0.0)
    for radius in radii:
        px, py = _projections("disk", float(radius), 0.0)
        rss = _fit_profiles(profiles, px, py, m, frame, fit_depth, plate_model, ridge)
        if rss < best_d[0]:
            best_d = (rss, float(radius))

    out = BorderEstimate(kind="none", psf=np.ones((1, 1)), rss_motion=best_m[0],
                         rss_disk=best_d[0], rss_none=rss_none)
    if best_m[1] == 0 and best_d[1] == 0:
        return out
    if best_m[0] <= best_d[0] and best_m[1] > 0:
        length, angle = best_m[1], best_m[2]
        if 0 < angle < 90:                      # theta vs 180 - theta: corners decide
            size = m + 12 // factor
            cands = {a: make_motion_psf(length, a) for a in (angle, 180.0 - angle)}
            res = {a: _corner_residual(image, k, m, size, factor) for a, k in cands.items()}
            angle = min(res, key=res.get)
            out.info["corner_rss"] = res
        out.kind, out.half_length, out.angle = "motion", length, angle
        out.psf = make_motion_psf(length, angle).astype(np.float64)
    else:
        out.kind, out.radius = "disk", best_d[1]
        out.psf = make_defocus_psf(best_d[1]).astype(np.float64)
    return out
