"""Total-variation (TV) regularised deconvolution, from scratch.

Problem
-------
Given a degraded image ``g`` and a blur kernel ``h``, find

.. math:: \\hat f = \\arg\\min_f \\; \\tfrac12 \\| h * f - g \\|_2^2
                     + \\lambda \\, \\mathrm{TV}(f),
          \\qquad
          \\mathrm{TV}(f) = \\sum_{i,j} \\sqrt{(D_x f)_{ij}^2 + (D_y f)_{ij}^2}

(isotropic TV; ``D_x``, ``D_y`` are circular forward differences, so every
operator is diagonalised by the 2-D DFT, matching the circular-convolution
model of :mod:`license_plate_restoration.restoration`).  TV favours
piecewise-constant images, which is what a plate (dark glyphs on a flat
background) is.

Algorithm: ADMM (Wang, Yang, Yin & Zhang 2008; Boyd et al. 2011, sec. 3)
--------------------------------------------------------------------------
Introduce ``d = D f`` (two channels) and the scaled dual ``u``.  With penalty
``rho`` each iteration is

1. **f-step** (quadratic, solved exactly by FFT):

   .. math:: (H^T H + \\rho D^T D) f = H^T g + \\rho D^T (d - u)

   .. math:: F = \\frac{\\bar H G + \\rho(\\bar{D_x}\\,\\mathcal F(d_x-u_x)
                                     + \\bar{D_y}\\,\\mathcal F(d_y-u_y))}
                      {|H|^2 + \\rho (|D_x|^2 + |D_y|^2)}

   The denominator is positive everywhere: ``|H(0,0)| = 1`` at DC and
   ``|D_x|^2 + |D_y|^2 > 0`` elsewhere.
2. **d-step** (isotropic shrinkage, the proximal map of
   ``(lambda / rho) ||.||_2`` per pixel): with ``v = D f + u``,

   .. math:: d = \\max\\left(1 - \\frac{\\lambda / \\rho}{\\|v\\|_2}, 0\\right) v
3. **dual step**: ``u <- u + D f - d``.

The iterate is initialised at ``f = g``, ``d = D g``, ``u = 0``.  The default
penalty is ``rho = RHO_FACTOR * lambda`` (ADMM converges for any
``rho > 0``; tying it to ``lambda`` keeps the shrinkage threshold
``lambda / rho`` fixed, so one iteration count behaves alike across ``lambda``).

Only NumPy is used (FFT, element-wise arithmetic).  The kernel's transfer
function comes from :func:`restoration.psf_frequency_response`, so the
centring convention is identical to the Wiener / CLS filters.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from license_plate_restoration.restoration import (
    PSF_SUM_TOL,
    clip_unit_interval,
    psf_frequency_response,
    validate_image,
)

RHO_FACTOR = 10.0
TV_LAMBDAS = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)
TV_ITERATIONS = (10, 30, 100)


def encode_tv(lam: float, iterations: int) -> float:
    """One number for the (lambda, iterations) pair, for results tables:
    ``iterations * 100 + index of lambda in TV_LAMBDAS``."""
    idx = [i for i, v in enumerate(TV_LAMBDAS) if np.isclose(v, lam, rtol=1e-9, atol=0)]
    if not idx:
        raise ValueError(f"lambda {lam} is not in TV_LAMBDAS")
    return float(int(iterations) * 100 + idx[0])


def decode_tv(code: float) -> tuple[float, int]:
    """Inverse of :func:`encode_tv`."""
    code = int(round(float(code)))
    return TV_LAMBDAS[code % 100], code // 100


def _difference_responses(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """DFT of the circular forward differences ``f[i, j+1] - f[i, j]`` (x) and
    ``f[i+1, j] - f[i, j]`` (y)."""
    rows, cols = shape
    wx = np.exp(2j * np.pi * np.arange(cols) / cols) - 1.0
    wy = np.exp(2j * np.pi * np.arange(rows) / rows) - 1.0
    return np.broadcast_to(wx[None, :], shape), np.broadcast_to(wy[:, None], shape)


def gradient(f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Circular forward differences ``(D_x f, D_y f)``."""
    return np.roll(f, -1, axis=1) - f, np.roll(f, -1, axis=0) - f


def total_variation(f: np.ndarray) -> float:
    """Isotropic TV with circular forward differences."""
    gx, gy = gradient(np.asarray(f, dtype=np.float64))
    return float(np.sqrt(gx * gx + gy * gy).sum())


def tv_objective(f: np.ndarray, g: np.ndarray, response: np.ndarray, lam: float) -> float:
    """``0.5 * ||h * f - g||^2 + lam * TV(f)`` with ``h`` given by its DFT."""
    hf = np.real(np.fft.ifft2(response * np.fft.fft2(f)))
    r = hf - g
    return float(0.5 * (r * r).sum() + lam * total_variation(f))


@dataclass
class TVResult:
    image: np.ndarray                                    # final iterate, clipped
    snapshots: dict[int, np.ndarray] = field(default_factory=dict)  # clipped, per checkpoint
    objective: list[float] = field(default_factory=list)  # per iteration (unclipped f)
    snapshot_ms: dict[int, float] = field(default_factory=dict)  # wall time to each checkpoint


def tv_deconvolve(image, psf, lam: float, iterations: int = 100, *,
                  rho: float | None = None, checkpoints=(),
                  track_objective: bool = False, centre: str = "auto",
                  tol: float = PSF_SUM_TOL) -> TVResult:
    """ADMM for ``min 0.5 ||h*f - g||^2 + lam TV(f)`` (see module docstring).

    ``checkpoints``: iteration counts at which a clipped copy of the iterate is
    stored (the run to ``k`` iterations is the same computation as the first
    ``k`` iterations of a longer run, so one run serves several counts).
    """
    start = time.perf_counter()
    g = validate_image(image, name="image").astype(np.float64)
    lam = float(lam)
    if not np.isfinite(lam) or lam <= 0:
        raise ValueError(f"lam must be a positive finite number, got {lam}")
    iterations = int(iterations)
    if iterations < 1:
        raise ValueError(f"iterations must be >= 1, got {iterations}")
    rho = RHO_FACTOR * lam if rho is None else float(rho)
    if not np.isfinite(rho) or rho <= 0:
        raise ValueError(f"rho must be a positive finite number, got {rho}")
    checkpoints = sorted({int(k) for k in checkpoints if 1 <= int(k) <= iterations})

    response = psf_frequency_response(psf, g.shape, tol=tol, centre=centre)
    dxr, dyr = _difference_responses(g.shape)
    numerator_data = np.conj(response) * np.fft.fft2(g)
    denominator = np.abs(response) ** 2 + rho * (np.abs(dxr) ** 2 + np.abs(dyr) ** 2)
    threshold = lam / rho

    f = g.copy()
    dx, dy = gradient(f)
    ux = np.zeros_like(f)
    uy = np.zeros_like(f)
    out = TVResult(image=np.empty(0))
    for k in range(1, iterations + 1):
        rhs = numerator_data + rho * (np.conj(dxr) * np.fft.fft2(dx - ux)
                                      + np.conj(dyr) * np.fft.fft2(dy - uy))
        f = np.real(np.fft.ifft2(rhs / denominator))
        gx, gy = gradient(f)
        vx, vy = gx + ux, gy + uy
        norm = np.sqrt(vx * vx + vy * vy)
        scale = np.maximum(1.0 - threshold / np.maximum(norm, 1e-300), 0.0)
        dx, dy = scale * vx, scale * vy
        ux, uy = vx - dx, vy - dy
        if track_objective:
            out.objective.append(tv_objective(f, g, response, lam))
        if k in checkpoints:
            out.snapshots[k] = clip_unit_interval(f, name="restored image")
            out.snapshot_ms[k] = (time.perf_counter() - start) * 1000.0
    out.image = clip_unit_interval(f, name="restored image")
    return out


def tv_filter(image, psf, lam: float, iterations: int = 100, **kwargs) -> np.ndarray:
    """Restored image (``float32``, clipped to [0, 1]); see :func:`tv_deconvolve`."""
    return tv_deconvolve(image, psf, lam, iterations, **kwargs).image
