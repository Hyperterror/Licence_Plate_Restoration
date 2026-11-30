"""Blind kernel estimation for text images with an L0 intensity + gradient prior.

Implemented from the equations of Pan, Hu, Su & Yang, "Deblurring Text Images
via L0-Regularized Intensity and Gradient Prior" (CVPR 2014).  No published
implementation was consulted; every step below is written from the model.

Model and prior
---------------
``y = k * x + n`` (circular convolution).  Text prior

.. math:: P(x) = \\sigma \\|x\\|_0 + \\|\\nabla x\\|_0

(number of non-zero pixels plus number of pixels with a non-zero gradient).

Latent step (half-quadratic splitting)
--------------------------------------
``min_x ||k*x - y||^2 + lam P(x)`` with auxiliaries ``u ~ x`` and
``g = (g_h, g_v) ~ grad x``::

    min ||k*x - y||^2 + beta ||x - u||^2 + mu ||grad x - g||^2
        + lam (sigma ||u||_0 + ||g||_0)

* u-step: ``u = x`` where ``x^2 >= lam sigma / beta``, else 0;
* g-step: ``g = grad x`` where ``g_h^2 + g_v^2 >= lam / mu``, else 0;
* x-step (FFT, closed form)::

    X = (conj(K) Y + beta U + mu (conj(Dh) Gh + conj(Dv) Gv))
        / (|K|^2 + beta + mu (|Dh|^2 + |Dv|^2))

* continuation: ``beta`` from ``2 lam sigma`` doubling to ``beta_max``; for each
  beta, ``mu`` from ``2 lam`` doubling to ``mu_max``.

Kernel step (gradient domain, Tikhonov)
---------------------------------------
``min_k sum_d ||d x * k - d y||^2 + gamma ||k||^2`` ->
``K = sum_d conj(F(d x)) F(d y) / (sum_d |F(d x)|^2 + gamma)``; then crop to the
support, negatives to 0, entries below ``kernel_threshold * max`` to 0, sum to 1,
re-centre on the centre of mass (so ``psf_builder.psf_is_valid`` holds).

Coarse-to-fine: image pyramid with ratio ``1/sqrt(2)`` (own bilinear
resampling), kernel started as a delta at the coarsest level and upsampled
between levels; ``lam`` decays by 1.1 per iteration down to ``lam_min``.

Polarity (our convention, not in the paper): the intensity term assumes a zero
background, so the estimation runs on ``z = s (y - b)`` (``b`` = the most
frequent intensity, i.e. the plate background) with
``s = +-1`` making the text positive.  The map is affine and the kernel sums to
one, so a kernel for ``z`` is a kernel for ``y``.

NumPy only (FFT, element-wise arithmetic).  Deterministic: no random numbers
are drawn (``seed`` is accepted for interface symmetry and recorded).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

SCALE = 1.0 / np.sqrt(2.0)


@dataclass
class L0Params:
    lam: float = 4e-3            # weight of the prior in the latent step
    lam_min: float = 1e-4
    lam_decay: float = 1.1
    sigma: float = 1.0           # weight of ||x||_0 relative to ||grad x||_0
    gamma: float = 50.0          # Tikhonov weight of the kernel step
    beta_max: float = 8.0
    mu_max: float = 1e3
    iterations: int = 3          # latent / kernel alternations per level
    kernel_threshold: float = 0.15


@dataclass
class L0Result:
    psf: np.ndarray                      # odd, centred, non-negative, sums to 1
    latent: np.ndarray                   # last latent estimate (polarity-normalised)
    info: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Small numerical helpers (own implementations)
# --------------------------------------------------------------------------- #
def resize_bilinear(image: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Bilinear resampling with pixel centres aligned (edge values replicated)."""
    image = np.asarray(image, dtype=np.float64)
    rows, cols = image.shape
    out_r, out_c = int(shape[0]), int(shape[1])
    r = (np.arange(out_r) + 0.5) * rows / out_r - 0.5
    c = (np.arange(out_c) + 0.5) * cols / out_c - 0.5
    r = np.clip(r, 0, rows - 1)
    c = np.clip(c, 0, cols - 1)
    r0 = np.floor(r).astype(int)
    c0 = np.floor(c).astype(int)
    r1 = np.minimum(r0 + 1, rows - 1)
    c1 = np.minimum(c0 + 1, cols - 1)
    wr = (r - r0)[:, None]
    wc = (c - c0)[None, :]
    top = image[r0][:, c0] * (1 - wc) + image[r0][:, c1] * wc
    bot = image[r1][:, c0] * (1 - wc) + image[r1][:, c1] * wc
    return top * (1 - wr) + bot * wr


def _diff_responses(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    rows, cols = shape
    dh = np.exp(2j * np.pi * np.arange(cols) / cols) - 1.0
    dv = np.exp(2j * np.pi * np.arange(rows) / rows) - 1.0
    return (np.broadcast_to(dh[None, :], shape).copy(),
            np.broadcast_to(dv[:, None], shape).copy())


def _grad(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.roll(x, -1, axis=1) - x, np.roll(x, -1, axis=0) - x


def kernel_to_otf(kernel: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """DFT of an odd, centred kernel placed with its centre at the origin."""
    kh, kw = kernel.shape
    pad = np.zeros(shape)
    pad[:kh, :kw] = kernel
    pad = np.roll(pad, (-(kh // 2), -(kw // 2)), axis=(0, 1))
    return np.fft.fft2(pad)


def _otf_to_kernel(spectrum: np.ndarray, size: int) -> np.ndarray:
    full = np.real(np.fft.ifft2(spectrum))
    r = size // 2
    full = np.roll(full, (r, r), axis=(0, 1))
    return full[:size, :size]


def centre_kernel(kernel: np.ndarray) -> np.ndarray:
    """Integer shift that puts the centre of mass on the middle pixel."""
    k = np.asarray(kernel, dtype=np.float64)
    size = k.shape[0]
    for _ in range(3):
        total = k.sum()
        if total <= 0:
            break
        idx = np.arange(size)
        cr = (k.sum(axis=1) * idx).sum() / total
        cc = (k.sum(axis=0) * idx).sum() / total
        sr, sc = int(round(size // 2 - cr)), int(round(size // 2 - cc))
        if sr == 0 and sc == 0:
            break
        pad = np.zeros((3 * size, 3 * size))
        pad[size:2 * size, size:2 * size] = k
        pad = np.roll(pad, (sr, sc), axis=(0, 1))
        k = pad[size:2 * size, size:2 * size]
    s = k.sum()
    return k / s if s > 0 else k


def centre_exact(kernel: np.ndarray) -> np.ndarray:
    """Integer centring, then the sub-pixel remainder (used on the final kernel).

    The kernel is first padded by 2 px per side (it stays odd), so that neither
    shift cuts off mass at the border; the output is therefore 4 px larger."""
    k0 = np.asarray(kernel, dtype=np.float64)
    k = np.zeros((k0.shape[0] + 4, k0.shape[1] + 4))
    k[2:-2, 2:-2] = k0
    k = centre_kernel(k)
    size = k.shape[0]
    # Sub-pixel remainder (|offset| <= 0.5): a linear-interpolation shift moves
    # the centre of mass by exactly the shift and keeps k >= 0 and sum 1.  An
    # off-centre kernel would otherwise be phase-shifted by the restoration
    # (``centre="auto"``), which gives it negative lobes that RL refuses.
    for _ in range(2):
        if k.sum() <= 0:
            break
        idx = np.arange(size)
        for axis in (0, 1):
            prof = k.sum(axis=1 - axis)
            d = size // 2 - (prof * idx).sum() / prof.sum()     # wanted shift
            if abs(d) < 1e-9:
                continue
            step = 1 if d > 0 else -1
            moved = np.roll(k, step, axis=axis)
            edge = [slice(None)] * 2
            edge[axis] = 0 if step > 0 else size - 1
            moved[tuple(edge)] = 0.0                            # no wrap-around
            k = (1 - abs(d)) * k + abs(d) * moved
        k = k / k.sum()
    return k


def clean_kernel(kernel: np.ndarray, threshold: float) -> np.ndarray:
    k = np.maximum(np.asarray(kernel, dtype=np.float64), 0.0)
    if k.max() <= 0:
        out = np.zeros_like(k)
        out[k.shape[0] // 2, k.shape[1] // 2] = 1.0
        return out
    k[k < threshold * k.max()] = 0.0
    k /= k.sum()
    return centre_kernel(k)


def _odd(n: float, minimum: int = 3) -> int:
    n = max(int(round(n)), minimum)
    return n if n % 2 else n + 1


# --------------------------------------------------------------------------- #
# The two sub-problems
# --------------------------------------------------------------------------- #
def latent_l0(y: np.ndarray, kernel: np.ndarray, lam: float, p: L0Params) -> np.ndarray:
    """Half-quadratic splitting for ``min ||k*x - y||^2 + lam (sigma||x||_0 + ||grad x||_0)``."""
    K = kernel_to_otf(kernel, y.shape)
    Dh, Dv = _diff_responses(y.shape)
    KtY = np.conj(K) * np.fft.fft2(y)
    K2 = np.abs(K) ** 2
    D2 = np.abs(Dh) ** 2 + np.abs(Dv) ** 2
    x = y.copy()
    beta = 2.0 * lam * p.sigma
    while beta < p.beta_max:
        u = np.where(x * x >= lam * p.sigma / beta, x, 0.0)
        U = np.fft.fft2(u)
        mu = 2.0 * lam
        while mu < p.mu_max:
            gh, gv = _grad(x)
            keep = gh * gh + gv * gv >= lam / mu
            gh, gv = np.where(keep, gh, 0.0), np.where(keep, gv, 0.0)
            num = KtY + beta * U + mu * (np.conj(Dh) * np.fft.fft2(gh)
                                         + np.conj(Dv) * np.fft.fft2(gv))
            x = np.real(np.fft.ifft2(num / (K2 + beta + mu * D2)))
            mu *= 2.0
        beta *= 2.0
    return x


def kernel_step(x: np.ndarray, y: np.ndarray, size: int, p: L0Params) -> np.ndarray:
    """Gradient-domain Tikhonov kernel estimate, cleaned and centred."""
    num = np.zeros(y.shape, dtype=complex)
    den = np.zeros(y.shape)
    for dx, dy in zip(_grad(x), _grad(y)):
        Fx, Fy = np.fft.fft2(dx), np.fft.fft2(dy)
        num += np.conj(Fx) * Fy
        den += np.abs(Fx) ** 2
    k = _otf_to_kernel(num / (den + p.gamma), size)
    return clean_kernel(k, p.kernel_threshold)


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def background_level(image: np.ndarray, bins: int = 64) -> float:
    """Most frequent intensity (centre of the fullest of ``bins`` equal bins over
    [min, max]): the plate background, which is the largest flat region and
    survives blurring, unlike the median."""
    y = np.asarray(image, dtype=np.float64)
    lo, hi = float(y.min()), float(y.max())
    if hi - lo < 1e-12:
        return lo
    idx = np.minimum(((y - lo) / (hi - lo) * bins).astype(int), bins - 1)
    counts = np.bincount(idx.ravel(), minlength=bins)
    j = int(np.argmax(counts))
    return lo + (j + 0.5) * (hi - lo) / bins


def polarity_normalise(image: np.ndarray) -> tuple[np.ndarray, int, float]:
    """``z = s (y - b)`` with ``b`` the background level and ``s`` making the
    text (the pixels far from the background) positive."""
    y = np.asarray(image, dtype=np.float64)
    b = background_level(y)
    s = 1 if (y.max() - b) >= (b - y.min()) else -1
    return s * (y - b), s, b


def estimate_kernel_l0(image, kernel_size: int, params: L0Params | None = None,
                       seed: int = 0) -> L0Result:
    """Blind kernel of odd size ``kernel_size`` for a blurred text image."""
    p = params or L0Params()
    start = time.perf_counter()
    kernel_size = _odd(kernel_size)
    z, s, b = polarity_normalise(image)

    # pyramid: level 0 = full size; coarsest has a kernel of about 3 px
    n_levels = max(1, int(np.ceil(np.log(3.0 / kernel_size) / np.log(SCALE))) + 1)
    levels = []
    for lvl in range(n_levels):
        f = SCALE ** lvl
        shape = (max(8, int(round(z.shape[0] * f))), max(8, int(round(z.shape[1] * f))))
        levels.append((shape, _odd(kernel_size * f)))
    levels = levels[::-1]

    k = np.zeros((levels[0][1], levels[0][1]))
    k[levels[0][1] // 2, levels[0][1] // 2] = 1.0
    lam = p.lam
    x = None
    for shape, ksz in levels:
        y = z if shape == z.shape else resize_bilinear(z, shape)
        if k.shape[0] != ksz:
            k = clean_kernel(resize_bilinear(k, (ksz, ksz)), 0.0)
        for _ in range(p.iterations):
            x = latent_l0(y, k, lam, p)
            k = kernel_step(x, y, ksz, p)
            lam = max(lam / p.lam_decay, p.lam_min)
    info = {"levels": len(levels), "polarity": s, "background": b, "seed": seed,
            "ms": (time.perf_counter() - start) * 1000.0}
    return L0Result(psf=centre_exact(k), latent=x, info=info)


def kernel_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Maximum normalised cross-correlation of two kernels over integer shifts
    (1 = identical up to a translation)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    n = max(a.shape[0], b.shape[0]) * 2 + 1, max(a.shape[1], b.shape[1]) * 2 + 1
    A = np.fft.fft2(a, s=n)
    B = np.fft.fft2(b, s=n)
    corr = np.real(np.fft.ifft2(A * np.conj(B)))
    denom = np.sqrt((a * a).sum() * (b * b).sum())
    return float(corr.max() / denom) if denom > 0 else 0.0
