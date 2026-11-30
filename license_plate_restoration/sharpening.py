"""Unsharp masking: the "effort level 1" baseline for step 6/7.

Deconvolution needs a blur model; unsharp masking does not.  It boosts the
detail the blur weakened by adding back a multiple of the high-pass residual,

.. math:: \\hat f = g + \\alpha\\,(g - G_\\sigma * g),

where ``G_sigma * g`` is a Gaussian low-pass of the observation.  It is the
answer to "does deconvolution beat simple sharpening?": any restoration
method that cannot beat this, at the same tuning effort, is not earning its
blur model.

Everything is NumPy only.  The Gaussian blur is an FFT convolution of the
reflect-padded image with a sampled, normalised Gaussian kernel centred on the
FFT origin (the same construction as ``degradation.blur_fft``), so there is
no wrap-around and no shift.
"""

from __future__ import annotations

import math

import numpy as np

#: Kernel radius in standard deviations; the truncated mass is < 3e-9.
GAUSSIAN_TRUNCATE = 6.0


def gaussian_kernel(sigma: float) -> np.ndarray:
    """Normalised 2-D Gaussian kernel of side ``2 * ceil(truncate * sigma) + 1``."""
    sigma = float(sigma)
    if not math.isfinite(sigma) or sigma <= 0.0:
        raise ValueError(f"sigma must be a positive finite number, got {sigma!r}")
    radius = int(math.ceil(GAUSSIAN_TRUNCATE * sigma))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    g1 = np.exp(-0.5 * (x / sigma) ** 2)
    g1 /= g1.sum()
    return np.outer(g1, g1)


def gaussian_blur(image: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian low-pass via the FFT, reflect-padded so the frame does not wrap.

    Returns ``float64`` of the input's shape.  A constant image is returned
    unchanged (the kernel sums to 1).
    """
    img = np.asarray(image, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError(f"image must be 2-D, got shape {img.shape}")
    kernel = gaussian_kernel(sigma)
    rows, cols = img.shape
    radius = kernel.shape[0] // 2
    pad = min(radius, rows - 1, cols - 1)
    padded = np.pad(img, pad, mode="reflect") if pad > 0 else img.copy()
    if kernel.shape[0] > min(padded.shape):
        raise ValueError(f"sigma {sigma} is too large for an image of shape {img.shape}")
    centred = np.zeros(padded.shape, dtype=np.float64)
    centred[:kernel.shape[0], :kernel.shape[1]] = kernel
    centred = np.roll(centred, (-radius, -radius), axis=(0, 1))
    blurred = np.real(np.fft.ifft2(np.fft.fft2(padded) * np.fft.fft2(centred)))
    return blurred[pad:pad + rows, pad:pad + cols]


def unsharp_mask(image: np.ndarray, alpha: float, sigma: float) -> np.ndarray:
    """``g + alpha * (g - G_sigma * g)``, clipped to ``[0, 1]`` (``float32``).

    ``alpha = 0`` returns the input; larger ``alpha`` sharpens more, larger
    ``sigma`` sharpens coarser detail.
    """
    alpha = float(alpha)
    if not math.isfinite(alpha) or alpha < 0.0:
        raise ValueError(f"alpha must be a non-negative finite number, got {alpha!r}")
    img = np.asarray(image, dtype=np.float64)
    out = img + alpha * (img - gaussian_blur(img, sigma))
    return np.clip(out, 0.0, 1.0).astype(np.float32)


#: The baseline sweep: alpha in {0.5, 1, 2, 3} x sigma in {1, 2, 3}.
UNSHARP_ALPHAS = (0.5, 1.0, 2.0, 3.0)
UNSHARP_SIGMAS = (1.0, 2.0, 3.0)


def encode_unsharp(alpha: float, sigma: float) -> float:
    """One number per (alpha, sigma) for the benchmark's ``param_value``:
    ``10 * sigma + alpha`` (e.g. sigma 2, alpha 0.5 -> 20.5)."""
    return 10.0 * float(sigma) + float(alpha)


def decode_unsharp(code: float) -> tuple[float, float]:
    """Inverse of :func:`encode_unsharp`: ``(alpha, sigma)``."""
    sigma = math.floor(float(code) / 10.0 + 1e-9)
    return round(float(code) - 10.0 * sigma, 6), float(sigma)
