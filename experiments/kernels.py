"""Resolution-matched kernels for the Phase 6 rerun (H1 / M2 of
docs/code_review_team.md).

``effective_psf_centred`` is the exact function proposed for
``license_plate_restoration.degradation.effective_psf`` in
docs/proposed_fix_effective_psf.md.  It lives here so the rerun code can be
prepared and piloted before Ishit applies the change; once the fix is in
``degradation.py`` and ``degraded.npz`` is regenerated, the runner reads the
stored kernels again (``--x2-kernel stored``) and ``check_stored_matches`` can
confirm they are identical to this function's output.
"""

from __future__ import annotations

import numpy as np

from license_plate_restoration.psf_builder import (
    combine_psfs,
    make_defocus_psf,
    make_motion_psf,
)


def effective_psf_centred(psf: np.ndarray, factor: int) -> np.ndarray:
    """Kernel of a ``factor``-decimated image: odd-sized, centred, non-negative.

    Block-mean decimation ``D`` is a ``factor x factor`` box followed by keeping
    one sample per block.  The low-resolution kernel is the response of
    ``D(h * .)`` to one low-resolution pixel: a ``factor x factor`` block of
    unit mass, aligned with the decimation cells, is blurred with ``h`` at full
    resolution and block-averaged.  Because the block and the cells share one
    grid, the response is centred on a low-resolution sample, so

    * its size is odd, ``2 * ceil(r / factor) + 1`` per axis (``r`` = kernel
      radius), and its centre of mass is the middle sample (no half-pixel
      phase ramp is ever needed);
    * it is a sum of non-negative terms, so it stays non-negative (FFT round-off
      below 0 is clipped) and sums to 1 after normalisation.

    ``factor == 1`` and a 1x1 delta return a copy, as before.
    """
    kernel = np.asarray(psf, dtype=np.float64)
    factor = int(factor)
    if factor < 1:
        raise ValueError(f"factor must be >= 1, got {factor}")
    if factor == 1 or kernel.size == 1:
        return kernel.astype(np.float32).copy()

    kh, kw = kernel.shape
    ry, rx = kh // 2, kw // 2
    hy, hx = -(-ry // factor), -(-rx // factor)            # ceil(r / factor)
    ny, nx = 2 * hy + 1, 2 * hx + 1                         # low-res size, odd
    canvas = np.zeros((ny * factor, nx * factor))
    canvas[hy * factor:(hy + 1) * factor, hx * factor:(hx + 1) * factor] = 1.0

    # Circular convolution on a canvas that already contains the full support
    # (no wrap: hy * factor >= ry and hx * factor >= rx), kernel centre at (0, 0).
    padded = np.zeros_like(canvas)
    padded[:kh, :kw] = kernel
    padded = np.roll(padded, (-ry, -rx), axis=(0, 1))
    blurred = np.real(np.fft.ifft2(np.fft.fft2(canvas) * np.fft.fft2(padded)))

    low = blurred.reshape(ny, factor, nx, factor).mean(axis=(1, 3))
    low = np.maximum(low, 0.0)
    total = float(low.sum())
    if total <= 0.0:
        return np.array([[1.0]], dtype=np.float32)
    return (low / total).astype(np.float32)


def true_psf(blur_length: int, angle: float, defocus_radius: int) -> np.ndarray:
    """The full-resolution kernel of a grid row, rebuilt from its logged parameters."""
    return combine_psfs(make_motion_psf(int(blur_length), float(angle)),
                        make_defocus_psf(int(defocus_radius)))


def oracle_psf(row, archive, x2_kernel: str = "stored") -> np.ndarray:
    """Oracle kernel of a grid row: the stored one, or (x2 only) the centred one."""
    factor = int(row["downsample_factor"])
    if factor == 1 or x2_kernel == "stored":
        return archive[f"{row['key']}_psf"]
    full = true_psf(row["blur_length"], row["angle"], row["defocus_radius"])
    return effective_psf_centred(full, factor)


def check_stored_matches(grid, archive, n: int = 200, seed: int = 0) -> float:
    """Max |stored x2 kernel - effective_psf_centred| over ``n`` random x2 rows
    (shapes must match).  Returns inf on any shape mismatch."""
    rng = np.random.default_rng(seed)
    rows = grid[grid.downsample_factor == 2]
    worst = 0.0
    for r in rows.iloc[rng.choice(len(rows), size=min(n, len(rows)), replace=False)].itertuples():
        stored = archive[f"{r.key}_psf"]
        new = effective_psf_centred(true_psf(r.blur_length, r.angle, r.defocus_radius), 2)
        if stored.shape != new.shape:
            return float("inf")
        worst = max(worst, float(np.abs(stored - new).max()))
    return worst
