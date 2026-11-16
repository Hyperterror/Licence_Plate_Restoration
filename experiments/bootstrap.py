"""Bootstrap confidence intervals over plates (experiments only, not the package).

The unit of resampling is the **plate**: the rows of one plate (BSNR levels,
factors) share the same text, font and blur, so they are not independent.
Each statistic is first averaged within a plate, then plates are resampled
with replacement.

* :func:`bootstrap_ci` -- percentile CI of the mean of per-plate values.
* :func:`paired_bootstrap_ci` -- CI of mean(a - b) over plates present in
  both arms; the same resampled plates are used for both, which removes the
  plate-to-plate variation shared by the two arms.

CIs are percentile intervals of the 1000 resampled means.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

N_RESAMPLES = 1000
SEED = 20261116


def _percentile_ci(stats: np.ndarray, level: float) -> tuple[float, float]:
    s = np.sort(stats)
    lo = s[int(np.floor((1 - level) / 2 * (len(s) - 1)))]
    hi = s[int(np.ceil((1 + level) / 2 * (len(s) - 1)))]
    return float(lo), float(hi)


def per_plate(df: pd.DataFrame, value: str, plate: str = "plate_id") -> pd.Series:
    """Mean of ``value`` within each plate."""
    return df.groupby(plate)[value].mean()


def bootstrap_ci(values: pd.Series | np.ndarray, n: int = N_RESAMPLES, level: float = 0.95,
                 seed: int = SEED) -> tuple[float, float, float]:
    """``(mean, lo, hi)`` of per-plate values; NaN CI when fewer than 2 plates."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan"), float("nan"), float("nan")
    if v.size < 2:
        return float(v.mean()), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, size=(n, v.size))
    lo, hi = _percentile_ci(v[idx].mean(axis=1), level)
    return float(v.mean()), lo, hi


def paired_bootstrap_ci(a: pd.Series, b: pd.Series, n: int = N_RESAMPLES,
                        level: float = 0.95, seed: int = SEED) -> tuple[float, float, float, int]:
    """``(mean(a - b), lo, hi, n_plates)`` over plates (index) present in both."""
    joined = pd.concat([a.rename("a"), b.rename("b")], axis=1, join="inner").dropna()
    diff = (joined["a"] - joined["b"]).to_numpy()
    mean, lo, hi = bootstrap_ci(diff, n, level, seed)
    return mean, lo, hi, int(diff.size)
