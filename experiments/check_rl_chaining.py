"""Check: does chaining richardson_lucy_filter via initial_estimate reproduce one long run?

For 3 test plates (mixed blur, factor 1) and the oracle snapshot grid
k in {1, 5, 10, 15, 20, 30, 50, 100}, compare
  chained:  r_k = RL(g, h, k - k_prev, initial_estimate=r_{k_prev})
  single:   RL(g, h, k)
by max |difference|.  restoration.py is not modified.

Usage:  python -m experiments.check_rl_chaining
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.splits import load_splits
from license_plate_restoration.restoration import richardson_lucy_filter

SNAPSHOTS = (1, 5, 10, 15, 20, 30, 50, 100)
NPZ = "license_plate_restoration/data/degraded/degraded.npz"
CSV = "license_plate_restoration/data/degraded/degraded.csv"


def chained(g, h, clip_intermediate):
    out, prev, est = {}, 0, None
    for k in SNAPSHOTS:
        est = richardson_lucy_filter(g, h, k - prev, initial_estimate=est,
                                     clip_intermediate=clip_intermediate)
        out[k], prev = est, k
    return out


def main() -> None:
    log = pd.read_csv(CSV).merge(load_splits(), on="plate_id")
    rows = log[(log.split == "test") & (log.source == "synthetic")
               & (log.blur_length > 0) & (log.downsample_factor == 1)
               & (log.bsnr_db == 30.0)].head(3)
    archive = np.load(NPZ)
    records = []
    for _, r in rows.iterrows():
        g, h = archive[f"{r.key}_img"], archive[f"{r.key}_psf"]
        for clip in (False, True):
            ch = chained(g, h, clip)
            for k in SNAPSHOTS:
                single = richardson_lucy_filter(g, h, k, clip_intermediate=clip)
                records.append({"key": r.key, "clip_intermediate": clip, "k": k,
                                "max_abs_diff": float(np.abs(ch[k] - single).max())})
    res = pd.DataFrame(records)
    res.to_csv("experiments/results/ocr/rl_chaining_check.csv", index=False)
    print(res.pivot_table(index=["clip_intermediate", "k"], columns="key",
                          values="max_abs_diff").to_string(float_format=lambda v: f"{v:.2e}"))


if __name__ == "__main__":
    main()
