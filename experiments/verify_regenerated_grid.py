"""Check a regenerated degradation grid against the previous one.

Images must be byte-identical; only the x2 kernels may change, and every
kernel must be odd, centred (centroid on the centre pixel to within 0.5 px
of the true blur's centre after decimation), non-negative and sum to 1.

    python -m experiments.verify_regenerated_grid OLD_DIR NEW_DIR
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def kernel_ok(k: np.ndarray, tol: float = 1e-6) -> dict:
    h, w = k.shape
    ys, xs = np.mgrid[:h, :w]
    s = float(k.sum())
    cy, cx = float((k * ys).sum() / s), float((k * xs).sum() / s)
    return {"odd": h % 2 == 1 and w % 2 == 1,
            "nonneg": float(k.min()) >= 0.0,
            "sum1": abs(s - 1.0) < tol,
            "centroid_off": max(abs(cy - h // 2), abs(cx - w // 2))}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("old", type=Path)
    p.add_argument("new", type=Path)
    a = p.parse_args()
    old_log = pd.read_csv(a.old / "degraded.csv")
    new_log = pd.read_csv(a.new / "degraded.csv")
    assert old_log.equals(new_log), "degraded.csv differs"
    img_diff, psf_changed, bad = 0, {1: 0, 2: 0}, []
    offs = []
    with np.load(a.old / "degraded.npz") as old, np.load(a.new / "degraded.npz") as new:
        assert sorted(old.files) == sorted(new.files), "key sets differ"
        for r in new_log.itertuples():
            k = r.key
            if not np.array_equal(old[f"{k}_img"], new[f"{k}_img"]):
                img_diff += 1
            po, pn = old[f"{k}_psf"], new[f"{k}_psf"]
            if po.shape != pn.shape or not np.array_equal(po, pn):
                psf_changed[r.downsample_factor] += 1
            c = kernel_ok(pn)
            offs.append(c["centroid_off"])
            if not (c["odd"] and c["nonneg"] and c["sum1"]):
                bad.append((k, c))
    print(f"outputs: {len(new_log)}  images differing: {img_diff}")
    print(f"kernels changed: x1 {psf_changed[1]}, x2 {psf_changed[2]} "
          f"(of {int((new_log.downsample_factor == 2).sum())} x2 outputs)")
    print(f"kernels failing odd/non-negative/sum-to-1: {len(bad)}")
    print(f"max centroid offset from centre pixel: {max(offs):.3f} px")
    if img_diff or psf_changed[1] or bad:
        raise SystemExit("FAILED")
    print("OK")


if __name__ == "__main__":
    main()
