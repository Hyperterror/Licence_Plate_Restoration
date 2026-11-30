"""Phase 6 Q3 follow-up: what do silent failures look like?

For the accuracy-best records (test split, motion groups) and the unrestored
reads of the same images, report per source x method x PSF mode:

* silent / honest rates and the share of *wrong* reads that are silent,
* the share of silent reads that are pure substitutions (right length,
  no insertions or deletions) and their mean number of substituted glyphs,
* the mean confidence (c) of silent reads.

Usage::

    python -m experiments.silent_anatomy --out experiments/results/ocr/benchmark
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from license_plate_restoration.scoring import align, classify_outcome

ROOT = Path(__file__).resolve().parents[1]
COLS = ["source", "method", "psf_mode", "truth", "pred", "outcome_line", "line_conf"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out if args.out.is_absolute() else ROOT / args.out
    c = pd.read_csv(out / "analysis" / "results_selected.csv", low_memory=False,
                    keep_default_na=False)
    c = c[(c.split == "test") & (c.selection == "acc_best")
          & c.source.isin(["ccpd_base", "synthetic"]) & (c.selset == "motion")]
    c = c.assign(truth=c.true_text, pred=c.pred_line)
    d = pd.read_csv(ROOT / "experiments/results/ocr/degraded_reads.csv", low_memory=False,
                    keep_default_na=False)
    d = d[(d.split == "test") & d.key.isin(set(c.key))]
    d = d.assign(method="unrestored", psf_mode="none", line_conf=d.combined)
    d["outcome_line"] = [classify_outcome(t, p, float(q))
                         for t, p, q in zip(d.truth, d.pred, d.line_conf)]
    rows = []
    for (src, method, mode), g in pd.concat([c[COLS], d[COLS]]).groupby(
            ["source", "method", "psf_mode"]):
        silent = g[g.outcome_line == "silent"]
        honest = (g.outcome_line == "honest").sum()
        al = [align(t, str(p)) for t, p in zip(silent.truth, silent.pred)]
        rows.append({
            "source": src, "method": method, "psf_mode": mode, "reads": len(g),
            "silent_rate": len(silent) / len(g), "honest_rate": honest / len(g),
            "silent_share_of_wrong": len(silent) / max(1, len(silent) + honest),
            "silent_pure_substitution": np.mean([a.deletions == 0 and a.insertions == 0
                                                 for a in al]) if al else np.nan,
            "silent_mean_substitutions": np.mean([a.substitutions for a in al])
            if al else np.nan,
            "silent_mean_conf": silent.line_conf.astype(float).mean()})
    table = pd.DataFrame(rows)
    table.to_csv(out / "analysis" / "silent_anatomy.csv", index=False)
    print(table.to_string(float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
