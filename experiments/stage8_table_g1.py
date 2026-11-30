"""Regenerate Table G.1 (character segmentation yield) from the raw Stage 8 records.

Core cells: ``raw/raw_<cell>.json`` (``*_deployable`` restorations, N = 20).
E3: ``aggregated/extensions_results.json`` (N = 10 real CCPD plates).
Values are mean +/- sample std (ddof = 1).

    python -m experiments.stage8_table_g1
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "experiments/results/stage8"
CORE = {"C01": "Clean 7x7", "C02": "30 dB 7x7", "C03": "20 dB 7x7", "C08": "30 dB 51x51"}
METHODS = ("inverse", "wiener", "cls", "richardson_lucy")


def fmt(v) -> str:
    v = np.asarray(v, dtype=float)
    return f"${v.mean():.1f} \\pm {v.std(ddof=1):.1f}$"


def table_rows() -> list[dict]:
    rows = []
    for cell, label in CORE.items():
        trials = json.loads((ROOT / f"raw/raw_{cell}.json").read_text(encoding="utf-8"))
        row = {"cell": f"{cell} ({label})",
               "expected": [t["degraded"]["readability"]["expected_chars"] for t in trials],
               "degraded": [t["degraded"]["readability"]["segmented_crops"] for t in trials]}
        for m in METHODS:
            row[m] = [t["restorations"][f"{m}_deployable"]["readability"]["segmented_crops"]
                      for t in trials]
        rows.append(row)
    ext = json.loads((ROOT / "aggregated/extensions_results.json").read_text(encoding="utf-8"))
    recs = ext["extension_e3_ccpd_blur"]["records"]
    row = {"cell": "E3 (Real CCPD Blur)",
           "expected": [r["degraded_readability"]["expected_chars"] for r in recs],
           "degraded": [r["degraded_readability"]["segmented_crops"] for r in recs],
           "inverse": None}
    for m, key in (("wiener", "wiener"), ("cls", "cls"), ("richardson_lucy", "rl")):
        row[m] = [r[f"{key}_readability"]["segmented_crops"] for r in recs]
    rows.append(row)
    return rows


def markdown(rows: list[dict]) -> str:
    out = ["| Condition / Cell | Expected Crops | Degraded | Inverse | Wiener | CLS | RL | N |",
           "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"]
    for r in rows:
        cells = [fmt(r["expected"]), fmt(r["degraded"])]
        cells.append("*Excluded*" if r["inverse"] is None else fmt(r["inverse"]))
        cells += [fmt(r[m]) for m in METHODS[1:]]
        out.append(f"| **{r['cell']}** | " + " | ".join(cells) + f" | {len(r['degraded'])} |")
    return "\n".join(out)


if __name__ == "__main__":
    print(markdown(table_rows()))
