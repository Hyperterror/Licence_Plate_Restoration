"""Phase 5: choose the OCR confidence measure (pre-registered in report_ujwal.md).

Reads every degraded-grid image **as degraded (no restoration)** with the
frozen OCR (``ocr.config_for(source)``), computes the three pre-registered
candidates per read,

* (a) ``char_min``  -- min character confidence over the scored characters,
* (b) ``word_min``  -- min Tesseract word confidence,
* (c) ``combined``  -- (a), set to 0 if (b) == 0 or scored length != expected,

and picks the one with the lowest pooled ECE (10 bins, event = exact match)
on the **tuning** plates.  All three are then reported on the **test**
plates (ECE pooled and per source x factor, reliability data, outcome counts
at tau in {50, 70, 85}).  Nothing else is tried.

The per-read file doubles as the "degraded, no restoration" arm of Phase 6.

Usage::

    python -m experiments.run_confidence_selection [--workers 20] [--limit N]
"""

from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.splits import load_splits
from license_plate_restoration.ocr import config_for, read_line
from license_plate_restoration.scoring import (
    CONFIDENCE_CANDIDATES,
    OUTCOMES,
    TAUS,
    align,
    classify_outcome,
    confidence_candidates,
    expected_calibration_error,
    expected_length,
    normalize_text,
    scored_prediction,
)

ROOT = Path(__file__).resolve().parents[1]
DEGRADED = ROOT / "license_plate_restoration" / "data" / "degraded"
OUT = ROOT / "experiments" / "results" / "ocr"

_ARCHIVE = None


def _init() -> None:
    global _ARCHIVE
    _ARCHIVE = np.load(DEGRADED / "degraded.npz")


def _read(row: dict) -> dict:
    source, factor = row["source"], int(row["downsample_factor"])
    start = time.perf_counter()
    res = read_line(_ARCHIVE[f"{row['key']}_img"], source, factor, config_for(source))
    runtime = (time.perf_counter() - start) * 1000.0
    truth = normalize_text(row["true_text"])
    pred = scored_prediction(res.text, source)
    ali = align(truth, pred)
    cands = confidence_candidates(res.confidence, res.word_confidence, len(pred),
                                  expected_length(source))
    return {"key": row["key"], "raw_text": res.raw_text, "pred": pred,
            "truth": truth, "edit_distance": ali.distance,
            "char_acc": max(0.0, 1.0 - ali.distance / len(truth)),
            "exact": pred == truth, **cands, "pairs": json.dumps(ali.pairs),
            "runtime_ms": runtime}


def _calibration_rows(d: pd.DataFrame, labels: dict) -> list[dict]:
    rows = []
    for cand in CONFIDENCE_CANDIDATES:
        cal = expected_calibration_error(d[cand].to_numpy(), d["exact"].to_numpy())
        rows.append({**labels, "candidate": cand, "n": len(d), "ece": cal.ece,
                     "exact_rate": d["exact"].mean(), "mean_conf": d[cand].mean() / 100.0})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--limit", type=int, default=None, help="first N plates only")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    log = pd.read_csv(DEGRADED / "degraded.csv").merge(load_splits(), on="plate_id")
    if args.limit:
        keep = log["plate_id"].drop_duplicates().iloc[:args.limit]
        log = log[log["plate_id"].isin(keep)]

    start = time.perf_counter()
    with Pool(args.workers, initializer=_init) as pool:
        reads = pool.map(_read, log.to_dict("records"), chunksize=8)
    res = log.merge(pd.DataFrame(reads), on="key")
    print(f"read {len(res)} degraded images in {time.perf_counter() - start:.0f} s")
    res.to_csv(OUT / "degraded_reads.csv", index=False)

    # ---- ECE: pooled per split, and per split x source x factor ------------ #
    rows = []
    for split, d in res.groupby("split"):
        rows += _calibration_rows(d, {"split": split, "source": "all", "factor": "all"})
        for (source, factor), g in d.groupby(["source", "downsample_factor"]):
            rows += _calibration_rows(g, {"split": split, "source": source, "factor": factor})
    ece = pd.DataFrame(rows)
    ece.to_csv(OUT / "confidence_selection.csv", index=False)

    tune_pooled = ece[(ece.split == "tune") & (ece.source == "all")].set_index("candidate")
    # Lowest pooled tuning ECE; exact ties go to the earlier candidate (a, b, c).
    order = list(CONFIDENCE_CANDIDATES)
    winner = min(order, key=lambda c: (tune_pooled.loc[c, "ece"], order.index(c)))

    # ---- reliability data and outcome counts ------------------------------- #
    rel, outc = [], []
    for split, d in res.groupby("split"):
        for cand in CONFIDENCE_CANDIDATES:
            cal = expected_calibration_error(d[cand].to_numpy(), d["exact"].to_numpy())
            for b in range(len(cal.count)):
                rel.append({"split": split, "candidate": cand, "bin_lo": cal.bin_edges[b],
                            "bin_hi": cal.bin_edges[b + 1], "count": int(cal.count[b]),
                            "mean_conf": cal.mean_confidence[b], "accuracy": cal.accuracy[b]})
            for (source, factor), g in d.groupby(["source", "downsample_factor"]):
                for tau in TAUS:
                    out = [classify_outcome(t, p, c, tau)
                           for t, p, c in zip(g.truth, g.pred, g[cand])]
                    outc.append({"split": split, "candidate": cand, "source": source,
                                 "factor": factor, "tau": tau, "n": len(g),
                                 **{o: out.count(o) for o in OUTCOMES}})
    pd.DataFrame(rel).to_csv(OUT / "reliability.csv", index=False)
    outcomes = pd.DataFrame(outc)
    outcomes.to_csv(OUT / "confidence_outcomes.csv", index=False)
    (OUT / "confidence_choice.json").write_text(json.dumps(
        {"selected": winner, "criterion": "lowest pooled ECE on tuning reads",
         "tune_pooled_ece": tune_pooled["ece"].to_dict()}, indent=2))

    pd.set_option("display.width", 220)
    pd.set_option("display.float_format", lambda v: f"{v:.4f}")
    print("\n== pooled ECE ==")
    print(ece[ece.source == "all"].pivot_table(index="candidate", columns="split",
                                               values="ece"))
    print(f"\nSELECTED on tune: {winner}")
    print("\n== per source x factor ECE ==")
    print(ece[ece.source != "all"].pivot_table(index=["source", "factor"],
                                               columns=["split", "candidate"], values="ece"))
    print("\n== exact-match rate (no restoration) ==")
    print(res.groupby(["split", "source", "downsample_factor"]).exact.mean().unstack(0))
    print("\n== TEST outcomes, all candidates, tau = 70 ==")
    t = outcomes[(outcomes.split == "test") & (outcomes.tau == 70.0)]
    print(t.groupby("candidate")[["n", *OUTCOMES]].sum())


if __name__ == "__main__":
    main()
