"""Step 6 gate: can the fixed OCR read *clean* plates?

Restoration methods are scored by OCR, so the instrument has to be good on
clean plates first, or every downstream number measures Tesseract rather than
deblurring.  Gate: >= 95 % character accuracy on clean synthetic plates; clean
CCPD base is reported alongside.

Protocol
--------
* Preprocessing (crop inset, upscale height, border, contrast stretch,
  grey vs binary, morphology, psm) is chosen **per source** on the
  **tuning** plates (``experiments/splits.py``) by coordinate descent from
  :data:`ocr.DEFAULT_CONFIG`: vary one setting at a time over its grid,
  keep the best, two passes.  Objective: mean character accuracy over
  factor 1 and factor 2 (the clean plate block-averaged by 2, as the
  degraded grid is), so one frozen setting serves both resolutions; ties
  broken by exact-match rate.
* The chosen settings are then run once on the **test** plates.

Scoring: synthetic, the whole normalised read vs ``AA00AA0000``; CCPD, the
last 6 alphanumerics of the read vs the 6-character truth, with the fixed
format rule O->0 / I->1 at positions 2-6 (agreed; the selection uses it, and
the score without it is recorded alongside; reads shorter than 6 are counted).  Character accuracy is
``max(0, 1 - Levenshtein / len(truth))``; aligned pairs are saved.

Usage::

    python -m experiments.run_ocr_gate [--workers 20]

Writes ``experiments/results/ocr/gate_*.csv`` and ``ocr_config.json``.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.splits import load_splits
from license_plate_restoration.degradation import downsample
from license_plate_restoration.ocr import DEFAULT_CONFIG, OCRConfig, read_line
from license_plate_restoration.scoring import align, levenshtein, normalize_text, scored_prediction

ROOT = Path(__file__).resolve().parents[1]
PLATES = ROOT / "license_plate_restoration" / "data" / "plates.npz"
OUT = ROOT / "experiments" / "results" / "ocr"
FACTORS = (1, 2)

GRID = {
    "inset": [0, 2, 4, 6],
    "target_height": [None, 32, 48, 64, 80, 100],
    "border": [0, 5, 10, 20],
    "stretch": [False, True],
    "binary": ["grey", "binary", "binary+open", "binary+close"],
    "psm": [7, 13],
}

_PLATES = None


def _with(config: OCRConfig, axis: str, value) -> OCRConfig:
    if axis == "binary":
        return replace(config, binarize=value != "grey",
                       morphology=value.split("+")[1] if "+" in value else None)
    return replace(config, **{axis: value})


def _label(config: OCRConfig) -> str:
    d = asdict(config)
    return ",".join(f"{k}={v}" for k, v in d.items())


def _init() -> None:
    global _PLATES
    _PLATES = dict(np.load(PLATES))


def _image(plate_id: str) -> np.ndarray:
    source, idx = plate_id.rsplit("_", 1)
    array = {"synthetic": "synthetic_imgs", "ccpd_base": "base_imgs",
             "ccpd_blur": "blur_imgs"}[source]
    return _PLATES[array][int(idx)]


def _read(task: tuple) -> dict:
    plate_id, source, truth, factor, config = task
    img = _image(plate_id)
    if factor > 1:
        img = downsample(img, factor)
    res = read_line(img, source, factor, config)
    pred = scored_prediction(res.text, source)                 # with the CCPD format rule
    pred_norule = scored_prediction(res.text, source, format_rule=False)
    ali = align(truth, pred)
    return {"plate_id": plate_id, "source": source, "factor": factor, "truth": truth,
            "raw_text": res.raw_text, "pred": pred, "pred_full_len": len(res.text),
            "edit_distance": ali.distance,
            "char_acc": max(0.0, 1.0 - ali.distance / len(truth)),
            "exact": pred == truth, "confidence": res.confidence,
            "pred_norule": pred_norule,
            "char_acc_norule": max(0.0, 1.0 - levenshtein(truth, pred_norule) / len(truth)),
            "exact_norule": pred_norule == truth,
            "word_confidence": res.word_confidence,
            "pairs": json.dumps(ali.pairs)}


def evaluate(pool: Pool, plates: pd.DataFrame, config: OCRConfig) -> pd.DataFrame:
    tasks = [(r.plate_id, r.source, r.truth, f, config)
             for r in plates.itertuples() for f in FACTORS]
    return pd.DataFrame(pool.map(_read, tasks, chunksize=4))


def _objective(items: pd.DataFrame) -> tuple[float, float]:
    by_f = items.groupby("factor")
    return float(by_f.char_acc.mean().mean()), float(by_f.exact.mean().mean())


def sweep(pool: Pool, plates: pd.DataFrame, source: str) -> tuple[OCRConfig, pd.DataFrame]:
    cache: dict[OCRConfig, pd.DataFrame] = {}
    log = []

    def score(cfg: OCRConfig, step: str) -> tuple[float, float]:
        if cfg not in cache:
            cache[cfg] = evaluate(pool, plates, cfg)
            items = cache[cfg]
            row = {"source": source, "step": step, "config": _label(cfg)}
            for f in FACTORS:
                d = items[items.factor == f]
                row[f"char_acc_x{f}"] = d.char_acc.mean()
                row[f"exact_x{f}"] = d.exact.mean()
            row["objective"] = _objective(items)[0]
            log.append(row)
        return _objective(cache[cfg])

    best = DEFAULT_CONFIG
    best_score = score(best, "default")
    for sweep_pass in (1, 2):
        for axis, values in GRID.items():
            for value in values:
                cand = _with(best, axis, value)
                s = score(cand, f"pass{sweep_pass}:{axis}={value}")
                if s > best_score:
                    best, best_score = cand, s
        print(f"  {source} after pass {sweep_pass}: objective {best_score[0]:.4f} "
              f"exact {best_score[1]:.4f}  {_label(best)}", flush=True)
    return best, pd.DataFrame(log)


def _summ(items: pd.DataFrame) -> pd.DataFrame:
    return items.groupby(["source", "factor"]).agg(
        plates=("plate_id", "nunique"), char_acc=("char_acc", "mean"),
        exact=("exact", "mean"), char_acc_norule=("char_acc_norule", "mean"),
        exact_norule=("exact_norule", "mean"), median_conf=("confidence", "median"),
        median_word_conf=("word_confidence", "median"),
        short_reads=("pred_full_len", lambda s: int((s < 6).sum())))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=20)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    archive = np.load(PLATES)
    truth = {**{f"synthetic_{i:04d}": normalize_text(t)
                for i, t in enumerate(archive["synthetic_text"])},
             **{f"ccpd_base_{i:04d}": normalize_text(t)
                for i, t in enumerate(archive["base_text"])}}
    plates = load_splits()
    plates = plates[plates.source.isin(["synthetic", "ccpd_base"])].copy()
    plates["truth"] = plates.plate_id.map(truth)

    chosen, logs, test_items = {}, [], []
    start = time.perf_counter()
    with Pool(args.workers, initializer=_init) as pool:
        for source in ("synthetic", "ccpd_base"):
            tune = plates[(plates.source == source) & (plates.split == "tune")]
            print(f"sweeping {source} on {len(tune)} tuning plates", flush=True)
            cfg, log = sweep(pool, tune, source)
            chosen[source] = cfg
            logs.append(log)
            test = plates[(plates.source == source) & (plates.split == "test")]
            items = evaluate(pool, test, cfg).assign(variant="selected")
            test_items.append(items)
            if source == "synthetic":           # the agreed with / without crop check
                test_items.append(evaluate(pool, test, replace(cfg, crop=False))
                                  .assign(variant="selected, no crop"))
                # and on all 600 clean synthetic plates, for reference
                tune_items = evaluate(pool, tune, cfg).assign(variant="selected (tune)")
                test_items.append(tune_items)
    print(f"done in {time.perf_counter() - start:.0f} s")

    sweep_log = pd.concat(logs, ignore_index=True)
    sweep_log.to_csv(OUT / "gate_sweep.csv", index=False)
    items = pd.concat(test_items, ignore_index=True)
    items.to_csv(OUT / "gate_items.csv", index=False)
    summary = items.groupby("variant", sort=False).apply(_summ, include_groups=False)
    summary.to_csv(OUT / "gate_summary.csv")
    (OUT / "ocr_config.json").write_text(json.dumps(
        {s: asdict(c) for s, c in chosen.items()}, indent=2))

    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 120)
    print(sweep_log[["source", "step", "char_acc_x1", "char_acc_x2", "exact_x1",
                     "exact_x2", "objective"]].round(4).to_string())
    print("\nchosen:", json.dumps({s: asdict(c) for s, c in chosen.items()}, indent=1))
    print(f"\n== TEST split (tune rows marked) ==\n{summary.round(4)}")


if __name__ == "__main__":
    main()
