"""Phase 6: restoration -> OCR -> scoring over the degraded grid.

For every row of ``degraded.csv`` (one degraded image):

* blind PSF estimate (step 3) from the degraded image alone;
* for each PSF mode (``oracle`` = stored PSF, ``blind`` = estimate; only
  ``blind`` for ``ccpd_blur``) and each method x parameter:

  ======== ============ =================================================
  inverse  eps          1e-12 (Stage 8 deployable), 1e-6, 1e-3, 1e-2, 1e-1
  wiener   K            Stage 8 oracle grid 1e-5..1e-1, plus the
                        deployable ``wiener_k_from_bsnr(bsnr)``
  cls      lambda       Stage 8 oracle grid 1e-5..1e-1
  rl       iterations   1, 3, 5, 10, 20, 30, 50, 100, 200 (each run separately)
  ======== ============ =================================================

  restore -> clip to [0, 1] -> interior PSNR / SSIM against the clean
  plate at the same resolution (Ashish's ``compute_interior_psnr/ssim``,
  margin 12 at x1, 6 at x2; skipped for ccpd_blur, which has no clean
  reference) -> frozen OCR (``ocr.config_for``) -> scoring (CCPD last-6 +
  format rule; ``line_conf`` = pre-registered ``combined``).

* the degraded image itself gets PSNR / SSIM only (its OCR is reused from
  ``degraded_reads.csv``).

``--real-blur`` instead runs the **50 captured ccpd_blur plates as they are**
(``plates.npz["blur_imgs"]``, no extra synthetic degradation): blind PSF
only, no PSNR (no clean reference), and the unrestored image is OCR'd too.
Its rows are labelled ``source = "ccpd_blur_real"`` and written to
``results_real.csv``.  The grid's ``ccpd_blur`` rows (real + extra synthetic
blur and noise) remain a secondary stress test.

OCR is the line read only: the frozen OCR is greyscale (binarising lost
accuracy at the gate), so there is no separate binarise step.

Checkpointing: rows are written to ``results.csv`` as soon as they finish; a
restart skips every key already present.  Restored images are not cached
(8400 rows x 48 restorations would be ~50 GB); a crash loses only the rows in
flight.

Usage::

    python -m experiments.run_ocr_benchmark --pilot 50 --out experiments/results/ocr/pilot
    python -m experiments.run_ocr_benchmark --out experiments/results/ocr/benchmark
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.run_stage8_benchmark import ORACLE_SEARCH_GRIDS, get_deployable_param
from experiments.splits import load_splits
from experiments.stage8_utils import compute_interior_psnr, compute_interior_ssim
from license_plate_restoration.degradation import downsample
from license_plate_restoration.ocr import config_for, read_line
from license_plate_restoration.psf_estimation import estimate_motion_psf
from license_plate_restoration.restoration import (
    clip_unit_interval,
    cls_filter,
    inverse_filter,
    richardson_lucy_filter,
    wiener_filter,
    wiener_k_from_bsnr,
)
from license_plate_restoration.scoring import (
    DEFAULT_TAU,
    align,
    classify_outcome,
    confidence_candidates,
    expected_length,
    normalize_text,
    scored_prediction,
)

ROOT = Path(__file__).resolve().parents[1]
DEGRADED = ROOT / "license_plate_restoration" / "data" / "degraded"
PLATES = ROOT / "license_plate_restoration" / "data" / "plates.npz"

INVERSE_EPS = [1e-12, 1e-6, 1e-3, 1e-2, 1e-1]
RL_ITERATIONS = [1, 3, 5, 10, 20, 30, 50, 100, 200]   # 200: does RL just need more?
GRIDS = {
    "inverse": ("eps", INVERSE_EPS),
    "wiener": ("K", list(ORACLE_SEARCH_GRIDS["wiener"])),
    "cls": ("lambda", list(ORACLE_SEARCH_GRIDS["cls"])),
    "rl": ("iterations", RL_ITERATIONS),
}

COLUMNS = [
    "key", "plate_id", "source", "split", "blur_length", "angle", "defocus_radius",
    "bsnr_db", "downsample_factor", "psf_mode", "method", "param_name", "param_value",
    "is_deployable", "psnr", "ssim", "true_text", "pred_line", "line_conf", "char_min",
    "word_min", "cer_line", "char_acc", "exact", "outcome_line", "pairs",
    "pred_char", "mean_char_conf", "cer_char",
    "est_half_length", "est_angle", "est_confidence", "restore_ms", "ocr_ms",
    "runtime_ms", "error",
]

_ARCHIVE = None
_CLEAN = None


def _init() -> None:
    global _ARCHIVE, _CLEAN
    _ARCHIVE = np.load(DEGRADED / "degraded.npz")
    plates = np.load(PLATES)
    _CLEAN = {"synthetic": plates["synthetic_imgs"], "ccpd_base": plates["base_imgs"],
              "ccpd_blur": plates["blur_imgs"]}


def deployable_params(bsnr: float) -> dict[str, float]:
    """Stage 8 deployable settings for Gaussian noise at this BSNR."""
    return {m: float(get_deployable_param("richardson_lucy" if m == "rl" else m,
                                          "gaussian", bsnr)) for m in GRIDS}


def _restore(method: str, image: np.ndarray, psf: np.ndarray, value: float) -> np.ndarray:
    if method == "inverse":
        out = inverse_filter(image, psf, eps=value)
    elif method == "wiener":
        out = wiener_filter(image, psf, K=value)
    elif method == "cls":
        out = cls_filter(image, psf, regularization=value)
    else:
        out = richardson_lucy_filter(image, psf, iterations=int(value))
    return clip_unit_interval(out)


def _ocr_fields(image: np.ndarray, source: str, factor: int, truth: str) -> dict:
    start = time.perf_counter()
    res = read_line(image, source, factor, config_for(source))
    ocr_ms = (time.perf_counter() - start) * 1000.0
    pred = scored_prediction(res.text, source)
    ali = align(truth, pred)
    cands = confidence_candidates(res.confidence, res.word_confidence, len(pred),
                                  expected_length(source))
    return {"pred_line": pred, "line_conf": cands["combined"], "char_min": cands["char_min"],
            "word_min": cands["word_min"], "cer_line": ali.distance / len(truth),
            "char_acc": max(0.0, 1.0 - ali.distance / len(truth)), "exact": pred == truth,
            "outcome_line": classify_outcome(truth, pred, cands["combined"], DEFAULT_TAU),
            "pairs": json.dumps(ali.pairs), "ocr_ms": ocr_ms}


def process_row(row: dict) -> list[dict]:
    key, source, factor = row["key"], row["source"], int(row["downsample_factor"])
    idx = int(row["plate_id"].rsplit("_", 1)[1])
    real = source == "ccpd_blur_real"
    image = _CLEAN["ccpd_blur"][idx] if real else _ARCHIVE[f"{key}_img"]
    truth = normalize_text(row["true_text"])
    reference = None
    if source not in ("ccpd_blur", "ccpd_blur_real"):
        reference = _CLEAN[source][idx]
        if factor > 1:
            reference = downsample(reference, factor)
    margin = 12 if factor == 1 else 6

    est = estimate_motion_psf(image)
    base = {c: row.get(c) for c in ("key", "plate_id", "source", "split", "blur_length",
                                    "angle", "defocus_radius", "bsnr_db",
                                    "downsample_factor")}
    base.update(true_text=truth, est_half_length=est.half_length, est_angle=est.angle,
                est_confidence=est.confidence)

    def metrics(img: np.ndarray) -> dict:
        if reference is None:
            return {"psnr": np.nan, "ssim": np.nan}
        return {"psnr": compute_interior_psnr(img, reference, margin),
                "ssim": compute_interior_ssim(img, reference, margin)}

    degraded = {**base, "psf_mode": "none", "method": "degraded", "param_name": "",
                "param_value": np.nan, "is_deployable": False, **metrics(image)}
    if real:                     # no degraded_reads.csv entry for the captured plates
        degraded.update(_ocr_fields(image, source, factor, truth))
    records = [degraded]

    # real plates: no BSNR, so no Stage 8 deployable setting
    deploy = {} if real else deployable_params(float(row["bsnr_db"]))
    modes = {"blind": est.psf} if source.startswith("ccpd_blur") else {
        "oracle": _ARCHIVE[f"{key}_psf"], "blind": est.psf}
    for mode, psf in modes.items():
        for method, (pname, grid) in GRIDS.items():
            values = list(grid)
            if method == "wiener" and not real:
                values.append(wiener_k_from_bsnr(float(row["bsnr_db"])))
            for i, value in enumerate(values):
                rec = {**base, "psf_mode": mode, "method": method, "param_name": pname,
                       "param_value": float(value),
                       "is_deployable": bool(
                           not real
                           and np.isclose(value, deploy[method], rtol=1e-9, atol=0.0)
                           and (method != "wiener" or i == len(values) - 1))}
                try:
                    start = time.perf_counter()
                    restored = _restore(method, image, psf, float(value))
                    rec["restore_ms"] = (time.perf_counter() - start) * 1000.0
                    rec.update(metrics(restored))
                    rec.update(_ocr_fields(restored, source, factor, truth))
                    rec["runtime_ms"] = rec["restore_ms"]
                except Exception as exc:          # recorded, never silently dropped
                    rec["error"] = f"{type(exc).__name__}: {exc}"
                records.append(rec)
    return records


def real_blur_rows(splits: pd.DataFrame) -> pd.DataFrame:
    """The 50 captured ccpd_blur plates as benchmark rows (factor 1, no BSNR)."""
    plates = np.load(PLATES)
    rows = [{"key": f"ccpd_blur_{i:04d}_real", "plate_id": f"ccpd_blur_{i:04d}",
             "source": "ccpd_blur_real", "blur_length": -1, "angle": np.nan,
             "defocus_radius": -1, "bsnr_db": np.nan, "downsample_factor": 1,
             "true_text": t} for i, t in enumerate(plates["blur_text"])]
    df = pd.DataFrame(rows)
    return df.merge(splits[["plate_id", "split"]], on="plate_id")


def pick_pilot(splits: pd.DataFrame, n_test: int, seed: int = 0) -> list[str]:
    """``n_test`` test plates plus a 30/70-proportional set of tuning plates,
    each stratified by source (selection needs tuning plates)."""
    rng = np.random.default_rng(seed)
    n_tune = int(round(n_test * 30 / 70))
    chosen = []
    for split, n in (("test", n_test), ("tune", n_tune)):
        pool = splits[splits.split == split]
        share = pool.source.value_counts(normalize=True)
        for source, frac in share.items():
            ids = sorted(pool[pool.source == source].plate_id)
            k = max(1, int(round(frac * n)))
            chosen += list(rng.choice(ids, size=min(k, len(ids)), replace=False))
    return sorted(chosen)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pilot", type=int, default=None,
                        help="N test plates (+ proportional tuning plates)")
    parser.add_argument("--limit", type=int, default=None, help="first N plates only")
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--real-blur", action="store_true",
                        help="the 50 captured ccpd_blur plates, unmodified")
    args = parser.parse_args()
    out = args.out if args.out.is_absolute() else ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    splits = load_splits()
    log = pd.read_csv(DEGRADED / "degraded.csv").merge(splits, on="plate_id")
    if args.real_blur:
        log = real_blur_rows(splits)
    elif args.pilot:
        keep = pick_pilot(splits, args.pilot)
        log = log[log.plate_id.isin(keep)]
        pd.Series(keep, name="plate_id").to_csv(out / "pilot_plates.csv", index=False)
    elif args.limit:
        keep = log["plate_id"].drop_duplicates().iloc[:args.limit]
        log = log[log.plate_id.isin(keep)]

    results = out / ("results_real.csv" if args.real_blur else "results.csv")
    done: set[str] = set()
    if results.exists():
        done = set(pd.read_csv(results, usecols=["key"])["key"])
    todo = log[~log.key.isin(done)]
    print(f"{log.plate_id.nunique()} plates, {len(log)} rows; {len(done)} done, "
          f"{len(todo)} to run", flush=True)

    start = time.perf_counter()
    with open(results, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
        if not done:
            writer.writeheader()
        with Pool(args.workers, initializer=_init) as pool:
            for i, recs in enumerate(pool.imap_unordered(process_row,
                                                          todo.to_dict("records"))):
                writer.writerows(recs)
                fh.flush()
                if (i + 1) % 50 == 0 or i + 1 == len(todo):
                    el = time.perf_counter() - start
                    print(f"  {i + 1}/{len(todo)} rows, {el:.0f} s "
                          f"({el / (i + 1):.2f} s/row wall)", flush=True)
    wall = time.perf_counter() - start
    (out / "run_info.json").write_text(json.dumps(
        {"rows_run": len(todo), "wall_s": wall, "workers": args.workers}, indent=2))
    print(f"done: {len(todo)} rows in {wall:.0f} s")


if __name__ == "__main__":
    main()
