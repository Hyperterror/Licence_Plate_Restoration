"""Item 1: TV-regularised deconvolution (``tv_deconv``) as a new benchmark method.

The frozen Phase 6 records (``results.csv``, ``results_real.csv``) are not
touched.  TV records go to their own files under ``<out>/tv/`` with the same
columns, so the Phase 6 analysis code can read them next to the frozen ones:

* ``tv/results_tv.csv`` -- the degraded grid (every row of ``degraded.csv``):
  ``oracle`` (true kernel, same kernel as Phase 6) and ``blind`` (the same
  cepstrum estimate) arms; ccpd_blur grid rows have ``blind`` only.
* ``tv/results_tv_real.csv`` -- the 300 captured ccpd_blur plates as they
  are: the blind motion estimate (``psf_mode = "blind"``) and a disc kernel of
  radius R in {1, 1.5, 2, 3, 4} (``psf_mode = "disk<R>"``, as in
  ``run_disk_check``).
* ``tv/results_tv_real_delta.csv`` (``--real-blur --delta-control``) -- the
  same 300 captured plates with a 1 x 1 delta kernel (``psf_mode = "delta"``):
  pure TV denoising with no deblurring, the smoothing control for the
  disc-kernel result.

Parameters: lambda in ``TV_LAMBDAS`` x iterations in ``TV_ITERATIONS``;
``param_value = encode_tv(lambda, iterations)`` = iterations * 100 + index of
lambda.  One ADMM run of max(iterations) per (image, kernel, lambda) gives
all iteration counts (the k-iteration result is a checkpoint of the longer
run); ``restore_ms`` is the wall time to that checkpoint.

Checkpointing is per record as in ``run_ocr_benchmark``.

    python -m experiments.run_tv_benchmark --out experiments/results/ocr/benchmark_v2 --pilot 50
    python -m experiments.run_tv_benchmark --out experiments/results/ocr/benchmark_v2
    python -m experiments.run_tv_benchmark --out experiments/results/ocr/benchmark_v2 --real-blur
    python -m experiments.run_tv_benchmark --out experiments/results/ocr/benchmark_v2 --real-blur --delta-control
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

from experiments import run_ocr_benchmark as B
from experiments.kernels import oracle_psf
from experiments.splits import load_splits
from experiments.stage8_utils import compute_interior_psnr, compute_interior_ssim
from license_plate_restoration.degradation import downsample
from license_plate_restoration.psf_builder import make_defocus_psf
from license_plate_restoration.psf_estimation import estimate_motion_psf
from license_plate_restoration.scoring import normalize_text
from license_plate_restoration.tv_deconv import (
    TV_ITERATIONS,
    TV_LAMBDAS,
    encode_tv,
    tv_deconvolve,
)

ROOT = Path(__file__).resolve().parents[1]
DISK_RADII = (1.0, 1.5, 2.0, 3.0, 4.0)
PARAM_NAME = "100*iterations+lambda_index"


def tv_codes() -> list[float]:
    return [encode_tv(lam, k) for lam in TV_LAMBDAS for k in TV_ITERATIONS]


def modes_for(row: dict) -> list[str]:
    if row.get("_modes"):
        return str(row["_modes"]).split("|")
    if row["source"] == "ccpd_blur_real":
        return ["blind", *[f"disk{r:g}" for r in DISK_RADII]]
    if row["source"] == "ccpd_blur":
        return ["blind"]
    return ["oracle", "blind"]


def expected_tasks(row: dict) -> set[str]:
    return {B.task_id(m, "tv", c) for m in modes_for(row) for c in tv_codes()}


def process_row(row: dict) -> list[dict]:
    todo = row.get("_todo")
    key, source, factor = row["key"], row["source"], int(row["downsample_factor"])
    idx = int(row["plate_id"].rsplit("_", 1)[1])
    real = source == "ccpd_blur_real"
    image = B._CLEAN["ccpd_blur_real"][idx] if real else B._ARCHIVE[f"{key}_img"]
    truth = normalize_text(row["true_text"])
    reference = None
    if source not in ("ccpd_blur", "ccpd_blur_real"):
        reference = B._CLEAN[source][idx]
        if factor > 1:
            reference = downsample(reference, factor)
    margin = 12 if factor == 1 else 6
    est = estimate_motion_psf(image)
    base = {c: row.get(c) for c in ("key", "plate_id", "source", "split", "blur_length",
                                    "angle", "defocus_radius", "bsnr_db",
                                    "downsample_factor")}
    base.update(true_text=truth, est_half_length=est.half_length, est_angle=est.angle,
                est_confidence=est.confidence)
    records = []
    for mode in modes_for(row):
        if mode == "oracle":
            psf, version = oracle_psf(row, B._ARCHIVE, "stored"), (
                "stored" if factor == 1 else "x2_stored")
        elif mode == "blind":
            psf, version = est.psf, "estimated"
        elif mode == "delta":
            psf, version = np.ones((1, 1)), "delta"
        else:
            psf, version = make_defocus_psf(float(mode[4:])), "disk"
        for lam in TV_LAMBDAS:
            codes = {k: encode_tv(lam, k) for k in TV_ITERATIONS}
            want = [k for k, c in codes.items()
                    if todo is None or B.task_id(mode, "tv", c) in todo]
            if not want:
                continue
            try:
                res = tv_deconvolve(image, psf, lam, max(want), checkpoints=want)
                failure = None
            except Exception as exc:          # recorded, never silently dropped
                res, failure = None, f"{type(exc).__name__}: {exc}"
            for k in want:
                rec = {**base, "psf_mode": mode, "method": "tv", "param_name": PARAM_NAME,
                       "param_value": codes[k], "is_deployable": False,
                       "psf_version": version}
                if failure:
                    rec["error"] = failure
                    records.append(rec)
                    continue
                try:
                    img = res.snapshots[k]
                    rec["restore_ms"] = res.snapshot_ms[k]
                    rec["runtime_ms"] = rec["restore_ms"]
                    if reference is not None:
                        rec["psnr"] = compute_interior_psnr(img, reference, margin)
                        rec["ssim"] = compute_interior_ssim(img, reference, margin)
                    rec.update(B._ocr_fields(img, source, factor, truth))
                except Exception as exc:
                    rec["error"] = f"{type(exc).__name__}: {exc}"
                records.append(rec)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pilot", type=int, default=None)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--real-blur", action="store_true")
    parser.add_argument("--estimate-only", action="store_true")
    parser.add_argument("--delta-control", action="store_true",
                        help="with --real-blur: 1x1 delta kernel only (TV denoising control)")
    args = parser.parse_args()
    out = args.out if args.out.is_absolute() else ROOT / args.out
    tvdir = out / "tv"
    tvdir.mkdir(parents=True, exist_ok=True)

    splits = load_splits()
    if args.real_blur:
        log = B.real_blur_rows(splits)
        results = tvdir / ("results_tv_real_delta.csv" if args.delta_control
                           else "results_tv_real.csv")
        if args.delta_control:
            log = log.assign(_modes="delta")
    else:
        log = pd.read_csv(B.DEGRADED / "degraded.csv").merge(splits, on="plate_id")
        results = tvdir / "results_tv.csv"
    if args.pilot:
        keep = B.pick_pilot(splits, args.pilot) if not args.real_blur else sorted(
            log.plate_id)[:args.pilot]
        log = log[log.plate_id.isin(keep)]
        pd.Series(sorted(set(log.plate_id)), name="plate_id").to_csv(
            tvdir / (("pilot_plates_real_delta.csv" if args.delta_control else
                      "pilot_plates_real.csv") if args.real_blur else "pilot_plates.csv"),
            index=False)

    done = B.done_tasks(results)
    rows = []
    for row in log.to_dict("records"):
        missing = expected_tasks(row) - done.get(row["key"], set())
        if missing:
            rows.append({**row, "_todo": missing})
    n_tasks = sum(len(r["_todo"]) for r in rows)
    print(f"{log.plate_id.nunique()} plates, {len(log)} rows; "
          f"{sum(len(v) for v in done.values())} records done, {n_tasks} to run "
          f"in {len(rows)} rows", flush=True)
    if args.estimate_only or not rows:
        return
    start = time.perf_counter()
    new_file = not results.exists()
    with open(results, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=B.COLUMNS, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        with Pool(args.workers, initializer=B._init) as pool:
            for i, recs in enumerate(pool.imap_unordered(process_row, rows)):
                writer.writerows(recs)
                fh.flush()
                if (i + 1) % 50 == 0 or i + 1 == len(rows):
                    el = time.perf_counter() - start
                    print(f"  {i + 1}/{len(rows)} rows, {el:.0f} s", flush=True)
    wall = time.perf_counter() - start
    info = tvdir / (("run_info_tv_real_delta.json" if args.delta_control else
                     "run_info_tv_real.json") if args.real_blur else "run_info_tv.json")
    runs = json.loads(info.read_text()) if info.exists() else []
    runs.append({"rows_run": len(rows), "records_run": n_tasks, "wall_s": round(wall, 1),
                 "workers": args.workers, "pilot": args.pilot,
                 "finished": time.strftime("%Y-%m-%dT%H:%M:%S")})
    info.write_text(json.dumps(runs, indent=2))
    print(f"done: {len(rows)} rows in {wall:.0f} s")


if __name__ == "__main__":
    main()
