"""Item 3: blur estimation from the plate border as a PSF source.

For each image the border kernel (``border_psf.estimate_border_psf``) is
estimated once, then the image is restored with the frozen Phase 6 non-blind
methods and grids (Wiener, CLS, RL) and read by the frozen OCR.  Records have
the Phase 6 columns with ``psf_mode = "border"`` and go to ``<out>/border/``;
the frozen files are never written.

* ``border/results_border.csv`` / ``border/results_border_real.csv`` -- OCR
  records (grid / the 300 captured plates).
* ``border/kernel_eval.csv`` -- per image: the fitted model (kind, half-length,
  angle, radius, residuals), its similarity to the true kernel (maximum
  normalised cross-correlation over shifts) and the cepstrum estimate's, and
  the run time.  Captured plates have no true kernel (similarities empty).

    python -m experiments.run_border_benchmark --out experiments/results/ocr/benchmark_v2 --pilot 50
    python -m experiments.run_border_benchmark --out experiments/results/ocr/benchmark_v2
    python -m experiments.run_border_benchmark --out experiments/results/ocr/benchmark_v2 --real-blur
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
from license_plate_restoration.border_psf import estimate_border_psf
from license_plate_restoration.psf_estimation import estimate_motion_psf
from license_plate_restoration.scoring import normalize_text

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("wiener", "cls", "rl")
EVAL_COLUMNS = ["key", "plate_id", "source", "split", "blur_length", "angle",
                "defocus_radius", "bsnr_db", "downsample_factor", "kind", "est_half_length",
                "est_angle", "est_radius", "rss_motion", "rss_disk", "rss_none",
                "sim_border", "sim_cepstrum", "border_ms", "error"]


def kernel_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Maximum normalised cross-correlation of two kernels over integer shifts."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    n = max(a.shape[0], b.shape[0]) * 2 + 1, max(a.shape[1], b.shape[1]) * 2 + 1
    corr = np.real(np.fft.ifft2(np.fft.fft2(a, s=n) * np.conj(np.fft.fft2(b, s=n))))
    return float(corr.max() / np.sqrt((a * a).sum() * (b * b).sum()))


def expected_tasks(row: dict) -> set[str]:
    return {B.task_id("border", m, v) for m in METHODS for v in B.grid_values(m, row)}


def process_row(row: dict) -> tuple[list[dict], dict]:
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
    base = {c: row.get(c) for c in ("key", "plate_id", "source", "split", "blur_length",
                                    "angle", "defocus_radius", "bsnr_db",
                                    "downsample_factor")}
    ev = {c: row.get(c) for c in EVAL_COLUMNS if c in row}
    try:
        start = time.perf_counter()
        est = estimate_border_psf(image, factor)
        psf = est.psf
        ev.update(kind=est.kind, est_half_length=est.half_length, est_angle=est.angle,
                  est_radius=est.radius, rss_motion=est.rss_motion, rss_disk=est.rss_disk,
                  rss_none=est.rss_none, border_ms=(time.perf_counter() - start) * 1000.0)
    except Exception as exc:
        ev["error"] = f"{type(exc).__name__}: {exc}"
        return [{**base, "psf_mode": "border", "method": "", "error": ev["error"]}], ev
    if not real:
        true = oracle_psf(row, B._ARCHIVE, "stored")
        ev.update(sim_border=kernel_similarity(psf, true),
                  sim_cepstrum=kernel_similarity(estimate_motion_psf(image).psf, true))
    base.update(true_text=truth, est_half_length=est.half_length, est_angle=est.angle,
                est_confidence=np.nan)
    records = []
    for method in METHODS:
        for value in B.grid_values(method, row):
            if todo is not None and B.task_id("border", method, value) not in todo:
                continue
            rec = {**base, "psf_mode": "border", "method": method,
                   "param_name": B.GRIDS[method][0], "param_value": float(value),
                   "is_deployable": False, "psf_version": f"border_{est.kind}"}
            try:
                start = time.perf_counter()
                restored = B._restore(method, image, psf, float(value))
                rec["restore_ms"] = (time.perf_counter() - start) * 1000.0
                rec["runtime_ms"] = rec["restore_ms"]
                if reference is not None:
                    rec["psnr"] = compute_interior_psnr(restored, reference, margin)
                    rec["ssim"] = compute_interior_ssim(restored, reference, margin)
                rec.update(B._ocr_fields(restored, source, factor, truth))
            except Exception as exc:
                rec["error"] = f"{type(exc).__name__}: {exc}"
            records.append(rec)
    return records, ev


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pilot", type=int, default=None)
    parser.add_argument("--plates", type=Path, default=None,
                        help="CSV with plate_id (and optionally key) columns to run")
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--real-blur", action="store_true")
    parser.add_argument("--estimate-only", action="store_true")
    args = parser.parse_args()
    out = args.out if args.out.is_absolute() else ROOT / args.out
    ldir = out / "border"
    ldir.mkdir(parents=True, exist_ok=True)

    splits = load_splits()
    if args.real_blur:
        log = B.real_blur_rows(splits)
        results = ldir / "results_border_real.csv"
    else:
        log = pd.read_csv(B.DEGRADED / "degraded.csv").merge(splits, on="plate_id")
        results = ldir / "results_border.csv"
    if args.pilot:
        keep = B.pick_pilot(splits, args.pilot) if not args.real_blur else sorted(
            log.plate_id)[:args.pilot]
        log = log[log.plate_id.isin(keep)]
        pd.Series(sorted(set(log.plate_id)), name="plate_id").to_csv(
            ldir / ("pilot_plates_real.csv" if args.real_blur else "pilot_plates.csv"),
            index=False)
    if args.plates is not None:
        sub = pd.read_csv(args.plates)
        log = log[log.key.isin(sub.key)] if "key" in sub else log[
            log.plate_id.isin(sub.plate_id)]

    done = B.done_tasks(results)
    evals = ldir / "kernel_eval.csv"
    have_eval = (set(pd.read_csv(evals, keep_default_na=False).query("error == ''").key)
                 if evals.exists() else set())
    rows = []
    for row in log.to_dict("records"):
        missing = expected_tasks(row) - done.get(row["key"], set())
        if missing or row["key"] not in have_eval:
            rows.append({**row, "_todo": missing})
    n_tasks = sum(len(r["_todo"]) for r in rows)
    print(f"{log.plate_id.nunique()} plates, {len(log)} rows; {n_tasks} records to run "
          f"in {len(rows)} rows", flush=True)
    if args.estimate_only or not rows:
        return
    start = time.perf_counter()
    new_res, new_ev = not results.exists(), not evals.exists()
    with open(results, "a", newline="", encoding="utf-8") as fh, \
            open(evals, "a", newline="", encoding="utf-8") as fe:
        writer = csv.DictWriter(fh, fieldnames=B.COLUMNS, extrasaction="ignore")
        ewriter = csv.DictWriter(fe, fieldnames=EVAL_COLUMNS, extrasaction="ignore")
        if new_res:
            writer.writeheader()
        if new_ev:
            ewriter.writeheader()
        with Pool(args.workers, initializer=B._init) as pool:
            for i, (recs, ev) in enumerate(pool.imap_unordered(process_row, rows)):
                writer.writerows(recs)
                if ev["key"] not in have_eval:
                    ewriter.writerow(ev)
                fh.flush()
                fe.flush()
                if (i + 1) % 25 == 0 or i + 1 == len(rows):
                    el = time.perf_counter() - start
                    print(f"  {i + 1}/{len(rows)} rows, {el:.0f} s", flush=True)
    wall = time.perf_counter() - start
    info = ldir / ("run_info_border_real.json" if args.real_blur else "run_info_border.json")
    runs = json.loads(info.read_text()) if info.exists() else []
    runs.append({"rows_run": len(rows), "records_run": n_tasks, "wall_s": round(wall, 1),
                 "workers": args.workers, "pilot": args.pilot,
                 "plates_file": str(args.plates) if args.plates else None,
                 "finished": time.strftime("%Y-%m-%dT%H:%M:%S")})
    info.write_text(json.dumps(runs, indent=2))
    print(f"done: {len(rows)} rows in {wall:.0f} s")


if __name__ == "__main__":
    main()
