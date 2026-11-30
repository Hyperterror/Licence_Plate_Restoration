"""Disk-kernel check on the captured ccpd_blur plates.

Motion-only blind restoration damages the captured plates (real-blur table).
Is their blur closer to defocus?  Each plate is restored with a disc PSF of
radius R in {1, 1.5, 2, 3, 4} (``psf_builder.make_defocus_psf``) by Wiener,
CLS and RL over the benchmark grids; (R, parameter) is chosen per method on
the captured *tuning* plates (max mean character accuracy) and reported on the
captured test plates against the unrestored plate.

Records: ``real_disk/disk_results.csv`` (cached per task).

    python -m experiments.run_disk_check --out experiments/results/ocr/benchmark_v2 --workers 4
    python -m experiments.run_disk_check --out experiments/results/ocr/benchmark_v2 --analyze
"""

from __future__ import annotations

import argparse
import csv
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.bootstrap import bootstrap_ci, paired_bootstrap_ci
from experiments.real_plates import real_images, real_manifest
from experiments.run_ocr_benchmark import _ocr_fields, _restore, grid_values
from experiments.splits import load_splits
from license_plate_restoration.psf_builder import make_defocus_psf
from license_plate_restoration.scoring import normalize_text

ROOT = Path(__file__).resolve().parents[1]
RADII = (1.0, 1.5, 2.0, 3.0, 4.0)
METHODS = ("wiener", "cls", "rl")
COLUMNS = ["task_id", "plate_id", "split", "radius", "method", "param_value", "char_acc",
           "exact", "line_conf", "outcome_line", "error"]
SOURCE = "ccpd_blur_real"

_IMAGES = None


def _init() -> None:
    global _IMAGES
    _IMAGES = real_images()


def task_id(plate_id: str, radius: float, method: str, value: float) -> str:
    return f"{plate_id}|{radius:g}|{method}|{float(value):.6g}"


def process(job: dict) -> list[dict]:
    image = _IMAGES[int(job["plate_id"].rsplit("_", 1)[1])]
    truth = normalize_text(job["true_text"])
    out = []
    for radius, method, value, tid in job["tasks"]:
        rec = {"task_id": tid, "plate_id": job["plate_id"], "split": job["split"],
               "radius": radius, "method": method, "param_value": value}
        try:
            restored = _restore(method, image, make_defocus_psf(radius), float(value))
            o = _ocr_fields(restored, SOURCE, 1, truth)
            rec.update(char_acc=o["char_acc"], exact=o["exact"], line_conf=o["line_conf"],
                       outcome_line=o["outcome_line"])
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {exc}"
        out.append(rec)
    return out


def analyze(out: Path) -> pd.DataFrame:
    d = pd.read_csv(out / "real_disk" / "disk_results.csv", keep_default_na=False)
    d = d[d.error == ""].copy()
    d["char_acc"] = pd.to_numeric(d.char_acc)
    real = pd.read_csv(out / "results_real.csv", keep_default_na=False, low_memory=False)
    deg = real[real.method == "degraded"].drop_duplicates("plate_id").set_index("plate_id")
    deg_acc = pd.to_numeric(deg.char_acc)
    tune, test = d[d.split == "tune"], d[d.split == "test"]
    rows = []
    for method in METHODS:
        t = tune[tune.method == method].groupby(["radius", "param_value"]).char_acc.mean()
        (radius, value), tune_acc = t.idxmax(), float(t.max())
        x = test[(test.method == method) & (test.radius == radius)
                 & np.isclose(pd.to_numeric(test.param_value), value, rtol=1e-9, atol=0)]
        acc = x.set_index("plate_id").char_acc
        m, lo, hi = bootstrap_ci(acc)
        dm, dlo, dhi, n = paired_bootstrap_ci(acc, deg_acc.reindex(acc.index))
        rows.append({"method": method, "radius": radius, "param": value,
                     "tune_plates": tune.plate_id.nunique(), "tune_acc": tune_acc,
                     "test_plates": n, "acc": m, "lo": lo, "hi": hi,
                     "unrestored": float(deg_acc.reindex(acc.index).mean()),
                     "vs_unrestored": dm, "vs_lo": dlo, "vs_hi": dhi,
                     "silent": float((x.outcome_line == "silent").mean())})
    table = pd.DataFrame(rows)
    table.to_csv(out / "real_disk" / "disk_check.csv", index=False)
    # accuracy per radius at each method's best parameter for that radius (tuning)
    per_r = (tune.groupby(["method", "radius", "param_value"]).char_acc.mean()
             .groupby(level=[0, 1]).max().unstack(0))
    per_r.to_csv(out / "real_disk" / "disk_tune_by_radius.csv")
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--analyze", action="store_true")
    args = parser.parse_args()
    out = args.out if args.out.is_absolute() else ROOT / args.out
    if args.analyze:
        print(analyze(out).to_string(float_format=lambda v: f"{v:.3f}"))
        return
    (out / "real_disk").mkdir(parents=True, exist_ok=True)
    path = out / "real_disk" / "disk_results.csv"
    done = set(pd.read_csv(path, usecols=["task_id", "error"], keep_default_na=False)
               .query("error == ''").task_id) if path.exists() else set()
    jobs = []
    for r in real_manifest(load_splits()).to_dict("records"):
        tasks = [(rad, m, v, tid) for rad in RADII for m in METHODS
                 for v in grid_values(m, {"blur_length": -1})
                 if (tid := task_id(r["plate_id"], rad, m, v)) not in done]
        if tasks:
            jobs.append({**r, "tasks": tasks})
    print(f"{len(jobs)} plates, {sum(len(j['tasks']) for j in jobs)} records", flush=True)
    start = time.perf_counter()
    new_file = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        with Pool(args.workers, initializer=_init) as pool:
            for i, recs in enumerate(pool.imap_unordered(process, jobs)):
                writer.writerows(recs)
                fh.flush()
                print(f"  {i + 1}/{len(jobs)} plates, {time.perf_counter() - start:.0f} s",
                      flush=True)


if __name__ == "__main__":
    main()
