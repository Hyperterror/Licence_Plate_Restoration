"""Phase 6, second pass: character-mode OCR on the selected parameters only.

Character mode (binarise -> segment -> one ``--psm 10`` read per glyph) is
~10 Tesseract calls per plate, so it runs only on

* the PSNR-best, accuracy-best and deployable records of every **test** row
  (``analysis/results_selected.csv``; identical (mode, method, parameter)
  triples are read once),
* the unrestored image of every test row,
* the clean plate (test plates, factors 1 and 2) for synthetic / ccpd_base,
* the captured real-blur plates (all 50; selected records + unrestored).

The restoration is recomputed (deterministic: same stored or estimated PSF,
same parameter).  Rows are checkpointed to ``char_results.csv``.

``--x2-kernel`` mirrors the line benchmark (factor-2 oracle kernel: ``stored``
or ``centred``, review H1); ``--seed-from`` reuses an earlier
``char_results.csv`` except its factor-2 oracle reads, whose kernel changed.

Usage::

    python -m experiments.run_char_mode --out experiments/results/ocr/benchmark
"""

from __future__ import annotations

import argparse
import csv
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.kernels import oracle_psf
from experiments.real_plates import real_images
from experiments.run_ocr_benchmark import _restore
from license_plate_restoration.degradation import downsample
from license_plate_restoration.ocr import read_by_characters
from license_plate_restoration.psf_estimation import estimate_motion_psf
from license_plate_restoration.scoring import (
    CCPD_SCORED_CHARS,
    align,
    normalize_text,
    scored_prediction,
)

ROOT = Path(__file__).resolve().parents[1]
DEGRADED = ROOT / "license_plate_restoration" / "data" / "degraded"
PLATES = ROOT / "license_plate_restoration" / "data" / "plates.npz"
COLUMNS = ["task_id", "key", "plate_id", "source", "split", "downsample_factor", "psf_mode",
           "method", "param_value", "true_text", "pred_char", "mean_char_conf", "cer_char",
           "char_acc_char", "exact_char", "n_segments", "error"]

_ARCHIVE = None
_PLATES = None


def _init() -> None:
    global _ARCHIVE, _PLATES
    _ARCHIVE = np.load(DEGRADED / "degraded.npz")
    _PLATES = dict(np.load(PLATES))
    _PLATES["real_imgs"] = real_images()


def _clean(plate_id: str) -> np.ndarray:
    source, idx = plate_id.rsplit("_", 1)
    name = {"synthetic": "synthetic_imgs", "ccpd_base": "base_imgs",
            "ccpd_blur": "blur_imgs"}[source]
    return _PLATES[name][int(idx)]


def _char_fields(img: np.ndarray, source: str, factor: int, truth: str) -> dict:
    res = read_by_characters(img, factor)
    pred = scored_prediction(res.text, source)
    confs = list(res.char_confidences)
    if source.startswith("ccpd"):
        confs = confs[-CCPD_SCORED_CHARS:]
    ali = align(truth, pred)
    return {"pred_char": pred, "mean_char_conf": float(np.mean(confs)) if confs else 0.0,
            "cer_char": ali.distance / len(truth),
            "char_acc_char": max(0.0, 1.0 - ali.distance / len(truth)),
            "exact_char": pred == truth, "n_segments": len(res.words)}


def process_key(job: dict) -> list[dict]:
    """All character-mode reads for one image key (PSF estimated once)."""
    key, source, factor = job["key"], job["source"], int(job["downsample_factor"])
    truth = normalize_text(job["true_text"])
    if job["kind"] == "clean":
        image = _clean(job["plate_id"])
        image = downsample(image, factor) if factor > 1 else image
    elif source == "ccpd_blur_real":
        image = _PLATES["real_imgs"][int(job["plate_id"].rsplit("_", 1)[1])]
    else:
        image = _ARCHIVE[f"{key}_img"]
    blind = None
    out = []
    for mode, method, value, task_id in job["tasks"]:
        rec = {"task_id": task_id, "key": key, "plate_id": job["plate_id"], "source": source,
               "split": job["split"], "downsample_factor": factor, "psf_mode": mode,
               "method": method, "param_value": value, "true_text": truth}
        try:
            if method in ("clean", "degraded"):
                img = image
            else:
                if mode == "blind":
                    blind = blind if blind is not None else estimate_motion_psf(image).psf
                    psf = blind
                else:
                    psf = oracle_psf(job, _ARCHIVE, job.get("x2_kernel", "stored"))
                img = _restore(method, image, psf, float(value))
            rec.update(_char_fields(img, source, factor, truth))
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {exc}"
        out.append(rec)
    return out


def build_jobs(adir: Path) -> list[dict]:
    sel = pd.read_csv(adir / "results_selected.csv", low_memory=False)
    sel = sel[(sel.split == "test") | (sel.source == "ccpd_blur_real")]
    jobs: dict[str, dict] = {}

    def job_for(r, kind="image"):
        jid = f"{r.key}|{kind}"
        if jid not in jobs:
            jobs[jid] = {"key": r.key, "plate_id": r.plate_id, "source": r.source,
                         "split": r.split, "downsample_factor": int(r.downsample_factor),
                         "blur_length": r.blur_length, "angle": r.angle,
                         "defocus_radius": r.defocus_radius,
                         "true_text": r.true_text, "kind": kind, "tasks": []}
        return jobs[jid]

    seen = set()
    for r in sel.itertuples():
        j = job_for(r)
        for mode, method, value in ((r.psf_mode, r.method, float(r.param_value)),
                                    ("none", "degraded", float("nan"))):
            tid = f"{r.key}|{mode}|{method}|{value:.6g}"
            if tid not in seen:
                seen.add(tid)
                j["tasks"].append((mode, method, value, tid))
    # clean plates (one per test plate and factor), synthetic and ccpd_base
    clean_rows = sel[sel.source.isin(["synthetic", "ccpd_base"])].drop_duplicates(
        ["plate_id", "downsample_factor"])
    for r in clean_rows.itertuples():
        key = f"{r.plate_id}_clean_x{int(r.downsample_factor)}"
        jid = f"{key}|clean"
        jobs[jid] = {"key": key, "plate_id": r.plate_id, "source": r.source,
                     "split": r.split, "downsample_factor": int(r.downsample_factor),
                     "true_text": r.true_text, "kind": "clean",
                     "tasks": [("none", "clean", float("nan"), f"{key}|clean")]}
    return list(jobs.values())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--x2-kernel", choices=("stored", "centred"), default="stored")
    parser.add_argument("--seed-from", type=Path, default=None,
                        help="earlier char_results.csv; all but its x2 oracle reads are reused")
    args = parser.parse_args()
    out = args.out if args.out.is_absolute() else ROOT / args.out
    jobs = build_jobs(out / "analysis")
    for j in jobs:
        j["x2_kernel"] = args.x2_kernel
    path = out / "char_results.csv"
    if args.seed_from is not None and not path.exists():
        old = pd.read_csv(args.seed_from, keep_default_na=False, dtype=str)
        stale = (old.downsample_factor.astype(float) == 2) & (old.psf_mode == "oracle")
        old = old[~stale & (old.error == "")].reindex(columns=COLUMNS, fill_value="")
        old.to_csv(path, index=False)
        print(f"seeded {len(old)} character-mode reads from {args.seed_from}", flush=True)
    done = set(pd.read_csv(path, usecols=["task_id"]).task_id) if path.exists() else set()
    for j in jobs:
        j["tasks"] = [t for t in j["tasks"] if t[3] not in done]
    jobs = [j for j in jobs if j["tasks"]]
    n_tasks = sum(len(j["tasks"]) for j in jobs)
    print(f"{len(jobs)} images, {n_tasks} character-mode reads to run ({len(done)} done)",
          flush=True)
    start = time.perf_counter()
    with open(path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
        if not done:
            writer.writeheader()
        with Pool(args.workers, initializer=_init) as pool:
            for i, recs in enumerate(pool.imap_unordered(process_key, jobs)):
                writer.writerows(recs)
                fh.flush()
                if (i + 1) % 200 == 0 or i + 1 == len(jobs):
                    el = time.perf_counter() - start
                    print(f"  {i + 1}/{len(jobs)} images, {el:.0f} s", flush=True)
    print(f"done in {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
