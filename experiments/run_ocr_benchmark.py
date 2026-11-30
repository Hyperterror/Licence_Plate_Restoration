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

Checkpointing is per **record** (key x PSF mode x method x parameter): a
restart computes only the records missing from ``results.csv``.  Restored
images are not cached (8400 rows x ~60 restorations would be ~60 GB); a crash
loses only the rows in flight.

Final rerun (Phase 6 v2, after review H1):

* ``--x2-kernel``: the oracle kernel of factor-2 rows.  ``stored`` reads
  ``<key>_psf`` (correct once the H1 fix is in ``degradation.effective_psf``
  and ``degraded.npz`` is regenerated -- the run refuses to start otherwise);
  ``centred`` computes the same kernel in ``experiments/kernels.py`` (pilot).
  Every record carries ``psf_version``.
* ``--seed-from OLD_RESULTS``: copies every still-valid record of an earlier
  run into the new ``results.csv`` (everything except the factor-2 oracle
  records, whose kernel changed), so only new work is computed.
* extended grids: eps / K / lambda add 0.3 and 1.0; RL adds k = 300 and 500
  on long smears (half-length >= 6, i.e. smear >= 13 px) and on the captured
  plates (smear unknown).
* unsharp masking (``sharpening.unsharp_mask``, the "effort level 1"
  baseline): PSF-free, so ``psf_mode = "none"``, alpha in {0.5, 1, 2, 3} x
  sigma in {1, 2, 3}; ``param_value = 10 * sigma + alpha``.
* ``--factors`` / ``--only-methods`` restrict a run to part of the task set
  (e.g. the x1 unsharp records while PR #2 is pending); the rest stays
  "missing" and is computed by a later full run.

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

from experiments.kernels import check_stored_matches, oracle_psf
from experiments.run_stage8_benchmark import ORACLE_SEARCH_GRIDS, get_deployable_param
from experiments.splits import load_splits
from experiments.stage8_utils import compute_interior_psnr, compute_interior_ssim
from license_plate_restoration.degradation import downsample
from experiments.real_plates import real_images, real_manifest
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
from license_plate_restoration.sharpening import (
    UNSHARP_ALPHAS,
    UNSHARP_SIGMAS,
    decode_unsharp,
    encode_unsharp,
    unsharp_mask,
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
# v2 extension (the v1 optima sat on the upper grid edge, grid_edges.csv)
EXTENSION = {"inverse": [0.3, 1.0], "wiener": [0.3, 1.0], "cls": [0.3, 1.0], "rl": [300, 500]}
LONG_SMEAR_MIN_HALF_LENGTH = 6          # RL k = 300 / 500 only from smear >= 13 px
UNSHARP_CODES = [encode_unsharp(a, s) for s in UNSHARP_SIGMAS for a in UNSHARP_ALPHAS]


def grid_values(method: str, row: dict, extended: bool = True) -> list[float]:
    """Swept values for one row (without the deployable Wiener K)."""
    values = list(GRIDS[method][1])
    if extended:
        ext = EXTENSION[method]
        if method == "rl":
            length = int(row["blur_length"])
            long_smear = length < 0 or length >= LONG_SMEAR_MIN_HALF_LENGTH  # <0: real plate
            ext = ext if long_smear else []
        values += ext
    return [float(v) for v in values]


def task_id(mode: str, method: str, value: float) -> str:
    return f"{mode}|{method}|{float(value):.6g}"

COLUMNS = [
    "key", "plate_id", "source", "split", "blur_length", "angle", "defocus_radius",
    "bsnr_db", "downsample_factor", "psf_mode", "method", "param_name", "param_value",
    "is_deployable", "psnr", "ssim", "true_text", "pred_line", "line_conf", "char_min",
    "word_min", "cer_line", "char_acc", "exact", "outcome_line", "pairs",
    "pred_char", "mean_char_conf", "cer_char",
    "est_half_length", "est_angle", "est_confidence", "restore_ms", "ocr_ms",
    "runtime_ms", "error", "psf_version",
]

_ARCHIVE = None
_CLEAN = None


def _init() -> None:
    global _ARCHIVE, _CLEAN
    _ARCHIVE = np.load(DEGRADED / "degraded.npz")
    plates = np.load(PLATES)
    _CLEAN = {"synthetic": plates["synthetic_imgs"], "ccpd_base": plates["base_imgs"],
              "ccpd_blur": plates["blur_imgs"], "ccpd_blur_real": real_images()}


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
    """Records for one degraded image.  ``row["_todo"]`` (a set of task ids, see
    :func:`task_id`; ``"none|degraded|nan"`` for the unrestored record) limits
    the work to missing records; absent = everything."""
    todo = row.get("_todo")
    x2_kernel = row.get("_x2_kernel", "stored")
    key, source, factor = row["key"], row["source"], int(row["downsample_factor"])
    idx = int(row["plate_id"].rsplit("_", 1)[1])
    real = source == "ccpd_blur_real"
    image = _CLEAN["ccpd_blur_real"][idx] if real else _ARCHIVE[f"{key}_img"]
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

    records = []
    if todo is None or task_id("none", "degraded", np.nan) in todo:
        degraded = {**base, "psf_mode": "none", "method": "degraded", "param_name": "",
                    "param_value": np.nan, "is_deployable": False, "psf_version": "",
                    **metrics(image)}
        if real:                 # no degraded_reads.csv entry for the captured plates
            degraded.update(_ocr_fields(image, source, factor, truth))
        records.append(degraded)

    # real plates: no BSNR, so no Stage 8 deployable setting
    deploy = {} if real else deployable_params(float(row["bsnr_db"]))
    modes = {"blind": est.psf} if source.startswith("ccpd_blur") else {
        "oracle": oracle_psf(row, _ARCHIVE, x2_kernel), "blind": est.psf}
    versions = {"blind": "estimated",
                "oracle": "stored" if factor == 1 else f"x2_{x2_kernel}"}
    for mode, psf in modes.items():
        for method, (pname, _grid) in GRIDS.items():
            values = grid_values(method, row)
            if method == "wiener" and not real:
                values.append(wiener_k_from_bsnr(float(row["bsnr_db"])))
            for i, value in enumerate(values):
                if todo is not None and task_id(mode, method, value) not in todo:
                    continue
                rec = {**base, "psf_mode": mode, "method": method, "param_name": pname,
                       "param_value": float(value), "psf_version": versions[mode],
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

    # effort level 1: unsharp masking, no PSF
    for code in UNSHARP_CODES:
        if todo is not None and task_id("none", "unsharp", code) not in todo:
            continue
        rec = {**base, "psf_mode": "none", "method": "unsharp",
               "param_name": "10*sigma+alpha", "param_value": float(code),
               "is_deployable": False, "psf_version": ""}
        try:
            alpha, sigma = decode_unsharp(code)
            start = time.perf_counter()
            restored = unsharp_mask(image, alpha, sigma)
            rec["restore_ms"] = (time.perf_counter() - start) * 1000.0
            rec.update(metrics(restored))
            rec.update(_ocr_fields(restored, source, factor, truth))
            rec["runtime_ms"] = rec["restore_ms"]
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {exc}"
        records.append(rec)
    return records


def expected_tasks(row: dict) -> set[str]:
    """Every task id a complete v2 record set for this row contains."""
    real = row["source"] == "ccpd_blur_real"
    tasks = {task_id("none", "degraded", np.nan)}
    modes = ("blind",) if row["source"].startswith("ccpd_blur") else ("oracle", "blind")
    for mode in modes:
        for method in GRIDS:
            values = grid_values(method, row)
            if method == "wiener" and not real:
                values.append(wiener_k_from_bsnr(float(row["bsnr_db"])))
            tasks |= {task_id(mode, method, v) for v in values}
    tasks |= {task_id("none", "unsharp", c) for c in UNSHARP_CODES}
    return tasks


def done_tasks(results: Path) -> dict[str, set[str]]:
    """Task ids already in ``results`` (error-free records only), per key."""
    if not results.exists():
        return {}
    d = pd.read_csv(results, usecols=["key", "psf_mode", "method", "param_value", "error"],
                    keep_default_na=False, low_memory=False)
    d = d[d.error.astype(str) == ""]
    ids = [task_id(m, me, float(v) if v != "" else np.nan)
           for m, me, v in zip(d.psf_mode, d.method, d.param_value)]
    out: dict[str, set[str]] = {}
    for k, t in zip(d.key, ids):
        out.setdefault(k, set()).add(t)
    return out


def seed_results(old: Path, new: Path, keys: set[str]) -> int:
    """Copy the still-valid records of an earlier run into ``new``.

    Dropped: factor-2 oracle records (their kernel changes with H1) and
    records with an error.  Kept records get ``psf_version`` filled in."""
    d = pd.read_csv(old, keep_default_na=False, low_memory=False, dtype=str)
    d = d[d.key.isin(keys) & (d.error == "")]
    stale = (d.downsample_factor.astype(float) == 2) & (d.psf_mode == "oracle")
    d = d[~stale].copy()
    d["psf_version"] = np.where(d.psf_mode == "blind", "estimated",
                                np.where(d.psf_mode == "oracle", "stored", ""))
    d = d.reindex(columns=COLUMNS, fill_value="")
    d.to_csv(new, index=False)
    return len(d)


def real_blur_rows(splits: pd.DataFrame) -> pd.DataFrame:
    """The captured ccpd_blur plates as benchmark rows (factor 1, no BSNR): the
    50 in ``plates.npz``, or the extended set of ``experiments.real_plates``."""
    m = real_manifest(splits)
    return pd.DataFrame({"key": m.plate_id + "_real", "plate_id": m.plate_id,
                         "source": "ccpd_blur_real", "blur_length": -1, "angle": np.nan,
                         "defocus_radius": -1, "bsnr_db": np.nan, "downsample_factor": 1,
                         "true_text": m.true_text, "split": m.split})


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
    parser.add_argument("--x2-kernel", choices=("stored", "centred"), default="stored",
                        help="oracle kernel at factor 2 (see module docstring)")
    parser.add_argument("--seed-from", type=Path, default=None,
                        help="earlier results CSV whose valid records are reused")
    parser.add_argument("--plates", type=Path, default=None,
                        help="CSV with a plate_id column: run only these plates")
    parser.add_argument("--estimate-only", action="store_true",
                        help="print the work to do (records per method) and exit")
    parser.add_argument("--factors", type=int, nargs="+", default=None,
                        help="only rows with these downsample factors")
    parser.add_argument("--only-methods", nargs="+", default=None,
                        help="only tasks of these methods (e.g. unsharp)")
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
    if args.plates is not None:
        log = log[log.plate_id.isin(set(pd.read_csv(args.plates).plate_id))]
    if args.factors is not None:
        log = log[log.downsample_factor.isin(args.factors)]

    if (args.x2_kernel == "stored" and not args.real_blur
            and (log.downsample_factor == 2).any()):
        grid = pd.read_csv(DEGRADED / "degraded.csv")
        worst = check_stored_matches(grid, np.load(DEGRADED / "degraded.npz"))
        if worst > 1e-6:
            raise SystemExit("stored x2 kernels are not the H1-fixed ones "
                             f"(max diff {worst:.3g}); apply the fix and regenerate "
                             "degraded.npz, or pass --x2-kernel centred")

    results = out / ("results_real.csv" if args.real_blur else "results.csv")
    if args.seed_from is not None and not results.exists():
        n = seed_results(args.seed_from, results, set(log.key))
        print(f"seeded {n} reusable records from {args.seed_from}", flush=True)
    done = done_tasks(results)
    rows = []
    for row in log.to_dict("records"):
        missing = expected_tasks(row) - done.get(row["key"], set())
        if args.only_methods is not None:
            missing = {t for t in missing if t.split("|")[1] in args.only_methods}
        if missing:
            rows.append({**row, "_todo": missing, "_x2_kernel": args.x2_kernel})
    n_tasks = sum(len(r["_todo"]) for r in rows)
    print(f"{log.plate_id.nunique()} plates, {len(log)} rows; "
          f"{sum(len(v) for v in done.values())} records done, {n_tasks} to run "
          f"in {len(rows)} rows", flush=True)
    if args.estimate_only:
        by = pd.Series([t.split("|")[1] + ("" if t.split("|")[1] != "rl"
                                           else "_k" + t.split("|")[2])
                        for r in rows for t in r["_todo"]]).value_counts()
        by.rename("records").to_csv(out / "work_estimate.csv")
        print(by.to_string())
        return

    start = time.perf_counter()
    todo = rows
    new_file = not results.exists()
    with open(results, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        with Pool(args.workers, initializer=_init) as pool:
            for i, recs in enumerate(pool.imap_unordered(process_row, todo)):
                writer.writerows(recs)
                fh.flush()
                if (i + 1) % 50 == 0 or i + 1 == len(todo):
                    el = time.perf_counter() - start
                    print(f"  {i + 1}/{len(todo)} rows, {el:.0f} s "
                          f"({el / (i + 1):.2f} s/row wall)", flush=True)
    wall = time.perf_counter() - start
    info = "run_info_real.json" if args.real_blur else "run_info.json"
    if not todo:  # a no-op invocation must not overwrite the record of the last real run
        print("done: nothing to run (run info left unchanged)")
        return
    (out / info).write_text(json.dumps(
        {"rows_run": len(todo), "records_run": n_tasks, "wall_s": wall,
         "workers": args.workers, "x2_kernel": args.x2_kernel,
         "seed_from": str(args.seed_from) if args.seed_from else None}, indent=2))
    print(f"done: {len(todo)} rows in {wall:.0f} s")


if __name__ == "__main__":
    main()
