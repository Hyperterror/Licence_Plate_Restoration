"""E5 at fixed regularisation: Wiener with K in {1e-4, 1e-3, 1e-2, 1e-1}.

The main E5 curves (``run_wrong_kernel``) use each cell's selected parameter,
and the true-kernel and estimated-kernel arms mostly select the same one, so
they cannot show the regularisation / robustness trade-off.  Here every
x1 pure-motion test image is restored with Wiener at four fixed K values,
under the same kernel perturbations (half-length +-1/2/3/5, angle
+-2/5/10/15 deg), so accuracy at the correct kernel and the loss under kernel
error can be read off per K.

Records go to ``e5/e5_fixed_k_results.csv`` (own cache; records already in
``e5/e5_results.csv`` with the same task id are reused, not rerun).

    python -m experiments.run_e5_fixed_k --out experiments/results/ocr/benchmark_v2 --workers 4
    python -m experiments.run_e5_fixed_k --out experiments/results/ocr/benchmark_v2 --analyze
"""

from __future__ import annotations

import argparse
import csv
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.bootstrap import bootstrap_ci
from experiments.run_wrong_kernel import (
    BANDS,
    COLUMNS,
    DEGRADED,
    _init,
    perturbations,
    process_row,
    task_id,
)
from experiments.splits import load_splits

ROOT = Path(__file__).resolve().parents[1]
FIXED_K = (1e-4, 1e-3, 1e-2, 1e-1)


def _done(paths) -> pd.DataFrame:
    frames = [pd.read_csv(p, keep_default_na=False, low_memory=False) for p in paths if p.exists()]
    if not frames:
        return pd.DataFrame(columns=COLUMNS)
    d = pd.concat(frames, ignore_index=True)
    return d[d.error == ""].drop_duplicates("task_id")


def build_jobs(done_ids: set[str]) -> list[dict]:
    log = pd.read_csv(DEGRADED / "degraded.csv").merge(load_splits(), on="plate_id")
    log["source"] = log.plate_id.str.rsplit("_", n=1).str[0]
    log = log[(log.downsample_factor == 1) & (log.split == "test")
              & log.source.isin(["synthetic", "ccpd_base"])
              & (log.blur_length > 0) & (log.defocus_radius == 0)].copy()
    log["band"] = pd.cut(log.blur_length.astype(int), BANDS[0], labels=BANDS[1]).astype(str)
    jobs = []
    for r in log.to_dict("records"):
        tasks = [("wiener", k, kind, delta, tid)
                 for k in FIXED_K for kind, delta in perturbations(int(r["blur_length"]))
                 if (tid := task_id(r["key"], "wiener", kind, delta, k)) not in done_ids]
        if tasks:
            jobs.append({**r, "tasks": tasks})
    return jobs


def analyze(out: Path) -> pd.DataFrame:
    e5 = out / "e5"
    d = _done([e5 / "e5_fixed_k_results.csv", e5 / "e5_results.csv"])
    d = d[(d.method == "wiener")]
    d["param_value"] = pd.to_numeric(d.param_value)
    d["char_acc"] = pd.to_numeric(d.char_acc)
    d["delta"] = pd.to_numeric(d.delta)
    d = d[np.isin(d.param_value.round(12), np.round(FIXED_K, 12))]
    rows = []
    for (source, k), dk in d.groupby(["source", "param_value"]):
        base = dk[dk.kind == "none"].set_index("key").char_acc
        m, lo, hi = bootstrap_ci(dk[dk.kind == "none"].groupby("plate_id").char_acc.mean())
        rows.append({"source": source, "K": k, "kind": "none", "delta": 0.0, "acc": m,
                     "lo": lo, "hi": hi, "change": 0.0, "change_lo": 0.0, "change_hi": 0.0,
                     "images": len(base)})
        for (kind, delta), x in dk[dk.kind != "none"].groupby(["kind", "delta"]):
            ref = base.reindex(x.key).to_numpy()
            ok = np.isfinite(ref)
            acc = x[ok].groupby("plate_id").char_acc.mean()
            diff = pd.Series(x.char_acc.to_numpy()[ok] - ref[ok],
                             index=x.plate_id.to_numpy()[ok]).groupby(level=0).mean()
            am, alo, ahi = bootstrap_ci(acc)
            dm, dlo, dhi = bootstrap_ci(diff)
            rows.append({"source": source, "K": k, "kind": kind, "delta": float(delta),
                         "acc": am, "lo": alo, "hi": ahi, "change": dm, "change_lo": dlo,
                         "change_hi": dhi, "images": int(ok.sum())})
    curves = pd.DataFrame(rows)
    curves.to_csv(e5 / "e5_fixed_k_curves.csv", index=False)

    def at(c, kind, a):
        x = c[(c.kind == kind) & (c.delta.abs() == a)]
        return float(x.change.mean()) if len(x) else np.nan
    summary = pd.DataFrame([{"source": s, "K": k,
                             "acc_true_kernel": float(c[c.kind == "none"].acc.iloc[0]),
                             "change_length_1": at(c, "length", 1),
                             "change_length_2": at(c, "length", 2),
                             "change_length_5": at(c, "length", 5),
                             "change_angle_5": at(c, "angle", 5),
                             "change_angle_15": at(c, "angle", 15)}
                            for (s, k), c in curves.groupby(["source", "K"])])
    summary.to_csv(e5 / "e5_fixed_k_tradeoff.csv", index=False)
    return summary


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
    path = out / "e5" / "e5_fixed_k_results.csv"
    done = set(_done([path, out / "e5" / "e5_results.csv"]).task_id)
    jobs = build_jobs(done)
    print(f"{len(jobs)} images, {sum(len(j['tasks']) for j in jobs)} records to run", flush=True)
    start = time.perf_counter()
    new_file = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        with Pool(args.workers, initializer=_init) as pool:
            for i, recs in enumerate(pool.imap_unordered(process_row, jobs)):
                writer.writerows(recs)
                fh.flush()
                if (i + 1) % 25 == 0 or i + 1 == len(jobs):
                    print(f"  {i + 1}/{len(jobs)} images, {time.perf_counter() - start:.0f} s",
                          flush=True)


if __name__ == "__main__":
    main()
