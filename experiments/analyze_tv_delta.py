"""Smoothing control for the captured-plate TV result: TV with a 1 x 1 delta kernel.

TV with a delta kernel is pure TV denoising (no deblurring).  If the disc-kernel
TV gain on the captured plates (Item 1, +8.5 pts) is deblurring, disc-TV must
beat delta-TV; if it does not, the gain is smoothing.

Reads (never writes) the frozen ``results_real.csv`` (unrestored plates), the
Item 1 captured TV records (``tv/results_tv_real.csv``), the delta records
(``tv/results_tv_real_delta.csv``) and the Item 3 border records (CLS with the
border kernel, a delta on 299 of 300 plates).  Writes
``tv/analysis/captured_tv_delta.csv`` and ``captured_tv_delta_by_param.csv``.

Selection is as in Item 1: the parameter (and, for the disc, the radius) with
the best mean accuracy on the captured tuning plates; numbers are on the 210
captured test plates; CIs are 95% bootstrap over plates, paired for
differences.

    python -m experiments.analyze_tv_delta --out experiments/results/ocr/benchmark_v2
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import analyze_ocr_benchmark as A
from experiments.analyze_tv import _numeric
from experiments.bootstrap import bootstrap_ci, paired_bootstrap_ci
from license_plate_restoration.tv_deconv import decode_tv

ROOT = Path(__file__).resolve().parents[1]
BORDER_CLS_PARAM = 0.3          # Item 3 in-domain choice for CLS with the border kernel


def _load(path: Path) -> pd.DataFrame:
    d = _numeric(pd.read_csv(path, keep_default_na=False, low_memory=False))
    return d[d.error.astype(str) == ""]


def _per(x: pd.DataFrame, col: str = "char_acc") -> pd.Series:
    if col == "silent":
        return x.assign(s=x.outcome_line == "silent").groupby("plate_id").s.mean()
    return x.groupby("plate_id")[col].mean()


def _pick(tune: pd.DataFrame) -> tuple[str, float, float]:
    t = tune.groupby(["psf_mode", "param_value"]).char_acc.mean()
    (mode, code) = t.idxmax()
    return mode, float(code), float(t.max())


def analyse(out: Path) -> dict[str, pd.DataFrame]:
    tv = _load(out / "tv" / "results_tv_real.csv")
    delta = _load(out / "tv" / "results_tv_real_delta.csv")
    border = _load(out / "border" / "results_border_real.csv")
    real = A.load_real(out)
    deg = real[real.method == "degraded"].drop_duplicates("plate_id").set_index("plate_id")
    deg_acc = deg.char_acc.astype(float)
    deg_sil = (deg.outcome_line == "silent").astype(float)

    disk = tv[tv.psf_mode.str.startswith("disk")]
    arms: dict[str, tuple[pd.DataFrame, str, float]] = {}
    mode, code, tacc = _pick(disk[disk.split == "tune"])
    lam, k = decode_tv(code)
    arms["disc-TV"] = (disk[(disk.split == "test") & (disk.psf_mode == mode)
                            & np.isclose(disk.param_value, code)],
                       f"R={mode[4:]}, lambda={lam:g}, k={k}", tacc)
    _, dcode, dtacc = _pick(delta[delta.split == "tune"])
    lam, k = decode_tv(dcode)
    arms["delta-TV"] = (delta[(delta.split == "test") & np.isclose(delta.param_value, dcode)],
                        f"lambda={lam:g}, k={k}", dtacc)
    # optimistic bound for the control: the delta parameter that is best on the TEST plates
    dt = delta[delta.split == "test"].groupby("param_value").char_acc.mean()
    lam, k = decode_tv(float(dt.idxmax()))
    arms["delta-TV, best on test (optimistic)"] = (
        delta[(delta.split == "test") & np.isclose(delta.param_value, dt.idxmax())],
        f"lambda={lam:g}, k={k}", np.nan)
    bc = border[(border.method == "cls") & (border.split == "test")
                & np.isclose(border.param_value, BORDER_CLS_PARAM)]
    arms["delta-CLS (Item 3)"] = (bc, f"lambda={BORDER_CLS_PARAM:g}, border kernel", np.nan)

    disc_acc = _per(arms["disc-TV"][0])
    dtv_acc = _per(arms["delta-TV"][0])
    rows = []
    for name, (x, choice, tune_acc) in arms.items():
        acc, sil = _per(x), _per(x, "silent")
        m, lo, hi = bootstrap_ci(acc)
        dm, dlo, dhi, n = paired_bootstrap_ci(acc, deg_acc)
        sm, slo, shi, _ = paired_bootstrap_ci(sil, deg_sil)
        r = {"arm": name, "choice": choice, "plates": n, "tune_acc": tune_acc,
             "acc": m, "lo": lo, "hi": hi, "unrestored": deg_acc.reindex(acc.index).mean(),
             "vs_unrestored": dm, "vs_lo": dlo, "vs_hi": dhi,
             "silent": sil.mean(), "silent_change": sm, "silent_lo": slo, "silent_hi": shi}
        if name != "disc-TV":
            q = paired_bootstrap_ci(disc_acc, acc)
            r.update(disc_tv_minus_this=q[0], disc_minus_lo=q[1], disc_minus_hi=q[2])
        if name == "delta-CLS (Item 3)":
            q = paired_bootstrap_ci(dtv_acc, acc)
            r.update(delta_tv_minus_this=q[0], delta_tv_minus_lo=q[1], delta_tv_minus_hi=q[2])
            r["non_delta_kernels"] = int((x.drop_duplicates("plate_id").psf_version
                                          != "border_none").sum())
        rows.append(r)
    by_param = (delta.groupby(["split", "param_value"]).char_acc.mean().unstack(0)
                .reset_index())
    by_param[["lambda", "iterations"]] = [decode_tv(c) for c in by_param.param_value]
    return {"captured_tv_delta": pd.DataFrame(rows),
            "captured_tv_delta_by_param": by_param}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out if args.out.is_absolute() else ROOT / args.out
    tables = analyse(out)
    dest = out / "tv" / "analysis"
    for name, t in tables.items():
        t.to_csv(dest / f"{name}.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(tables["captured_tv_delta"].round(4).to_string(index=False))
    print(tables["captured_tv_delta_by_param"].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
