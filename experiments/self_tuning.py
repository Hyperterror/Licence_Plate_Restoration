"""E12: self-tuning without a clean reference (selection over cached records).

Rule, per image and method (and per kernel arm: true kernel / estimated kernel):
among the parameter values that were already run, keep the one whose OCR read
has the highest confidence (c) = ``combined`` (``line_conf``).  Ties --
frequent, because (c) is effectively binary (0 or >= 80) -- are broken by the
higher ``word_min`` (Tesseract's word-level confidence for the line), then by
the *lower* regularisation (smaller eps / K / lambda; *more* RL iterations).
No clean image and no ground truth is used, so the rule is deployable as is.

Compared on the test plates against:

* accuracy-best: the per-cell value tuned on clean references (main analysis);
* PSNR-best: the per-cell value maximising PSNR on the tuning plates;
* unrestored;
* a per-plate oracle: the best character accuracy among the values run for
  that image -- an upper bound no selection rule can beat.

Reported: character accuracy with plate-bootstrap CIs, the silent-failure rate
(does maximising confidence pick confident wrong reads?), and how often the
self-tuned value equals the accuracy-best one.  The Wiener BSNR-derived
"deployable" K is excluded from the candidates, as in the main selection.

The captured ccpd_blur plates (estimated kernel only) get the same rule,
compared with unrestored and the ccpd_base-transfer / in-domain choices.

Also writes the runtime table (``e12_runtime.csv``): restoration and OCR time
per image from the cached ``restore_ms`` / ``ocr_ms`` (blind PSF estimation was
not timed; timings were taken with the benchmark's parallel workers).

    python -m experiments.self_tuning --out experiments/results/ocr/benchmark_v2
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.bootstrap import bootstrap_ci, paired_bootstrap_ci

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("inverse", "wiener", "cls", "rl")
KEYS = ["key", "method", "psf_mode"]


# --------------------------------------------------------------------------- #
# the selection rule (tested)
# --------------------------------------------------------------------------- #
def regularisation(method, value):
    """Regularisation strength, larger = more regularised.  RL is regularised
    by stopping early, so fewer iterations = more regularised."""
    v = np.asarray(value, dtype=float)
    m = np.asarray(method, dtype=object)
    return np.where(m == "rl", -v, v)


def pick_by_confidence(records: pd.DataFrame, by=KEYS) -> pd.DataFrame:
    """One row per ``by`` group: max ``line_conf``, then max ``word_min``, then
    min regularisation.  Missing confidences count as -inf (never preferred)."""
    d = records.copy()
    d["_c"] = pd.to_numeric(d.line_conf, errors="coerce").fillna(-np.inf)
    d["_w"] = pd.to_numeric(d.word_min, errors="coerce").fillna(-np.inf)
    d["_r"] = regularisation(d.method, pd.to_numeric(d.param_value, errors="coerce"))
    d = d.sort_values([*by, "_c", "_w", "_r"], ascending=[True] * len(by) + [False, False, True],
                      kind="mergesort")
    return d.drop_duplicates(list(by), keep="first").drop(columns=["_c", "_w", "_r"])


def per_plate_oracle(records: pd.DataFrame, by=KEYS) -> pd.DataFrame:
    """Best character accuracy among the values run, per ``by`` group."""
    return records.groupby(list(by), as_index=False).char_acc.max()


# --------------------------------------------------------------------------- #
# synthetic / ccpd_base grid
# --------------------------------------------------------------------------- #
def candidates(res: pd.DataFrame) -> pd.DataFrame:
    # ccpd_blur grid rows have no clean reference for their real blur (review
    # I-9); the main analysis reports synthetic and ccpd_base only
    return res[res.source.isin(["synthetic", "ccpd_base"])
               & res.method.isin(METHODS) & res.psf_mode.isin(["oracle", "blind"])
               & ~((res.method == "wiener") & res.is_deployable.astype(str).eq("True"))]


def _plate_mean(d: pd.DataFrame, col: str) -> pd.Series:
    return d.groupby("plate_id")[col].mean()


def grid_report(res: pd.DataFrame, chosen: pd.DataFrame) -> pd.DataFrame:
    cand = candidates(res[res.split == "test"])
    self_ = pick_by_confidence(cand)
    orc = per_plate_oracle(cand).rename(columns={"char_acc": "oracle_acc"})
    acc = chosen[(chosen.selection == "acc_best") & (chosen.split == "test")]
    psnr = chosen[(chosen.selection == "psnr_best") & (chosen.split == "test")]
    deg = res[(res.method == "degraded") & (res.split == "test")].drop_duplicates("key")
    m = self_.merge(acc[KEYS + ["param_value", "char_acc", "outcome_line"]].drop_duplicates(KEYS)
                    .rename(columns={"param_value": "acc_param", "char_acc": "acc_acc",
                                     "outcome_line": "acc_outcome"}), on=KEYS, how="left")
    m = m.merge(psnr[KEYS + ["char_acc", "outcome_line"]].drop_duplicates(KEYS)
                .rename(columns={"char_acc": "psnr_acc", "outcome_line": "psnr_outcome"}),
                on=KEYS, how="left")
    m = m.merge(orc, on=KEYS, how="left")
    m = m.merge(deg[["key", "char_acc", "outcome_line"]].rename(
        columns={"char_acc": "unres_acc", "outcome_line": "unres_outcome"}), on="key", how="left")
    rows = []
    for (source, factor, mode, method), d0 in m.groupby(
            ["source", "downsample_factor", "psf_mode", "method"]):
        for group in ("all", *sorted(d0.group.unique())):
            d = d0 if group == "all" else d0[d0.group == group]
            d = d.dropna(subset=["acc_acc", "unres_acc"])
            if d.empty:
                continue
            row = {"source": source, "downsample_factor": factor, "psf_mode": mode,
                   "method": method, "group": group, "plates": d.plate_id.nunique(),
                   "images": len(d)}
            for name, col in (("self", "char_acc"), ("acc_best", "acc_acc"),
                              ("psnr_best", "psnr_acc"), ("unrestored", "unres_acc"),
                              ("per_plate_oracle", "oracle_acc")):
                mu, lo, hi = bootstrap_ci(_plate_mean(d, col))
                row.update({name: mu, f"{name}_lo": lo, f"{name}_hi": hi})
            for name, col in (("self_minus_acc_best", "acc_acc"),
                              ("self_minus_unrestored", "unres_acc")):
                diff = paired_bootstrap_ci(_plate_mean(d, "char_acc"), _plate_mean(d, col))
                row.update({name: diff[0], f"{name}_lo": diff[1], f"{name}_hi": diff[2]})
            for name, col in (("self", "outcome_line"), ("acc_best", "acc_outcome"),
                              ("psnr_best", "psnr_outcome"), ("unrestored", "unres_outcome")):
                row[f"silent_{name}"] = float((d[col] == "silent").mean())
            sil = paired_bootstrap_ci(
                d.assign(s=d.outcome_line == "silent").groupby("plate_id").s.mean(),
                d.assign(s=d.acc_outcome == "silent").groupby("plate_id").s.mean())
            row.update({"silent_self_minus_acc_best": sil[0], "silent_diff_lo": sil[1],
                        "silent_diff_hi": sil[2],
                        "agrees_with_acc_best": float(np.isclose(
                            d.param_value.astype(float), d.acc_param.astype(float),
                            rtol=1e-9, atol=0).mean())})
            rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# captured plates
# --------------------------------------------------------------------------- #
def real_report(real: pd.DataFrame, choices: pd.DataFrame) -> pd.DataFrame:
    cand = real[real.method.isin(METHODS)]
    self_ = pick_by_confidence(cand, by=["key", "method"])
    orc = per_plate_oracle(cand, by=["key", "method"]).rename(columns={"char_acc": "oracle_acc"})
    deg = real[real.method == "degraded"].drop_duplicates("key").set_index("key")
    choice = choices.set_index("method")
    rows = []
    n_all = real.plate_id.nunique()
    n_test = real[real.split == "test"].plate_id.nunique()
    for subset, keep in ((f"all {n_all}", lambda d: d),
                         (f"test {n_test}", lambda d: d[d.split == "test"])):
        for method in METHODS:
            s = keep(self_[self_.method == method]).set_index("key")
            if s.empty:
                continue
            un = deg.loc[s.index]
            o = orc[orc.method == method].set_index("key").loc[s.index]
            plates = s.plate_id.to_numpy()
            acc = pd.Series(s.char_acc.to_numpy(float), index=plates)
            unres = pd.Series(un.char_acc.to_numpy(float), index=plates)
            row = {"subset": subset, "method": method, "plates": len(s)}
            row.update(dict(zip(("self", "self_lo", "self_hi"), bootstrap_ci(acc))))
            row["unrestored"] = float(unres.mean())
            row["per_plate_oracle"] = float(o.oracle_acc.mean())
            d = paired_bootstrap_ci(acc, unres)
            row.update({"self_minus_unrestored": d[0], "smu_lo": d[1], "smu_hi": d[2]})
            for name, col in (("transfer", "transfer_acc_best"), ("indomain", "indomain_acc_best")):
                v = float(choice.loc[method, col])
                x = keep(real[(real.method == method)
                              & np.isclose(real.param_value, v, rtol=1e-9, atol=0)]).set_index("key")
                x = x.loc[s.index]
                row[name] = float(x.char_acc.mean())
                row[f"agrees_with_{name}"] = float(np.isclose(
                    s.param_value.astype(float), v, rtol=1e-9, atol=0).mean())
            row["silent_self"] = float((s.outcome_line == "silent").mean())
            row["silent_unrestored"] = float((un.outcome_line == "silent").mean())
            rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# runtime
# --------------------------------------------------------------------------- #
def runtime_table(res: pd.DataFrame, chosen: pd.DataFrame) -> pd.DataFrame:
    """ms per image on CPU at each method's accuracy-best (estimated-kernel)
    parameter, plus across every value run; and OCR time."""
    rows = []
    acc = chosen[(chosen.selection == "acc_best") & (chosen.psf_mode == "blind")]
    allrec = res[res.method.isin([*METHODS, "unsharp"])]
    for (factor, method), d in allrec.groupby(["downsample_factor", "method"]):
        r = pd.to_numeric(d.restore_ms, errors="coerce").dropna()
        o = pd.to_numeric(d.ocr_ms, errors="coerce").dropna()
        a = acc[(acc.downsample_factor == factor) & (acc.method == method)]
        ra = pd.to_numeric(a.restore_ms, errors="coerce").dropna()
        rows.append({"downsample_factor": factor, "method": method,
                     "restore_ms_median_selected": float(ra.median()) if len(ra) else np.nan,
                     "restore_ms_p90_selected": float(ra.quantile(0.9)) if len(ra) else np.nan,
                     "restore_ms_median_all_values": float(r.median()),
                     "ocr_ms_median": float(o.median()), "records": len(r)})
    rl = allrec[allrec.method == "rl"]
    for (factor, k), d in rl.groupby(["downsample_factor", "param_value"]):
        rows.append({"downsample_factor": factor, "method": f"rl k={int(k)}",
                     "restore_ms_median_all_values":
                         float(pd.to_numeric(d.restore_ms, errors="coerce").median()),
                     "records": len(d)})
    return pd.DataFrame(rows)


def main() -> None:
    from experiments.analyze_ocr_benchmark import (
        apply_selection,
        load,
        load_real,
        real_blur_tables,
        select_parameters,
    )
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--factors", type=int, nargs="+", default=None)
    parser.add_argument("--analysis-dir", default="analysis")
    args = parser.parse_args()
    out = args.out if args.out.is_absolute() else ROOT / args.out
    adir = out / args.analysis_dir
    adir.mkdir(parents=True, exist_ok=True)

    res, _clean, _errors = load(out)
    if args.factors is not None:
        res = res[res.downsample_factor.isin(args.factors)].copy()
    res["word_min"] = pd.to_numeric(res.word_min, errors="coerce")
    chosen = apply_selection(res, select_parameters(res))
    report = grid_report(res, chosen)
    report.to_csv(adir / "e12_self_tuning.csv", index=False)
    runtime_table(res, chosen).to_csv(adir / "e12_runtime.csv", index=False)
    real = load_real(out)
    if real is not None:
        real["word_min"] = pd.to_numeric(real.word_min, errors="coerce")
        choices, _ = real_blur_tables(real, res)
        real_report(real, choices).to_csv(adir / "e12_self_tuning_real.csv", index=False)
    cols = ["source", "downsample_factor", "psf_mode", "method", "self", "acc_best",
            "psnr_best", "unrestored", "per_plate_oracle", "silent_self", "silent_acc_best",
            "agrees_with_acc_best"]
    print(report[report.group == "all"][cols].to_string(float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
