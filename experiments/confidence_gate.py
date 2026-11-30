"""E11: confidence-gated restoration (selection over cached records only).

Rule, per image::

    if estimator stripe confidence >= t:  restore with the method's
                                          estimated-kernel (blind) parameter
    else:                                 fall back to
                                          A: the unrestored plate, or
                                          B: unsharp masking (effort level 1)

``t`` is chosen **per source x method x variant** on the tuning plates (all
groups, all BSNRs) to maximise mean character accuracy
(:func:`choose_threshold`), then reported on the test plates per group.  The
captured ccpd_blur plates use the ccpd_base thresholds (synthetic -> real
transfer), with each method at its ccpd_base-tuned (transfer) parameter.

Caveats, stated with the results:

* the stripe confidence (``peak_z``) was itself chosen on the same tuning
  split (step 3), so threshold and measure share the tuning data;
* each method's estimated-kernel parameter is selected per group / band /
  BSNR cell like every arm of the benchmark, i.e. with knowledge a deployed
  system would not have; the gate only decides *whether* to restore.

No restoration is recomputed: every value comes from ``results.csv`` /
``results_real.csv`` through the same selection rules as the main analysis.

Usage::

    python -m experiments.confidence_gate --out experiments/results/ocr/benchmark_v2 \\
        --factors 1 --analysis-dir analysis_x1_prerun
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.bootstrap import bootstrap_ci, paired_bootstrap_ci

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("inverse", "wiener", "cls", "rl")
VARIANTS = {"A": "unrestored", "B": "unsharp"}
GROUPS = ("pure_motion", "mixed", "none", "pure_defocus")


# --------------------------------------------------------------------------- #
# the gate itself (tested)
# --------------------------------------------------------------------------- #
def gated(confidence, restored, fallback, t: float) -> np.ndarray:
    """Per-image outcome of the gate: ``restored`` where confidence >= t."""
    c = np.asarray(confidence, dtype=float)
    return np.where(c >= t, np.asarray(restored, dtype=float), np.asarray(fallback, dtype=float))


def choose_threshold(confidence, acc_restored, acc_fallback) -> tuple[float, float]:
    """Threshold maximising mean accuracy of the gated output.

    Candidates are every observed confidence (restore at or above it) plus
    ``+inf`` (never restore); the smallest observed value means "always
    restore".  Ties go to the **larger** threshold: equal accuracy with fewer
    restorations (and so fewer chances of a silent failure).  NaN confidences
    count as "do not restore".  Returns ``(t, mean accuracy at t)``.
    """
    c = np.asarray(confidence, dtype=float)
    r = np.asarray(acc_restored, dtype=float)
    f = np.asarray(acc_fallback, dtype=float)
    if not (len(c) == len(r) == len(f)) or len(c) == 0:
        raise ValueError("confidence, acc_restored and acc_fallback need the same non-zero length")
    c = np.where(np.isfinite(c), c, -np.inf)
    candidates = np.unique(np.r_[c[np.isfinite(c)], np.inf])
    best_t, best_acc = np.inf, -np.inf
    for t in candidates:                        # ascending; ">=" keeps the larger t on ties
        acc = float(gated(c, r, f, t).mean())
        if acc >= best_acc - 1e-12:
            best_t, best_acc = float(t), acc
    return best_t, best_acc


# --------------------------------------------------------------------------- #
# assembling per-image records from the cached results
# --------------------------------------------------------------------------- #
def image_table(res: pd.DataFrame, chosen: pd.DataFrame) -> pd.DataFrame:
    """One row per (image, method): confidence, and accuracy / silent outcome of
    the blind (estimated-kernel) arm, the oracle arm, unsharp and unrestored."""
    acc = chosen[(chosen.selection == "acc_best") & chosen.source.isin(["synthetic", "ccpd_base"])]
    keys = ["key", "plate_id", "source", "split", "group", "bsnr_db", "downsample_factor"]

    def arm(d, prefix):
        d = d.drop_duplicates(["key", "method"])
        return d[["key", "method", "char_acc", "outcome_line"]].rename(
            columns={"char_acc": f"{prefix}_acc", "outcome_line": f"{prefix}_outcome"})

    blind = acc[(acc.psf_mode == "blind") & acc.method.isin(METHODS)]
    base = blind[keys + ["method", "est_confidence"]].drop_duplicates(["key", "method"])
    t = base.merge(arm(blind, "blind"), on=["key", "method"])
    t = t.merge(arm(acc[(acc.psf_mode == "oracle") & acc.method.isin(METHODS)], "oracle"),
                on=["key", "method"], how="left")
    uns = arm(acc[acc.method == "unsharp"], "unsharp").drop(columns="method")
    t = t.merge(uns, on="key", how="left")
    deg = res[res.method == "degraded"][["key", "char_acc", "outcome_line"]].rename(
        columns={"char_acc": "unrestored_acc", "outcome_line": "unrestored_outcome"})
    t = t.merge(deg.drop_duplicates("key"), on="key", how="left")
    t["est_confidence"] = pd.to_numeric(t.est_confidence, errors="coerce")
    return t


def thresholds(table: pd.DataFrame) -> pd.DataFrame:
    """t per source x factor x method x variant, chosen on the tuning images."""
    rows = []
    tune = table[table.split == "tune"]
    for (source, factor, method), d in tune.groupby(["source", "downsample_factor", "method"]):
        for variant, fb in VARIANTS.items():
            ok = d[f"{fb}_acc"].notna()
            t, acc = choose_threshold(d.est_confidence[ok], d.blind_acc[ok], d[f"{fb}_acc"][ok])
            rows.append({"source": source, "downsample_factor": factor, "method": method,
                         "variant": variant, "fallback": fb, "t": t, "tune_acc": acc,
                         "tune_images": int(ok.sum()),
                         "tune_restored": float((d.est_confidence[ok] >= t).mean())})
    return pd.DataFrame(rows)


def _plate(d: pd.DataFrame, values) -> pd.Series:
    return pd.Series(np.asarray(values, dtype=float), index=d.plate_id.to_numpy()).groupby(level=0).mean()


def gate_report(table: pd.DataFrame, thr: pd.DataFrame) -> pd.DataFrame:
    """Test-split results per source x factor x group (and all groups) x method x variant."""
    test = table[table.split == "test"]
    rows = []
    for r in thr.itertuples():
        d0 = test[(test.source == r.source) & (test.downsample_factor == r.downsample_factor)
                  & (test.method == r.method)]
        fb = r.fallback
        for group in (*GROUPS, "all"):
            d = d0 if group == "all" else d0[d0.group == group]
            d = d[d[f"{fb}_acc"].notna()]
            if d.empty:
                continue
            restore = (d.est_confidence >= r.t).to_numpy()
            g_acc = gated(d.est_confidence, d.blind_acc, d[f"{fb}_acc"], r.t)
            g_sil = np.where(restore, d.blind_outcome == "silent", d[f"{fb}_outcome"] == "silent")
            u_sil = (d.blind_outcome == "silent").to_numpy()
            gm, glo, ghi = bootstrap_ci(_plate(d, g_acc))
            diff = paired_bootstrap_ci(_plate(d, g_acc), _plate(d, d.blind_acc))
            sil = paired_bootstrap_ci(_plate(d, g_sil), _plate(d, u_sil))
            rows.append({"source": r.source, "downsample_factor": r.downsample_factor,
                         "group": group, "method": r.method, "variant": r.variant,
                         "fallback": fb, "t": r.t, "plates": d.plate_id.nunique(),
                         "ungated": float(d.blind_acc.mean()), "gated": gm,
                         "gated_lo": glo, "gated_hi": ghi,
                         "gated_minus_ungated": diff[0], "gmu_lo": diff[1], "gmu_hi": diff[2],
                         "unrestored": float(d.unrestored_acc.mean()),
                         "unsharp": float(d.unsharp_acc.mean()),
                         "true_kernel": float(d.oracle_acc.mean()),
                         "fraction_restored": float(restore.mean()),
                         "silent_ungated": float(u_sil.mean()),
                         "silent_gated": float(g_sil.mean()),
                         "silent_change_gated_vs_ungated": sil[0],
                         "silent_lo": sil[1], "silent_hi": sil[2]})
    return pd.DataFrame(rows)


def real_gate(real: pd.DataFrame, choices: pd.DataFrame, thr: pd.DataFrame) -> pd.DataFrame:
    """Captured plates: ccpd_base thresholds and transfer parameters."""
    rows = []
    deg = real[real.method == "degraded"].drop_duplicates("key").set_index("key")
    choice = choices.set_index("method")
    if "unsharp" not in choice.index:
        return pd.DataFrame()
    uns_v = float(choice.loc["unsharp", "transfer_acc_best"])
    uns = real[(real.method == "unsharp")
               & np.isclose(real.param_value, uns_v, rtol=1e-9, atol=0)].set_index("key")
    t_base = thr[(thr.source == "ccpd_base") & (thr.downsample_factor == 1)]
    for method in METHODS:
        v = float(choice.loc[method, "transfer_acc_best"])
        m = real[(real.method == method)
                 & np.isclose(real.param_value, v, rtol=1e-9, atol=0)].set_index("key")
        for r in t_base[t_base.method == method].itertuples():
            fb = deg if r.fallback == "unrestored" else uns
            test_keys = m.index[m.split == "test"]
            for subset, keys in ((f"all {m.plate_id.nunique()}", m.index),
                                 (f"test {m.loc[test_keys].plate_id.nunique()}", test_keys)):
                d = m.loc[keys]
                conf = pd.to_numeric(d.est_confidence, errors="coerce")
                f_acc = fb.loc[keys].char_acc.astype(float)
                f_out = fb.loc[keys].outcome_line
                g = gated(conf, d.char_acc.astype(float), f_acc, r.t)
                restore = (conf >= r.t).to_numpy()
                g_sil = np.where(restore, d.outcome_line == "silent", f_out == "silent")
                plates = d.plate_id.to_numpy()
                gs = pd.Series(g, index=plates)
                un = deg.loc[keys].char_acc.astype(float)
                vs_unres = paired_bootstrap_ci(gs, pd.Series(un.to_numpy(), index=plates))
                m_, lo, hi = bootstrap_ci(gs)
                rows.append({"subset": subset, "method": method, "param": v,
                             "variant": r.variant, "fallback": r.fallback, "t": r.t,
                             "plates": len(d), "unrestored": float(un.mean()),
                             "ungated": float(d.char_acc.astype(float).mean()),
                             "gated": m_, "gated_lo": lo, "gated_hi": hi,
                             "gated_minus_unrestored": vs_unres[0], "gmu_lo": vs_unres[1],
                             "gmu_hi": vs_unres[2], "fraction_restored": float(restore.mean()),
                             "silent_ungated": float((d.outcome_line == "silent").mean()),
                             "silent_gated": float(g_sil.mean())})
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
    sel = select_parameters(res)
    chosen = apply_selection(res, sel)
    table = image_table(res, chosen)
    thr = thresholds(table)
    report = gate_report(table, thr)
    thr.to_csv(adir / "e11_thresholds.csv", index=False)
    report.to_csv(adir / "e11_gate.csv", index=False)
    real = load_real(out)
    if real is not None:
        choices, _ = real_blur_tables(real, res)
        real_gate(real, choices, thr).to_csv(adir / "e11_gate_real.csv", index=False)
    print(thr.to_string(float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
