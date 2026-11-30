"""Phase 6 analysis of ``run_ocr_benchmark`` output.

Parameter selection (tuning plates only)
----------------------------------------
For every cell ``source x group-set x method x psf_mode x BSNR x factor x
smear band`` the parameter with the best mean **PSNR** and the one with the
best mean **character accuracy** on tuning plates are chosen (ties: higher
PSNR, then the first grid value).  Group-set is ``motion`` (pure + mixed
pooled for selection, reported separately), ``none`` or ``pure_defocus``.
ccpd_blur has no tuning of its own: it uses the ccpd_base *blind* choice
for the same cell.  If a cell has no tuning rows, the band is dropped, then
the BSNR, then the source (needed for none / pure_defocus, which have only 2
and 4 tuning plates); the level used is recorded per cell.  The Stage 8
**deployable** fixed parameter is the third selection.

Reporting (test plates)
-----------------------
* 95 % bootstrap CIs over plates (1000 resamples); paired bootstrap for
  differences (accuracy-best minus PSNR-best, oracle minus blind).
* CCPD: absolute accuracy, the clean ceiling, and the fraction of the gap
  recovered ``(method - degraded) / (clean - degraded)``.
* Outcomes with ``line_conf`` = pre-registered ``combined``, tau = 70; CCPD
  silent rate as a change vs the unrestored baseline.
* none / pure_defocus and ccpd_blur in their own tables.

Usage::

    python -m experiments.analyze_ocr_benchmark --out experiments/results/ocr/pilot
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.bootstrap import N_RESAMPLES, SEED, bootstrap_ci, paired_bootstrap_ci
from experiments.run_ocr_benchmark import GRIDS, UNSHARP_CODES
from license_plate_restoration.scoring import (
    confusion_change,
    confusion_counts,
    expected_calibration_error,
)

ROOT = Path(__file__).resolve().parents[1]
OCR_DIR = ROOT / "experiments" / "results" / "ocr"
BANDS = ([0, 2, 5, 10, 15, 21], ["3-5", "7-11", "13-21", "23-31", "33-43"])
METHODS = ("inverse", "wiener", "cls", "rl")
UNSHARP = "unsharp"          # effort level 1: PSF-free sharpening baseline
MIN_GAP = 0.05          # gap recovered is reported only when clean - degraded >= 5 points
# Selection is per group; a group with fewer tuning plates than this (per source)
# is pooled with its sibling group, and the pooling is recorded.
MIN_GROUP_PLATES = 10
POOLED_GROUP = {"pure_motion": "motion", "mixed": "motion",
                "none": "non_motion", "pure_defocus": "non_motion"}
POOLED = ("motion", "non_motion")
SELECTIONS = ("psnr_best", "acc_best", "deployable")
OUTCOME_COLOURS = {"correct": "#2a78d6", "honest": "#1baf7a", "silent": "#eb6834"}
MODE_COLOURS = {"oracle": "#2a78d6", "blind": "#eb6834"}
INK, INK_MUTED, GRID_C = "#0b0b0b", "#52514e", "#e4e3df"


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def group_of(length: int, radius: int) -> str:
    if length > 0:
        return "pure_motion" if radius == 0 else "mixed"
    return "pure_defocus" if radius > 0 else "none"


def load(out: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    res = pd.read_csv(out / "results.csv", keep_default_na=False, low_memory=False,
                      na_values={"psnr": [""], "ssim": [""], "char_acc": [""],
                                 "line_conf": [""], "param_value": [""]})
    for col in ("psnr", "ssim", "char_acc", "line_conf", "param_value", "bsnr_db"):
        res[col] = pd.to_numeric(res[col], errors="coerce")
    res["exact"] = res["exact"].astype(str) == "True"
    errors = res[res.error.astype(str) != ""]
    res = res[res.error.astype(str) == ""].copy()

    # no-restore OCR comes from degraded_reads.csv (same frozen OCR, Phase 5)
    deg = pd.read_csv(OCR_DIR / "degraded_reads.csv", keep_default_na=False)
    deg = deg.rename(columns={"combined": "dr_conf", "char_acc": "dr_acc", "exact": "dr_exact",
                              "pred": "dr_pred", "pairs": "dr_pairs"})
    deg["dr_exact"] = deg["dr_exact"].astype(str) == "True"
    is_deg = res.method == "degraded"
    merged = res[is_deg].merge(deg[["key", "dr_conf", "dr_acc", "dr_exact", "dr_pred",
                                    "dr_pairs"]], on="key", how="left")
    merged["line_conf"] = merged.dr_conf.astype(float)
    merged["char_acc"] = merged.dr_acc.astype(float)
    merged["exact"] = merged.dr_exact
    merged["pred_line"] = merged.dr_pred
    merged["pairs"] = merged.dr_pairs
    merged["outcome_line"] = np.where(merged.exact, "correct",
                                      np.where(merged.line_conf < 70, "honest", "silent"))
    res = pd.concat([res[~is_deg], merged[res.columns]], ignore_index=True)

    res["group"] = [group_of(int(a), int(b)) for a, b in zip(res.blur_length, res.defocus_radius)]
    res["band"] = pd.cut(res.blur_length.astype(int), BANDS[0], labels=BANDS[1]).astype(str)
    res.loc[res.blur_length.astype(int) == 0, "band"] = "none"
    res["selset"] = np.where(res.group.isin(["pure_motion", "mixed"]), "motion", res.group)
    res["selgroup"] = assign_selgroups(res)

    clean = pd.read_csv(OCR_DIR / "gate_items.csv", keep_default_na=False)
    clean = clean[clean.variant.isin(["selected", "selected (tune)"])].copy()
    clean["exact"] = clean["exact"].astype(str) == "True"
    return res, clean, errors


# --------------------------------------------------------------------------- #
# Selection
# --------------------------------------------------------------------------- #
def tuning_plates_per_group(res: pd.DataFrame) -> pd.Series:
    """Tuning plates per (source, group); ccpd_blur grid rows borrow ccpd_base's."""
    t = res[(res.split == "tune") & (res.source != "ccpd_blur")]
    return t.groupby(["source", "group"]).plate_id.nunique()


def assign_selgroups(res: pd.DataFrame) -> np.ndarray:
    """The group a row is selected in: its own group when that group has at least
    MIN_GROUP_PLATES tuning plates in its source, else the pooled sibling set
    (pure_motion + mixed -> "motion", none + pure_defocus -> "non_motion")."""
    counts = tuning_plates_per_group(res)
    out = []
    for source, group in zip(res.source, res.group):
        src = "ccpd_base" if source == "ccpd_blur" else source
        n = counts.get((src, group), 0)
        out.append(group if n >= MIN_GROUP_PLATES else POOLED_GROUP[group])
    return np.asarray(out, dtype=object)


CELL = ["source", "selgroup", "method", "psf_mode", "bsnr_db", "downsample_factor", "band"]
FALLBACKS = (CELL, [c for c in CELL if c != "band"],
             [c for c in CELL if c not in ("band", "bsnr_db")],
             ["selgroup", "method", "psf_mode", "downsample_factor"])   # pools sources


def _pick(agg: pd.DataFrame) -> tuple[float, float]:
    """PSNR-best and accuracy-best value of an aggregated (param -> psnr, acc) table;
    ties break on higher PSNR, then on the smaller value."""
    agg = agg.reset_index()
    p = agg.sort_values(["psnr", "param_value"], ascending=[False, True]).iloc[0]
    a = agg.sort_values(["acc", "psnr", "param_value"], ascending=[False, False, True]).iloc[0]
    return float(p.param_value), float(a.param_value)


def _best(d: pd.DataFrame, allowed: set[float] | None = None) -> pd.Series:
    """Best values over a pool of tuning records.

    * Only values present on **every** image of the pool compete: RL k = 300 /
      500 run on long smears only, so a pooled cell must not compare a value
      measured on a subset of images with values measured on all of them.
    * ``allowed`` restricts the candidates to the values the *target* cell has
      (a short-smear cell borrowing a pooled choice must not get k = 500)."""
    cover = d.groupby("param_value").key.nunique()
    keep = set(cover[cover == cover.max()].index)
    if allowed is not None:
        keep &= allowed
    d = d[d.param_value.isin(keep)]
    if d.empty:
        return pd.Series({"psnr_best": np.nan, "acc_best": np.nan, "tune_rows": 0})
    agg = d.groupby("param_value").agg(psnr=("psnr", "mean"), acc=("char_acc", "mean"))
    psnr_best, acc_best = _pick(agg)
    return pd.Series({"psnr_best": psnr_best, "acc_best": acc_best, "tune_rows": len(d)})


def select_parameters(res: pd.DataFrame) -> pd.DataFrame:
    rest = res[res.method != "degraded"]
    # the deployable Wiener K is an extra value, not part of the swept grid
    swept = rest[~((rest.method == "wiener") & rest.is_deployable.astype(str).eq("True"))]
    tune = swept[(swept.split == "tune") & (swept.param_name != "")
                 & (swept.source != "ccpd_blur")]
    pools = {i: dict(tuple(tune.groupby(keys))) for i, keys in enumerate(FALLBACKS)}
    # the values each target cell actually has records for
    available = {k: set(v) for k, v in swept.groupby(CELL).param_value.unique().items()}
    rows = []
    for cell, allowed in available.items():
        c = dict(zip(CELL, cell))
        # ccpd_blur borrows the ccpd_base blind choice (same fallback chain)
        lookup = {**c, "source": "ccpd_base"} if c["source"] == "ccpd_blur" else c
        for level, keys in enumerate(FALLBACKS):
            k = tuple(lookup[x] for x in keys)
            k = k[0] if len(k) == 1 else k
            if k in pools[level]:
                best = _best(pools[level][k], allowed)
                if best.tune_rows > 0:
                    rows.append({**c, **best.to_dict(), "fallback_level": level})
                    break
        else:
            rows.append({**c, "psnr_best": np.nan, "acc_best": np.nan, "tune_rows": 0,
                         "fallback_level": -1})
    return pd.DataFrame(rows)


def apply_selection(res: pd.DataFrame, sel: pd.DataFrame) -> pd.DataFrame:
    """One row per (key, psf_mode, method, selection) for the chosen parameters."""
    rest = res[res.method != "degraded"].copy()
    m = rest.merge(sel, on=CELL, how="left")
    out = []
    for name in ("psnr_best", "acc_best"):
        pick = m[np.isclose(m.param_value, m[name], rtol=1e-9, atol=0.0)
                 & ~((m.method == "wiener") & m.is_deployable.astype(str).eq("True"))]
        out.append(pick.assign(selection=name))
    # the deployable setting is fixed, so no selection fallback applies to it
    out.append(m[m.is_deployable.astype(str) == "True"].assign(selection="deployable",
                                                                fallback_level=np.nan))
    return pd.concat(out, ignore_index=True)


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #
def _ci_cols(d: pd.DataFrame, col: str, prefix: str) -> dict:
    mean, lo, hi = bootstrap_ci(d.groupby("plate_id")[col].mean())
    return {prefix: mean, f"{prefix}_lo": lo, f"{prefix}_hi": hi}


def summary_table(chosen: pd.DataFrame, base: pd.DataFrame, clean: pd.DataFrame) -> pd.DataFrame:
    """Test-split summary per source x group x factor x psf_mode x method x selection."""
    test = chosen[chosen.split == "test"]
    keys = ["source", "group", "downsample_factor"]
    rows = []
    deg = base[(base.method == "degraded") & (base.split == "test")]
    for k, d in test.groupby(keys + ["psf_mode", "method", "selection"]):
        row = dict(zip(keys + ["psf_mode", "method", "selection"], k))
        row["plates"] = d.plate_id.nunique()
        row["fallback_max"] = d.fallback_level.max()      # >0: a cell used a fallback
        row["group_pooled"] = bool(d.selgroup.isin(POOLED).any())
        if k[3] == "oracle":
            row["oracle_kind"] = "exact" if k[2] == 1 else "approximate oracle"
        row.update(_ci_cols(d, "char_acc", "acc"))
        row.update(_ci_cols(d.assign(e=d.exact.astype(float)), "e", "exact"))
        if d.psnr.notna().any():
            row.update(_ci_cols(d, "psnr", "psnr"))
            row["ssim"] = d.ssim.mean()
        row["ece_c"] = expected_calibration_error(d.line_conf, d.exact).ece
        row["silent_rate"] = (d.outcome_line == "silent").mean()
        dd = deg[(deg.source == k[0]) & (deg.group == k[1]) & (deg.downsample_factor == k[2])
                 & deg.plate_id.isin(d.plate_id)]
        row["degraded_acc"] = dd.char_acc.mean()
        row["silent_change_vs_degraded"] = row["silent_rate"] - (dd.outcome_line == "silent").mean()
        if k[0] == "ccpd_base":
            c = clean[(clean.source == "ccpd_base") & (clean.factor == k[2])
                      & clean.plate_id.isin(d.plate_id)]
            row["clean_ceiling"] = c.char_acc.mean()
            gap = row["clean_ceiling"] - row["degraded_acc"]
            # undefined when unrestored is already at (or above) the ceiling:
            # none / pure_defocus have clean - degraded ~ 0 and the ratio explodes
            row["gap_recovered"] = ((row["acc"] - row["degraded_acc"]) / gap
                                    if gap >= MIN_GAP else np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def baseline_table(base: pd.DataFrame, clean: pd.DataFrame) -> pd.DataFrame:
    deg = base[(base.method == "degraded") & (base.split == "test")]
    rows = []
    for k, d in deg.groupby(["source", "group", "downsample_factor"]):
        row = {"source": k[0], "group": k[1], "downsample_factor": k[2],
               "plates": d.plate_id.nunique()}
        row.update(_ci_cols(d, "char_acc", "degraded_acc"))
        row["degraded_exact"] = d.exact.mean()
        row["degraded_psnr"] = d.psnr.mean()
        row["degraded_silent_rate"] = (d.outcome_line == "silent").mean()
        c = clean[(clean.source == k[0]) & (clean.factor == k[2]) & clean.plate_id.isin(d.plate_id)]
        row["clean_acc"] = c.char_acc.mean() if len(c) else np.nan
        row["clean_exact"] = c.exact.mean() if len(c) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def psnr_tuning_loss(chosen: pd.DataFrame) -> pd.DataFrame:
    """Paired (acc-best minus PSNR-best) accuracy on test plates."""
    test = chosen[chosen.split == "test"]
    rows = []
    for k, d in test.groupby(["source", "group", "downsample_factor", "psf_mode", "method"]):
        a = d[d.selection == "acc_best"].groupby("plate_id").char_acc.mean()
        p = d[d.selection == "psnr_best"].groupby("plate_id").char_acc.mean()
        mean, lo, hi, n = paired_bootstrap_ci(a, p)
        rows.append(dict(zip(["source", "group", "downsample_factor", "psf_mode", "method"], k),
                         acc_lost_by_psnr_tuning=mean, lo=lo, hi=hi, plates=n,
                         fallback_max=d[d.selection != "deployable"].fallback_level.max(),
                         group_pooled=bool(d.selgroup.isin(POOLED).any())))
    return pd.DataFrame(rows)


def oracle_blind_matched(res: pd.DataFrame, sel: pd.DataFrame) -> pd.DataFrame:
    """E4, primary: oracle minus blind at MATCHED parameters (test plates).

    Both arms are scored at the same parameter value, chosen on tuning plates
    (a) by the oracle arm and (b) by the blind arm, per selection cell, so a
    gap cannot come from the two arms having picked different settings."""
    rest = res[res.method.isin(METHODS) & (res.split == "test")
               & (res.source != "ccpd_blur")
               & ~((res.method == "wiener") & res.is_deployable.astype(str).eq("True"))]
    cell = [c for c in CELL if c != "psf_mode"]
    picks = sel[sel.source != "ccpd_blur"].pivot_table(index=cell, columns="psf_mode",
                                                       values="acc_best", aggfunc="first")
    picks.columns = [f"p_{c}" for c in picks.columns]
    m = rest.merge(picks.reset_index(), on=cell, how="inner")
    keys = ["source", "group", "downsample_factor", "bsnr_db", "method"]
    rows = []
    for k, d in m.groupby(keys):
        row = dict(zip(keys, k))
        row["oracle_kind"] = "exact" if k[2] == 1 else "approximate oracle"
        row["group_pooled"] = bool(d.selgroup.isin(POOLED).any())
        for name, col in (("at_oracle_param", "p_oracle"), ("at_blind_param", "p_blind")):
            x = d[np.isclose(d.param_value, d[col], rtol=1e-9, atol=0.0)]
            o = x[x.psf_mode == "oracle"].groupby("plate_id").char_acc.mean()
            b = x[x.psf_mode == "blind"].groupby("plate_id").char_acc.mean()
            mean, lo, hi, n = paired_bootstrap_ci(o, b)
            row.update({f"oracle_acc_{name}": o.mean(), f"blind_acc_{name}": b.mean(),
                        f"gap_{name}": mean, f"lo_{name}": lo, f"hi_{name}": hi,
                        "plates": n})
        rows.append(row)
    return pd.DataFrame(rows)


def oracle_blind_curve(res: pd.DataFrame) -> pd.DataFrame:
    """E4 at every grid value: oracle minus blind, same parameter (test plates)."""
    rest = res[res.method.isin(METHODS) & (res.split == "test")
               & (res.source != "ccpd_blur")
               & ~((res.method == "wiener") & res.is_deployable.astype(str).eq("True"))]
    keys = ["source", "group", "downsample_factor", "method", "param_value"]
    rows = []
    for k, d in rest.groupby(keys):
        o = d[d.psf_mode == "oracle"].groupby("plate_id").char_acc.mean()
        b = d[d.psf_mode == "blind"].groupby("plate_id").char_acc.mean()
        mean, lo, hi, n = paired_bootstrap_ci(o, b)
        rows.append({**dict(zip(keys, k)),
                     "oracle_kind": "exact" if k[2] == 1 else "approximate oracle",
                     "oracle_acc": o.mean(), "blind_acc": b.mean(), "gap": mean,
                     "lo": lo, "hi": hi, "plates": n})
    return pd.DataFrame(rows)


def oracle_blind_gap(chosen: pd.DataFrame) -> pd.DataFrame:
    """E4, secondary: oracle minus blind with each arm at ITS OWN accuracy-best
    parameter.  Can differ from the matched comparison purely through selection."""
    test = chosen[(chosen.split == "test") & (chosen.selection == "acc_best")
                  & (chosen.source != "ccpd_blur") & chosen.method.isin(METHODS)]
    rows = []
    for k, d in test.groupby(["source", "group", "downsample_factor", "bsnr_db", "method"]):
        o = d[d.psf_mode == "oracle"].groupby("plate_id").char_acc.mean()
        b = d[d.psf_mode == "blind"].groupby("plate_id").char_acc.mean()
        mean, lo, hi, n = paired_bootstrap_ci(o, b)
        rows.append(dict(zip(["source", "group", "downsample_factor", "bsnr_db", "method"], k),
                         oracle_acc=o.mean(), blind_acc=b.mean(), gap=mean, lo=lo, hi=hi,
                         plates=n, fallback_max=d.fallback_level.max(),
                         group_pooled=bool(d.selgroup.isin(POOLED).any()),
                         oracle_kind="exact" if k[2] == 1 else "approximate oracle"))
    return pd.DataFrame(rows)


def confusion_vs_clean(chosen: pd.DataFrame, clean: pd.DataFrame, top: int = 8) -> pd.DataFrame:
    """Largest increases in confusion rate vs clean, per source, oracle acc-best."""
    rows = []
    test = chosen[(chosen.split == "test") & (chosen.selection == "acc_best")
                  & (chosen.psf_mode == "oracle")]
    for source in ("synthetic", "ccpd_base"):
        cl = clean[(clean.source == source) & clean.plate_id.isin(test.plate_id)]
        c_counts = confusion_counts(json.loads(p) for p in cl.pairs)
        for method, d in test[test.source == source].groupby("method"):
            m_counts = confusion_counts(json.loads(p) for p in d.pairs)
            change = confusion_change(m_counts, c_counts)
            for (t, p), v in sorted(change.items(), key=lambda kv: -kv[1])[:top]:
                c_tot = sum(n for (tt, _), n in c_counts.items() if tt == t)
                m_tot = sum(n for (tt, _), n in m_counts.items() if tt == t)
                rows.append({"source": source, "method": method, "truth": t,
                             "read": p or "(deleted)",
                             "clean_rate": c_counts.get((t, p), 0) / c_tot if c_tot else np.nan,
                             "method_rate": m_counts.get((t, p), 0) / m_tot if m_tot else np.nan,
                             "change": v})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def _style(ax) -> None:
    ax.grid(True, color=GRID_C, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_MUTED)
    ax.tick_params(colors=INK_MUTED, labelsize=8)


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def fig_e1(res: pd.DataFrame, figdir: Path, source: str = "synthetic", factor: int = 1) -> list[Path]:
    """PSNR (top) and accuracy (bottom) vs parameter, one figure per method, columns = band."""
    plt = _plt()
    test = res[(res.split == "test") & (res.source == source) & (res.downsample_factor == factor)
               & (res.selset == "motion") & (res.method != "degraded")
               & ~((res.method == "wiener") & res.is_deployable.astype(str).eq("True"))]
    paths = []
    for method in METHODS:
        d = test[test.method == method]
        bands = [b for b in BANDS[1] if b in set(d.band)]
        if not bands:
            continue
        fig, axes = plt.subplots(2, len(bands), figsize=(2.6 * len(bands) + 1, 4.8),
                                 sharex=True, squeeze=False)
        for j, band in enumerate(bands):
            for mode in ("oracle", "blind"):
                s = d[(d.band == band) & (d.psf_mode == mode)].groupby("param_value").agg(
                    psnr=("psnr", "mean"), acc=("char_acc", "mean"))
                for i, col in enumerate(("psnr", "acc")):
                    axes[i, j].plot(s.index, s[col] * (100 if col == "acc" else 1),
                                    color=MODE_COLOURS[mode], linewidth=2, marker="o",
                                    markersize=4, label=f"{mode} PSF")
            n = d[d.band == band].plate_id.nunique()
            axes[0, j].set_title(f"smear {band} px ({n} plates)", fontsize=9, color=INK)
            axes[1, j].set_xscale("log")
            axes[1, j].set_xlabel(GRIDS[method][0], color=INK, fontsize=9)
            for i in range(2):
                _style(axes[i, j])
            axes[1, j].set_ylim(0, 102)
        axes[0, 0].set_ylabel("interior PSNR (dB)", color=INK, fontsize=9)
        axes[1, 0].set_ylabel("character accuracy (%)", color=INK, fontsize=9)
        axes[0, 0].legend(frameon=False, fontsize=7)
        fig.suptitle(f"E1 {method}: {source}, motion blur, x{factor}, test plates", fontsize=10)
        fig.tight_layout()
        path = figdir / f"e1_{method}_{source}_x{factor}.png"
        fig.savefig(path, dpi=140)
        plt.close(fig)
        paths.append(path)
    return paths


def fig_e4(gap: pd.DataFrame, figdir: Path) -> Path:
    """Matched-parameter gap (both arms at the oracle arm's choice)."""
    plt = _plt()
    gap = gap.rename(columns={"gap_at_oracle_param": "gap"})
    d = gap[(gap.source == "synthetic") & (gap.downsample_factor == 1)]
    groups = [g for g in ("pure_motion", "mixed", "none", "pure_defocus") if g in set(d.group)]
    fig, axes = plt.subplots(1, len(groups), figsize=(3.2 * len(groups), 3.2),
                             sharey=True, squeeze=False)
    colours = ("#2a78d6", "#eb6834", "#1baf7a", "#8a5cd6")
    for j, g in enumerate(groups):
        ax = axes[0, j]
        for c, method in zip(colours, METHODS):
            s = d[(d.group == g) & (d.method == method)].sort_values("bsnr_db")
            ax.plot(s.bsnr_db, s.gap * 100, color=c, linewidth=2, marker="o", markersize=4,
                    label=method)
        ax.axhline(0, color=INK_MUTED, linewidth=0.8)
        ax.set_title(g.replace("_", " "), fontsize=9, color=INK)
        ax.set_xlabel("BSNR (dB)", color=INK, fontsize=9)
        ax.set_xticks([20, 25, 30, 40])
        _style(ax)
    axes[0, 0].set_ylabel("oracle - blind accuracy (pts)", color=INK, fontsize=9)
    axes[0, 0].legend(frameon=False, fontsize=7)
    fig.suptitle("E4: synthetic, x1 (exact oracle), both arms at the same parameter (test)",
                 fontsize=10)
    fig.tight_layout()
    path = figdir / "e4_oracle_blind_gap.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def fig_e6_outcomes(chosen: pd.DataFrame, base: pd.DataFrame, figdir: Path) -> list[Path]:
    plt = _plt()
    paths = []
    for source in ("synthetic", "ccpd_base"):
        test = chosen[(chosen.split == "test") & (chosen.source == source)
                      & (chosen.selection == "acc_best") & (chosen.psf_mode == "oracle")
                      & (chosen.selset == "motion")]
        deg = base[(base.method == "degraded") & (base.split == "test")
                   & (base.source == source) & (base.selset == "motion")]
        bands = [b for b in BANDS[1] if b in set(test.band)]
        if not bands:
            continue
        fig, axes = plt.subplots(1, len(bands), figsize=(2.4 * len(bands) + 1, 3.4),
                                 sharey=True, squeeze=False)
        arms = ["degraded", *METHODS]
        for j, band in enumerate(bands):
            ax = axes[0, j]
            bottom = np.zeros(len(arms))
            for outcome, colour in OUTCOME_COLOURS.items():
                vals = []
                for arm in arms:
                    d = (deg if arm == "degraded" else test[test.method == arm])
                    d = d[d.band == band]
                    vals.append((d.outcome_line == outcome).mean() * 100 if len(d) else 0)
                ax.bar(range(len(arms)), vals, bottom=bottom, color=colour, width=0.7,
                       edgecolor="white", linewidth=1, label=outcome if j == 0 else None)
                bottom += np.array(vals)
            ax.set_xticks(range(len(arms)), ["none" if a == "degraded" else a for a in arms],
                          rotation=45, fontsize=7)
            ax.set_title(f"smear {band} px", fontsize=9, color=INK)
            _style(ax)
        axes[0, 0].set_ylabel("share of reads (%)", color=INK, fontsize=9)
        fig.legend(frameon=False, fontsize=7, loc="upper right")
        fig.suptitle(f"E6 outcomes: {source}, motion, oracle PSF, accuracy-best (test, tau=70)",
                     fontsize=10)
        fig.tight_layout(rect=(0, 0, 0.93, 1))
        path = figdir / f"e6_outcomes_{source}.png"
        fig.savefig(path, dpi=140)
        plt.close(fig)
        paths.append(path)
    return paths


def fig_e6_reliability(chosen: pd.DataFrame, base: pd.DataFrame, best_method: str,
                       figdir: Path) -> Path:
    plt = _plt()
    test = chosen[(chosen.split == "test") & (chosen.source == "synthetic")
                  & (chosen.selection == "acc_best") & (chosen.psf_mode == "oracle")
                  & (chosen.selset == "motion") & (chosen.method == best_method)]
    deg = base[(base.method == "degraded") & (base.split == "test")
               & (base.source == "synthetic") & (base.selset == "motion")]
    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    ax.plot([0, 1], [0, 1], color=INK_MUTED, linewidth=0.8, linestyle="--")
    for (label, d), colour in zip((("no restoration", deg), (f"{best_method} (oracle)", test)),
                                  ("#eb6834", "#2a78d6")):
        cal = expected_calibration_error(d.line_conf.to_numpy(), d.exact.to_numpy())
        occ = cal.count > 0
        ax.plot(cal.mean_confidence[occ], cal.accuracy[occ], color=colour, linewidth=2,
                marker="o", markersize=8,
                label=f"{label}: ECE {cal.ece:.3f}, n={len(d)}")
    ax.set_xlabel("confidence (c) / 100", color=INK, fontsize=9)
    ax.set_ylabel("exact-match rate", color=INK, fontsize=9)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    _style(ax)
    ax.set_title("E6 reliability, synthetic motion (test)", fontsize=10)
    fig.tight_layout()
    path = figdir / "e6_reliability_synthetic.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# RL iterations, real blur, character mode, headlines
# --------------------------------------------------------------------------- #
def rl_vs_iterations(res: pd.DataFrame) -> pd.DataFrame:
    """Test-split RL accuracy / PSNR against k, per source x mode x factor x band."""
    d = res[(res.method == "rl") & (res.split == "test") & (res.selset == "motion")]
    return (d.groupby(["source", "psf_mode", "downsample_factor", "band", "param_value"])
            .agg(plates=("plate_id", "nunique"), acc=("char_acc", "mean"),
                 exact=("exact", "mean"), psnr=("psnr", "mean"),
                 silent_rate=("outcome_line", lambda s: (s == "silent").mean()))
            .reset_index())


def fig_rl_iterations(rl: pd.DataFrame, figdir: Path) -> Path:
    plt = _plt()
    blues = ("#b7d3f2", "#7fb0e6", "#4a8bd6", "#2a6bbf", "#173f80")   # light = short smear
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, mode in zip(axes, ("oracle", "blind")):
        d = rl[(rl.source == "synthetic") & (rl.downsample_factor == 1) & (rl.psf_mode == mode)]
        for colour, band in zip(blues, BANDS[1]):
            s = d[d.band == band].sort_values("param_value")
            if len(s):
                ax.plot(s.param_value, s.acc * 100, color=colour, linewidth=2, marker="o",
                        markersize=4, label=f"smear {band} px")
        ax.set_xscale("log")
        ax.set_xlabel("RL iterations k", color=INK, fontsize=9)
        ax.set_title(f"{mode} PSF", fontsize=9, color=INK)
        ax.set_ylim(0, 102)
        _style(ax)
    axes[0].set_ylabel("character accuracy (%)", color=INK, fontsize=9)
    axes[1].legend(frameon=False, fontsize=7)
    fig.suptitle("RL accuracy vs iterations: synthetic, motion, x1 (test)", fontsize=10)
    fig.tight_layout()
    path = figdir / "rl_vs_iterations_synthetic_x1.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def load_real(out: Path) -> pd.DataFrame | None:
    path = out / "results_real.csv"
    if not path.exists():
        return None
    real = pd.read_csv(path, keep_default_na=False, low_memory=False)
    for col in ("char_acc", "line_conf", "param_value"):
        real[col] = pd.to_numeric(real[col], errors="coerce")
    real["exact"] = real["exact"].astype(str) == "True"
    return real[real.error.astype(str) == ""].copy()


def real_blur_tables(real: pd.DataFrame, res: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Captured ccpd_blur plates: transfer (ccpd_base tuning, blind, x1, pooled)
    vs in-domain (ccpd_blur tuning plates) parameter choice."""
    base = res[(res.source == "ccpd_base") & (res.split == "tune")
               & res.psf_mode.isin(["blind", "none"])
               & (res.downsample_factor == 1) & (res.selset == "motion")
               & (res.method != "degraded")
               # the BSNR-dependent deployable K does not exist for real plates
               & ~((res.method == "wiener") & res.is_deployable.astype(str).eq("True"))]
    real_tune = real[(real.split == "tune") & (real.method != "degraded")]
    choices = []
    for method in (*METHODS, UNSHARP):
        if not (real_tune.method == method).any():
            continue
        b = _best(base[base.method == method])
        r = real_tune[real_tune.method == method].groupby("param_value").char_acc.mean()
        choices.append({"method": method, "transfer_acc_best": b.acc_best,
                        "transfer_psnr_best": b.psnr_best,
                        "indomain_acc_best": float(r.idxmax()),
                        "transfer_tune_rows": b.tune_rows, "indomain_tune_plates":
                        real_tune[real_tune.method == method].plate_id.nunique()})
    choices = pd.DataFrame(choices)

    rows = []
    test = real[real.split == "test"]
    for subset, d in ((f"all {real.plate_id.nunique()}", real),
                      (f"test {test.plate_id.nunique()}", test)):
        deg = d[d.method == "degraded"]
        deg_acc = deg.groupby("plate_id").char_acc.mean()
        deg_sil = deg.assign(s=deg.outcome_line == "silent").groupby("plate_id").s.mean()
        m, lo, hi = bootstrap_ci(deg_acc)
        rows.append({"subset": subset, "method": "no restoration", "selection": "",
                     "param": np.nan, "plates": len(deg_acc), "acc": m, "acc_lo": lo,
                     "acc_hi": hi, "exact": deg.exact.mean(),
                     "silent_rate": deg_sil.mean()})
        for c in choices.itertuples():
            for name, value in (("transfer acc-best (ccpd_base)", c.transfer_acc_best),
                                ("transfer PSNR-best (ccpd_base)", c.transfer_psnr_best),
                                ("in-domain acc-best (ccpd_blur tune)", c.indomain_acc_best)):
                x = d[(d.method == c.method)
                      & np.isclose(d.param_value, value, rtol=1e-9, atol=0)]
                if x.empty:
                    raise ValueError(f"no real-blur rows for {c.method} = {value}")
                acc = x.groupby("plate_id").char_acc.mean()
                m, lo, hi = bootstrap_ci(acc)
                dm, dlo, dhi, _ = paired_bootstrap_ci(acc, deg_acc)
                sil = x.assign(s=x.outcome_line == "silent").groupby("plate_id").s.mean()
                rows.append({"subset": subset, "method": c.method, "selection": name,
                             "param": value, "plates": len(acc), "acc": m, "acc_lo": lo,
                             "acc_hi": hi, "exact": x.exact.mean(),
                             "vs_unrestored": dm, "vs_lo": dlo, "vs_hi": dhi,
                             "silent_rate": sil.mean(),
                             "silent_change_vs_unrestored": sil.mean() - deg_sil.mean(),
                             "ece_c": expected_calibration_error(x.line_conf, x.exact).ece})
            t = d[(d.method == c.method)
                  & np.isclose(d.param_value, c.transfer_acc_best, rtol=1e-9, atol=0)]
            i = d[(d.method == c.method)
                  & np.isclose(d.param_value, c.indomain_acc_best, rtol=1e-9, atol=0)]
            dm, dlo, dhi, n = paired_bootstrap_ci(i.groupby("plate_id").char_acc.mean(),
                                                  t.groupby("plate_id").char_acc.mean())
            rows.append({"subset": subset, "method": c.method,
                         "selection": "transfer loss (in-domain minus transfer)",
                         "plates": n, "acc": dm, "acc_lo": dlo, "acc_hi": dhi})
    return choices, pd.DataFrame(rows)


def merge_char(chosen: pd.DataFrame, out: Path) -> pd.DataFrame | None:
    path = out / "char_results.csv"
    if not path.exists():
        return None
    ch = pd.read_csv(path, keep_default_na=False, low_memory=False)
    ch = ch[ch.error.astype(str) == ""].copy()
    ch["exact_char"] = ch.exact_char.astype(str) == "True"
    ch["char_acc_char"] = pd.to_numeric(ch.char_acc_char)
    ch["n_segments"] = pd.to_numeric(ch.n_segments)
    ch["downsample_factor"] = pd.to_numeric(ch.downsample_factor)
    return ch


def _task_id(df: pd.DataFrame) -> pd.Series:
    return (df.key + "|" + df.psf_mode + "|" + df.method + "|"
            + df.param_value.map(lambda v: f"{float(v):.6g}"))


def line_vs_char(chosen: pd.DataFrame, ch: pd.DataFrame, res: pd.DataFrame) -> pd.DataFrame:
    """Line vs character-mode accuracy on identical images (test split, acc-best)."""
    cols = ["task_id", "char_acc_char", "exact_char", "n_segments"]
    sel = chosen[(chosen.split == "test") & (chosen.selection == "acc_best")].copy()
    sel["task_id"] = _task_id(sel)
    m = sel.merge(ch[cols], on="task_id")
    deg = res[(res.method == "degraded") & (res.split == "test")].copy()
    deg["task_id"] = deg.key + "|none|degraded|nan"
    deg = deg.merge(ch[cols], on="task_id")
    clean = ch[ch.method == "clean"]
    rows = []
    both = pd.concat([m, deg.assign(selection="", psf_mode="none")], ignore_index=True)
    for (source, factor), d in both.groupby(["source", "downsample_factor"]):
        exp = 10 if source == "synthetic" else np.nan
        for (mode, method), g in d.groupby(["psf_mode", "method"]):
            rows.append({"source": source, "factor": factor, "psf_mode": mode,
                         "method": method, "reads": len(g), "line_acc": g.char_acc.mean(),
                         "char_mode_acc": g.char_acc_char.mean(),
                         "line_exact": g.exact.mean(), "char_mode_exact": g.exact_char.mean(),
                         "share_wrong_segment_count":
                             (g.n_segments != exp).mean() if exp == exp else np.nan})
        cl = clean[(clean.source == source) & (clean.downsample_factor == factor)]
        if len(cl):
            rows.append({"source": source, "factor": factor, "psf_mode": "none",
                         "method": "clean", "reads": len(cl),
                         "char_mode_acc": cl.char_acc_char.mean(),
                         "char_mode_exact": cl.exact_char.mean(),
                         "share_wrong_segment_count":
                             (cl.n_segments != exp).mean() if exp == exp else np.nan})
    return pd.DataFrame(rows)


def grid_edges(sel: pd.DataFrame) -> pd.DataFrame:
    """Share of selected parameters that sit on the lowest / highest grid value.

    A choice on the edge means the optimum may lie outside the grid."""
    rows = []
    for (source, mode, method), d in sel.groupby(["source", "psf_mode", "method"]):
        if method == UNSHARP:           # edge on alpha (code = 10 * sigma + alpha)
            d = d.assign(psnr_best=d.psnr_best % 10, acc_best=d.acc_best % 10)
            grid = [0.5, 3.0]
        else:
            grid = GRIDS[method][1]
        for crit in ("psnr_best", "acc_best"):
            v = d[crit].astype(float)
            rows.append({"source": source, "psf_mode": mode, "method": method,
                         "criterion": crit, "cells": len(v),
                         "at_low_edge": float(np.isclose(v, grid[0], rtol=1e-9, atol=0).mean()),
                         "at_high_edge": float(np.isclose(v, grid[-1], rtol=1e-9, atol=0).mean())})
    return pd.DataFrame(rows)


def e9_heatmap(chosen: pd.DataFrame, res: pd.DataFrame) -> pd.DataFrame:
    """E9: x1 test accuracy over smear band x BSNR (motion groups): unrestored,
    and the best method (highest mean accuracy-best accuracy) with the true
    and with the estimated kernel, per source."""
    test = chosen[(chosen.split == "test") & (chosen.selection == "acc_best")
                  & (chosen.downsample_factor == 1) & (chosen.selset == "motion")
                  & chosen.method.isin(METHODS)]
    deg = res[(res.method == "degraded") & (res.split == "test")
              & (res.downsample_factor == 1) & (res.selset == "motion")]
    rows = []
    for source in ("synthetic", "ccpd_base"):
        arms = [("no restoration", "", deg[deg.source == source])]
        for mode in ("oracle", "blind"):
            d = test[(test.source == source) & (test.psf_mode == mode)]
            if d.empty:
                continue
            best = d.groupby("method").char_acc.mean().idxmax()
            label = "true kernel" if mode == "oracle" else "estimated kernel"
            arms.append((label, best, d[d.method == best]))
        for arm, method, d in arms:
            for (band, bsnr), g in d.groupby(["band", "bsnr_db"]):
                rows.append({"source": source, "arm": arm, "method": method, "band": band,
                             "bsnr_db": bsnr, "acc": g.char_acc.mean(),
                             "plates": g.plate_id.nunique()})
    return pd.DataFrame(rows)


def fig_e9(table: pd.DataFrame, figdir: Path, label: str = "") -> Path:
    plt = _plt()
    from matplotlib.colors import LinearSegmentedColormap
    # sequential, one hue (blue ramp 100 -> 700 of the reference palette)
    cmap = LinearSegmentedColormap.from_list(
        "blue_seq", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95",
                     "#0d366b"])
    bands, bsnrs = BANDS[1], [40.0, 30.0, 25.0, 20.0]
    arms = ["no restoration", "true kernel", "estimated kernel"]
    sources = [s for s in ("synthetic", "ccpd_base") if s in set(table.source)]
    fig, axes = plt.subplots(len(sources), 3, figsize=(11, 3.3 * len(sources)),
                             squeeze=False)
    for i, source in enumerate(sources):
        for j, arm in enumerate(arms):
            ax = axes[i, j]
            d = table[(table.source == source) & (table.arm == arm)]
            grid = np.full((len(bsnrs), len(bands)), np.nan)
            for r in d.itertuples():
                if r.band in bands and float(r.bsnr_db) in bsnrs:
                    grid[bsnrs.index(float(r.bsnr_db)), bands.index(r.band)] = r.acc * 100
            ax.imshow(grid, cmap=cmap, vmin=0, vmax=100, aspect="auto")
            for (y, x), v in np.ndenumerate(grid):
                if v == v:
                    ax.text(x, y, f"{v:.0f}", ha="center", va="center", fontsize=8,
                            color="#ffffff" if v >= 62 else INK)
            ax.set_xticks(range(len(bands)), bands, fontsize=8, color=INK_MUTED)
            ax.set_yticks(range(len(bsnrs)), [f"{b:.0f}" for b in bsnrs], fontsize=8,
                          color=INK_MUTED)
            for spine in ax.spines.values():
                spine.set_visible(False)
            method = d.method.iloc[0] if len(d) and d.method.iloc[0] else ""
            title = arm + (f" ({method})" if method else "")
            ax.set_title(f"{source}: {title}", fontsize=9, color=INK)
            if j == 0:
                ax.set_ylabel("BSNR (dB)", fontsize=9, color=INK)
            if i == len(sources) - 1:
                ax.set_xlabel("smear (px)", fontsize=9, color=INK)
    tag = f" [{label}]" if label else ""
    fig.suptitle("E9: character accuracy (%) by smear and noise, x1, motion groups, "
                 f"test plates{tag}", fontsize=10, color=INK)
    fig.tight_layout()
    path = figdir / "e9_blur_noise_heatmap.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def matched_records(res: pd.DataFrame, sel: pd.DataFrame, by: str = "oracle") -> pd.DataFrame:
    """Test records of both arms at the ``by`` arm's accuracy-best parameter.

    ``by="oracle"`` scores the blind arm off its own optimum (upper bound on the
    cost of blind estimation); ``by="blind"`` does the reverse (lower bound)."""
    rest = res[res.method.isin(METHODS) & (res.split == "test")
               & (res.source != "ccpd_blur")
               & ~((res.method == "wiener") & res.is_deployable.astype(str).eq("True"))]
    cell = [c for c in CELL if c != "psf_mode"]
    p = sel[sel.psf_mode == by][cell + ["acc_best"]]
    m = rest.merge(p, on=cell, how="inner")
    return m[np.isclose(m.param_value, m.acc_best, rtol=1e-9, atol=0.0)]


def headlines(chosen: pd.DataFrame, res: pd.DataFrame, sel: pd.DataFrame) -> pd.DataFrame:
    """Q1-Q3 pooled over motion groups, BSNR and factor, per source (test plates).
    Q2 primary = matched parameters; x2 oracle results are approximate."""
    matched_by = {by: matched_records(res, sel, by) for by in ("oracle", "blind")}
    matched_by = {k: v[v.selset == "motion"] for k, v in matched_by.items()}
    test = chosen[(chosen.split == "test") & (chosen.selset == "motion")]
    deg = res[(res.method == "degraded") & (res.split == "test") & (res.selset == "motion")]
    rows = []
    for source in ("synthetic", "ccpd_base"):
        t = test[test.source == source]
        dg = deg[deg.source == source]
        deg_sil = dg.assign(s=dg.outcome_line == "silent").groupby("plate_id").s.mean()
        for method in METHODS:
            def per(mode, selection, col="char_acc"):
                x = t[(t.method == method) & (t.psf_mode == mode) & (t.selection == selection)]
                if col == "silent":
                    return x.assign(s=x.outcome_line == "silent").groupby("plate_id").s.mean()
                return x.groupby("plate_id")[col].mean()
            s_cells = sel[(sel.source == source) & sel.selgroup.isin(["pure_motion", "mixed",
                                                                      "motion"])
                          & (sel.method == method) & (sel.psf_mode == "oracle")]
            q1 = paired_bootstrap_ci(per("oracle", "acc_best"), per("oracle", "psnr_best"))
            q2 = paired_bootstrap_ci(per("oracle", "acc_best"), per("blind", "acc_best"))
            psnr_q1 = paired_bootstrap_ci(per("oracle", "psnr_best", "psnr"),
                                          per("oracle", "acc_best", "psnr"))
            row = {"source": source, "method": method,
                   "oracle_acc_best": per("oracle", "acc_best").mean(),
                   "oracle_psnr_best_acc": per("oracle", "psnr_best").mean(),
                   "blind_acc_best": per("blind", "acc_best").mean(),
                   "deployable_oracle_acc": per("oracle", "deployable").mean(),
                   "Q1_acc_lost": q1[0], "Q1_lo": q1[1], "Q1_hi": q1[2],
                   "Q1_psnr_gained_by_psnr_tuning": psnr_q1[0],
                   "Q1_cells_params_differ": float((s_cells.psnr_best
                                                    != s_cells.acc_best).mean()),
                   "Q2_selected_oracle_minus_blind": q2[0], "Q2_selected_lo": q2[1],
                   "Q2_selected_hi": q2[2],
                   "plates": q1[3]}
            # primary Q2: both arms at the same parameter, chosen by the oracle arm
            # (upper bound) or by the blind arm (lower bound)
            for by, matched in matched_by.items():
                for label, factors in (("", (1, 2)), ("_x1_exact", (1,)),
                                       ("_x2_approx", (2,))):
                    mt = matched[(matched.source == source) & (matched.method == method)
                                 & matched.downsample_factor.isin(factors)]
                    o = mt[mt.psf_mode == "oracle"].groupby("plate_id").char_acc.mean()
                    b = mt[mt.psf_mode == "blind"].groupby("plate_id").char_acc.mean()
                    q = (paired_bootstrap_ci(o, b) if len(o) and len(b)
                         else (np.nan, np.nan, np.nan, 0))
                    name = f"Q2_matched_at_{by}_param{label}"
                    row[name] = q[0]
                    row[f"{name}_lo"], row[f"{name}_hi"] = q[1], q[2]
            for mode in ("oracle", "blind"):
                q3 = paired_bootstrap_ci(per(mode, "acc_best", "silent"), deg_sil)
                row[f"Q3_silent_{mode}"] = per(mode, "acc_best", "silent").mean()
                row[f"Q3_silent_change_{mode}"] = q3[0]
                row[f"Q3_{mode}_lo"], row[f"Q3_{mode}_hi"] = q3[1], q3[2]
            row["Q3_silent_unrestored"] = deg_sil.mean()
            # effort level 1: does this deconvolution method beat unsharp masking?
            u = t[(t.method == UNSHARP) & (t.selection == "acc_best")]
            u_acc = u.groupby("plate_id").char_acc.mean()
            for mode in ("oracle", "blind"):
                q = (paired_bootstrap_ci(per(mode, "acc_best"), u_acc) if len(u_acc)
                     else (np.nan, np.nan, np.nan, 0))
                row[f"{mode}_minus_unsharp"] = q[0]
                row[f"{mode}_minus_unsharp_lo"], row[f"{mode}_minus_unsharp_hi"] = q[1], q[2]
            rows.append(row)
        u = t[(t.method == UNSHARP) & (t.selection == "acc_best")]
        if len(u):
            u_acc = u.groupby("plate_id").char_acc.mean()
            u_sil = u.assign(s=u.outcome_line == "silent").groupby("plate_id").s.mean()
            m, lo, hi = bootstrap_ci(u_acc)
            q3 = paired_bootstrap_ci(u_sil, deg_sil)
            qd = paired_bootstrap_ci(u_acc, dg.groupby("plate_id").char_acc.mean())
            rows.append({"source": source, "method": "unsharp (effort level 1)",
                         "unsharp_acc": m, "unsharp_acc_lo": lo, "unsharp_acc_hi": hi,
                         "unsharp_minus_unrestored": qd[0],
                         "unsharp_minus_unrestored_lo": qd[1],
                         "unsharp_minus_unrestored_hi": qd[2],
                         "Q3_silent_unsharp": u_sil.mean(),
                         "Q3_silent_change_unsharp": q3[0],
                         "Q3_unsharp_lo": q3[1], "Q3_unsharp_hi": q3[2],
                         "Q3_silent_unrestored": deg_sil.mean(), "plates": q3[3]})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--factors", type=int, nargs="+", default=None,
                        help="analyse only these downsample factors (e.g. 1 while x2 waits)")
    parser.add_argument("--analysis-dir", default="analysis",
                        help="output folder name under --out")
    parser.add_argument("--label", default="",
                        help="tag added to figure titles, e.g. 'pre-rerun'")
    args = parser.parse_args()
    out = args.out if args.out.is_absolute() else ROOT / args.out
    adir = out / args.analysis_dir
    figdir = adir / "figures"
    figdir.mkdir(parents=True, exist_ok=True)

    res, clean, errors = load(out)
    if args.factors is not None:
        res = res[res.downsample_factor.isin(args.factors)].copy()
    print(f"{len(res)} records ({res.plate_id.nunique()} plates: "
          f"{res[res.split == 'test'].plate_id.nunique()} test, "
          f"{res[res.split == 'tune'].plate_id.nunique()} tune); {len(errors)} errors")
    if len(errors):
        errors.to_csv(adir / "errors.csv", index=False)

    sel = select_parameters(res)
    sel.to_csv(adir / "selected_parameters.csv", index=False)
    chosen = apply_selection(res, sel)
    real = load_real(out)
    # every PSNR-best / accuracy-best / deployable record (the committed subset)
    chosen.to_csv(adir / "results_selected.csv", index=False)

    tables = {
        "baselines": baseline_table(res, clean),
        "summary": summary_table(chosen, res, clean),
        "psnr_tuning_loss": psnr_tuning_loss(chosen),
        "e4_oracle_blind_matched": oracle_blind_matched(res, sel),
        "e4_oracle_blind_curve": oracle_blind_curve(res),
        "e4_oracle_blind_gap_selected": oracle_blind_gap(chosen),
        "confusion_vs_clean": confusion_vs_clean(chosen, clean),
        "rl_vs_iterations": rl_vs_iterations(res),
        "headlines": headlines(chosen, res, sel),
        "grid_edges": grid_edges(sel),
        "e9_heatmap": e9_heatmap(chosen, res),
    }
    if real is not None:
        choices, real_table = real_blur_tables(real, res)
        tables["real_blur_choices"] = choices
        tables["real_blur"] = real_table
        # the captured plates' records for the chosen parameters join results_selected
        picks = []
        for c in choices.itertuples():
            for name, v in (("transfer_acc_best", c.transfer_acc_best),
                            ("transfer_psnr_best", c.transfer_psnr_best),
                            ("indomain_acc_best", c.indomain_acc_best)):
                picks.append(real[(real.method == c.method)
                                  & np.isclose(real.param_value, v, rtol=1e-9, atol=0)]
                             .assign(selection=name))
        picks.append(real[real.method == "degraded"].assign(selection="unrestored"))
        pd.concat([chosen, *picks], ignore_index=True).to_csv(
            adir / "results_selected.csv", index=False)
    ch = merge_char(chosen, out)
    if ch is not None:
        tables["line_vs_char"] = line_vs_char(chosen, ch, res)
    for name, t in tables.items():
        t.to_csv(adir / f"{name}.csv", index=False)

    s = tables["summary"]
    syn = s[(s.source == "synthetic") & s.group.isin(["pure_motion", "mixed"])
            & (s.psf_mode == "oracle") & (s.selection == "acc_best")]
    best = (syn.groupby("method").acc.mean().idxmax() if len(syn) else "wiener")
    figs = (fig_e1(res, figdir) + [fig_e4(tables["e4_oracle_blind_matched"], figdir)]
            + fig_e6_outcomes(chosen, res, figdir)
            + [fig_e6_reliability(chosen, res, best, figdir),
               fig_rl_iterations(tables["rl_vs_iterations"], figdir),
               fig_e9(tables["e9_heatmap"], figdir, args.label)])
    print("figures:", ", ".join(p.name for p in figs))
    print(f"fallback levels used in selection: {sel.fallback_level.value_counts().to_dict()}")
    pooled = sel[sel.selgroup.isin(POOLED)]
    print(f"selection groups: {sel.selgroup.value_counts().to_dict()} "
          f"({len(pooled)} of {len(sel)} cells pooled: < {MIN_GROUP_PLATES} tuning plates)")
    tuning_plates_per_group(res).rename("tune_plates").to_csv(adir / "selection_groups.csv")
    print(f"bootstrap: {N_RESAMPLES} resamples over plates, seed {SEED}")


if __name__ == "__main__":
    main()
