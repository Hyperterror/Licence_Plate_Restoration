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
from experiments.run_ocr_benchmark import GRIDS
from license_plate_restoration.scoring import (
    confusion_change,
    confusion_counts,
    expected_calibration_error,
)

ROOT = Path(__file__).resolve().parents[1]
OCR_DIR = ROOT / "experiments" / "results" / "ocr"
BANDS = ([0, 2, 5, 10, 15, 21], ["3-5", "7-11", "13-21", "23-31", "33-43"])
METHODS = ("inverse", "wiener", "cls", "rl")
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

    clean = pd.read_csv(OCR_DIR / "gate_items.csv", keep_default_na=False)
    clean = clean[clean.variant.isin(["selected", "selected (tune)"])].copy()
    clean["exact"] = clean["exact"].astype(str) == "True"
    return res, clean, errors


# --------------------------------------------------------------------------- #
# Selection
# --------------------------------------------------------------------------- #
CELL = ["source", "selset", "method", "psf_mode", "bsnr_db", "downsample_factor", "band"]
FALLBACKS = (CELL, [c for c in CELL if c != "band"],
             [c for c in CELL if c not in ("band", "bsnr_db")],
             ["selset", "method", "psf_mode", "downsample_factor"])   # pools sources


def _best(d: pd.DataFrame) -> pd.Series:
    agg = d.groupby("param_value").agg(psnr=("psnr", "mean"), acc=("char_acc", "mean"))
    agg = agg.reset_index()
    p = agg.sort_values(["psnr", "param_value"], ascending=[False, True]).iloc[0]
    a = agg.sort_values(["acc", "psnr", "param_value"], ascending=[False, False, True]).iloc[0]
    return pd.Series({"psnr_best": p.param_value, "acc_best": a.param_value,
                      "tune_rows": len(d)})


def select_parameters(res: pd.DataFrame) -> pd.DataFrame:
    rest = res[res.method != "degraded"]
    tune = rest[(rest.split == "tune") & (rest.param_name != "")
                & (rest.source != "ccpd_blur")]
    # the deployable Wiener K is an extra value, not part of the swept grid
    tune = tune[~((tune.method == "wiener") & tune.is_deployable.astype(str).eq("True"))]
    tables = {i: tune.groupby(keys).apply(_best, include_groups=False)
              for i, keys in enumerate(FALLBACKS)}
    cells = rest[CELL].drop_duplicates()
    rows = []
    for cell in cells.itertuples(index=False):
        c = cell._asdict()
        # ccpd_blur borrows the ccpd_base blind choice (same fallback chain)
        lookup = {**c, "source": "ccpd_base"} if c["source"] == "ccpd_blur" else c
        for level, keys in enumerate(FALLBACKS):
            k = tuple(lookup[x] for x in keys)
            if k in tables[level].index:
                rows.append({**c, **tables[level].loc[k].to_dict(), "fallback_level": level})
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
    out.append(m[m.is_deployable.astype(str) == "True"].assign(selection="deployable"))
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
            row["gap_recovered"] = (row["acc"] - row["degraded_acc"]) / gap if abs(gap) > 1e-12 else np.nan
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
                         acc_lost_by_psnr_tuning=mean, lo=lo, hi=hi, plates=n))
    return pd.DataFrame(rows)


def oracle_blind_gap(chosen: pd.DataFrame) -> pd.DataFrame:
    """E4: paired oracle minus blind accuracy (acc-best of each mode), by BSNR and group."""
    test = chosen[(chosen.split == "test") & (chosen.selection == "acc_best")
                  & (chosen.source != "ccpd_blur")]
    rows = []
    for k, d in test.groupby(["source", "group", "downsample_factor", "bsnr_db", "method"]):
        o = d[d.psf_mode == "oracle"].groupby("plate_id").char_acc.mean()
        b = d[d.psf_mode == "blind"].groupby("plate_id").char_acc.mean()
        mean, lo, hi, n = paired_bootstrap_ci(o, b)
        rows.append(dict(zip(["source", "group", "downsample_factor", "bsnr_db", "method"], k),
                         oracle_acc=o.mean(), blind_acc=b.mean(), gap=mean, lo=lo, hi=hi,
                         plates=n))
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
    plt = _plt()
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
    fig.suptitle("E4: synthetic, x1, accuracy-best parameter per PSF mode (test)", fontsize=10)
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
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out if args.out.is_absolute() else ROOT / args.out
    adir = out / "analysis"
    figdir = adir / "figures"
    figdir.mkdir(parents=True, exist_ok=True)

    res, clean, errors = load(out)
    print(f"{len(res)} records ({res.plate_id.nunique()} plates: "
          f"{res[res.split == 'test'].plate_id.nunique()} test, "
          f"{res[res.split == 'tune'].plate_id.nunique()} tune); {len(errors)} errors")
    if len(errors):
        errors.to_csv(adir / "errors.csv", index=False)

    sel = select_parameters(res)
    sel.to_csv(adir / "selected_parameters.csv", index=False)
    chosen = apply_selection(res, sel)
    chosen.drop(columns=["pairs"]).to_csv(adir / "chosen_records.csv", index=False)

    tables = {
        "baselines": baseline_table(res, clean),
        "summary": summary_table(chosen, res, clean),
        "psnr_tuning_loss": psnr_tuning_loss(chosen),
        "e4_oracle_blind_gap": oracle_blind_gap(chosen),
        "confusion_vs_clean": confusion_vs_clean(chosen, clean),
    }
    for name, t in tables.items():
        t.to_csv(adir / f"{name}.csv", index=False)

    s = tables["summary"]
    syn = s[(s.source == "synthetic") & s.group.isin(["pure_motion", "mixed"])
            & (s.psf_mode == "oracle") & (s.selection == "acc_best")]
    best = (syn.groupby("method").acc.mean().idxmax() if len(syn) else "wiener")
    figs = (fig_e1(res, figdir) + [fig_e4(tables["e4_oracle_blind_gap"], figdir)]
            + fig_e6_outcomes(chosen, res, figdir)
            + [fig_e6_reliability(chosen, res, best, figdir)])
    print("figures:", ", ".join(p.name for p in figs))
    print(f"fallback levels used in selection: {sel.fallback_level.value_counts().to_dict()}")
    print(f"bootstrap: {N_RESAMPLES} resamples over plates, seed {SEED}")


if __name__ == "__main__":
    main()
