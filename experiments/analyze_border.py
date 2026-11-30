"""Item 3 analysis: blur estimation from the plate border as a PSF source.

Reads the frozen ``results.csv`` / ``results_real.csv`` (never written) and the
border records of ``run_border_benchmark``; writes only to
``<out>/border/<analysis-dir>/``.  Where the Item 2 L0 outputs exist
(``<out>/l0/kernel_eval.csv``), the L0 kernel similarity is added for the same
images.  Internally the border arm uses the column names of the L0 analysis it
was adapted from; the written tables are renamed to ``border``.

* Selection: the Phase 6 functions of ``analyze_ocr_benchmark`` unchanged; the
  selection cell contains ``psf_mode``, so ``border`` gets its own per-group
  accuracy-best choice on tuning plates, with the same fallback rule.
* ``psf_sources.csv``: test accuracy (accuracy-best) per source x group x
  method for the true kernel, the cepstrum estimate and L0, with paired
  differences (L0 minus cepstrum, true minus L0) and the L0 silent rate against
  the same images unrestored.  Only images that have L0 records count, in
  every arm, so a subset run compares like with like.
* ``kernel_error.csv``: kernel similarity to the true kernel (L0, cepstrum,
  fixed disc R = 2 baseline) per source x group x factor, and per BSNR.
* ``captured_l0.csv``: the captured plates, L0 with transfer (ccpd_base) and
  in-domain (captured tuning) parameter choices, against unrestored and
  against the frozen cepstrum-kernel in-domain choice.

    python -m experiments.analyze_border --out experiments/results/ocr/benchmark_v2 [--pilot]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import analyze_ocr_benchmark as A
from experiments.bootstrap import bootstrap_ci, paired_bootstrap_ci

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("wiener", "cls", "rl")
ARM_COLOURS = {"cepstrum": "#eb6834", "L0": "#1baf7a", "border": "#8a5cd6"}
GROUPS = ("pure_motion", "mixed", "none", "pure_defocus")


def _numeric(d: pd.DataFrame) -> pd.DataFrame:
    for col in ("psnr", "ssim", "char_acc", "line_conf", "param_value", "bsnr_db",
                "restore_ms"):
        if col in d:
            d[col] = pd.to_numeric(d[col], errors="coerce")
    d["exact"] = d["exact"].astype(str) == "True"
    return d


def load_border(out: Path, plates: set[str] | None = None):
    res, clean, _ = A.load(out)
    res = res[res.method.isin(("degraded", *METHODS))]
    l0 = pd.read_csv(out / "border" / "results_border.csv", keep_default_na=False, low_memory=False)
    errors = l0[l0.error.astype(str) != ""]
    l0 = _numeric(l0[l0.error.astype(str) == ""].copy())
    l0["group"] = [A.group_of(int(a), int(b)) for a, b in zip(l0.blur_length, l0.defocus_radius)]
    l0["band"] = pd.cut(l0.blur_length.astype(int), A.BANDS[0], labels=A.BANDS[1]).astype(str)
    l0.loc[l0.blur_length.astype(int) == 0, "band"] = "none"
    l0["selset"] = np.where(l0.group.isin(["pure_motion", "mixed"]), "motion", l0.group)
    selgroup = dict(zip(zip(res.source, res.group), res.selgroup))
    l0["selgroup"] = [selgroup[(s, g)] for s, g in zip(l0.source, l0.group)]
    keys = set(l0.key)
    res = pd.concat([res, l0[[c for c in res.columns if c in l0.columns]]], ignore_index=True)
    if plates is not None:
        res = res[res.plate_id.isin(plates)]
    return res, clean, errors, keys


def _per(x: pd.DataFrame, col: str = "char_acc") -> pd.Series:
    if col == "silent":
        return x.assign(s=x.outcome_line == "silent").groupby("plate_id").s.mean()
    return x.groupby("plate_id")[col].mean()


def psf_sources(chosen: pd.DataFrame, res: pd.DataFrame, keys: set[str]) -> pd.DataFrame:
    t = chosen[(chosen.split == "test") & (chosen.selection == "acc_best")
               & chosen.key.isin(keys) & chosen.source.isin(["synthetic", "ccpd_base"])]
    deg = res[(res.method == "degraded") & (res.split == "test") & res.key.isin(keys)]
    rows = []
    sets = [("motion", ("pure_motion", "mixed"))] + [(g, (g,)) for g in GROUPS]
    for source in ("synthetic", "ccpd_base"):
        for label, groups in sets:
            d = t[(t.source == source) & t.group.isin(groups)]
            dg = deg[(deg.source == source) & deg.group.isin(groups)]
            if d.empty:
                continue
            for method in METHODS:
                m = d[d.method == method]
                arms = {mode: m[m.psf_mode == mode] for mode in ("oracle", "blind", "border")}
                arms["l0"] = arms.pop("border")
                row = {"source": source, "groups": label, "method": method,
                       "plates": arms["l0"].plate_id.nunique(),
                       "unrestored": _per(dg).mean()}
                for mode, x in arms.items():
                    mean, lo, hi = bootstrap_ci(_per(x))
                    row.update({f"{mode}_acc": mean, f"{mode}_lo": lo, f"{mode}_hi": hi,
                                f"{mode}_silent": _per(x, "silent").mean()})
                for name, a, b in (("l0_minus_cepstrum", "l0", "blind"),
                                   ("true_minus_l0", "oracle", "l0")):
                    q = paired_bootstrap_ci(_per(arms[a]), _per(arms[b]))
                    row.update({name: q[0], f"{name}_lo": q[1], f"{name}_hi": q[2]})
                q = paired_bootstrap_ci(_per(arms["l0"], "silent"), _per(dg, "silent"))
                row.update(l0_silent_change=q[0], l0_silent_lo=q[1], l0_silent_hi=q[2],
                           unrestored_silent=_per(dg, "silent").mean())
                q = paired_bootstrap_ci(_per(arms["blind"], "silent"), _per(dg, "silent"))
                row.update(cepstrum_silent_change=q[0], cepstrum_silent_lo=q[1],
                           cepstrum_silent_hi=q[2])
                rows.append(row)
    return pd.DataFrame(rows)


def kernel_error(ev: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    ev = ev[ev.error.astype(str) == ""].copy()
    ev = ev.rename(columns={"sim_l0": "sim_l0_item2"}).rename(
        columns={"sim_border": "sim_l0", "border_ms": "l0_ms"})
    if "sim_l0_item2" not in ev:
        ev["sim_l0_item2"] = np.nan
    ev["sim_disc2"] = ev["sim_l0_item2"]
    for c in ("sim_l0", "sim_cepstrum", "sim_disc2", "bsnr_db", "l0_ms"):
        ev[c] = pd.to_numeric(ev[c], errors="coerce")
    ev["group"] = [A.group_of(int(a), int(b)) for a, b in zip(ev.blur_length, ev.defocus_radius)]
    out = []
    for by in (["source", "group", "downsample_factor"], ["group", "bsnr_db"]):
        rows = []
        for k, d in ev[ev.source.isin(["synthetic", "ccpd_base"])].groupby(by):
            row = dict(zip(by, k if isinstance(k, tuple) else (k,)))
            row["images"] = len(d)
            for c in ("sim_l0", "sim_cepstrum", "sim_disc2"):
                m, lo, hi = bootstrap_ci(d.groupby("plate_id")[c].mean())
                row.update({c: m, f"{c}_lo": lo, f"{c}_hi": hi})
            q = paired_bootstrap_ci(d.groupby("plate_id").sim_l0.mean(),
                                    d.groupby("plate_id").sim_cepstrum.mean())
            row.update(l0_minus_cepstrum=q[0], l0_minus_cepstrum_lo=q[1],
                       l0_minus_cepstrum_hi=q[2], median_l0_ms=d.l0_ms.median())
            rows.append(row)
        out.append(pd.DataFrame(rows))
    return out[0], out[1]


def captured(out: Path, res: pd.DataFrame, plates: set[str] | None) -> pd.DataFrame | None:
    path = out / "border" / "results_border_real.csv"
    if not path.exists():
        return None
    l0 = _numeric(pd.read_csv(path, keep_default_na=False, low_memory=False))
    l0 = l0[l0.error.astype(str) == ""]
    real = A.load_real(out)
    if plates is not None:
        l0 = l0[l0.plate_id.isin(plates)]
        real = real[real.plate_id.isin(plates)]
    deg = real[real.method == "degraded"].drop_duplicates("plate_id").set_index("plate_id")
    deg_acc, deg_sil = deg.char_acc.astype(float), (deg.outcome_line == "silent").astype(float)
    frozen = pd.read_csv(out / "analysis" / "real_blur_choices.csv").set_index("method")
    base = res[(res.source == "ccpd_base") & (res.split == "tune") & (res.psf_mode == "border")
               & (res.downsample_factor == 1) & (res.selset == "motion")]
    tune, test = l0[l0.split == "tune"], l0[l0.split == "test"]
    if tune.empty or test.empty:                 # captured run not (yet) there
        return None
    rows = []
    for method in METHODS:
        b = base[base.method == method]
        picks = {"transfer (ccpd_base)": A._best(b).acc_best if len(b) else np.nan,
                 "in-domain (captured tune)":
                     tune[tune.method == method].groupby("param_value").char_acc.mean().idxmax()}
        cep_value = float(frozen.loc[method, "indomain_acc_best"])
        cep = real[(real.method == method) & (real.split == "test")
                   & np.isclose(real.param_value, cep_value)]
        for label, v in picks.items():
            if v != v:
                continue
            x = test[(test.method == method) & np.isclose(test.param_value, v)]
            acc, sil = _per(x), _per(x, "silent")
            m, lo, hi = bootstrap_ci(acc)
            dm, dlo, dhi, n = paired_bootstrap_ci(acc, deg_acc)
            cm, clo, chi, _ = paired_bootstrap_ci(acc, _per(cep))
            sm, slo, shi, _ = paired_bootstrap_ci(sil, deg_sil)
            rows.append({"method": method, "choice": label, "param": v, "plates": n,
                         "acc": m, "lo": lo, "hi": hi,
                         "unrestored": deg_acc.reindex(acc.index).mean(),
                         "vs_unrestored": dm, "vs_lo": dlo, "vs_hi": dhi,
                         "cepstrum_indomain_param": cep_value,
                         "vs_cepstrum_indomain": cm, "vs_cep_lo": clo, "vs_cep_hi": chi,
                         "silent": sil.mean(), "silent_change": sm, "silent_lo": slo,
                         "silent_hi": shi})
    return pd.DataFrame(rows)


def fig_kernel_error(by_group: pd.DataFrame, figdir: Path) -> Path:
    plt = A._plt()
    d = by_group[by_group.downsample_factor == 1]
    sources = [s for s in ("synthetic", "ccpd_base") if s in set(d.source)]
    fig, axes = plt.subplots(1, len(sources), figsize=(5 * len(sources), 3.2), sharey=True,
                             squeeze=False)
    cols = (("sim_cepstrum", "cepstrum"), ("sim_disc2", "L0"), ("sim_l0", "border"))
    for ax, source in zip(axes[0], sources):
        s = d[d.source == source].set_index("group").reindex(list(GROUPS)).dropna(how="all")
        x = np.arange(len(s))
        for i, (c, label) in enumerate(cols):
            if s[c].isna().all():
                continue
            ax.bar(x + (i - 1) * 0.26, s[c], width=0.24, color=ARM_COLOURS[label], label=label,
                   yerr=[s[c] - s[f"{c}_lo"], s[f"{c}_hi"] - s[c]], ecolor=A.INK_MUTED,
                   capsize=2, edgecolor="white", linewidth=1)
        ax.set_xticks(x, [g.replace("_", " ") for g in s.index], fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.set_title(f"{source}, x1", fontsize=9, color=A.INK)
        A._style(ax)
    axes[0, 0].set_ylabel("similarity to true kernel\n(max NCC over shifts)", fontsize=9)
    axes[0, 0].legend(frameon=False, fontsize=7, loc="lower left")
    fig.suptitle("Item 3: kernel error of the border estimate vs the cepstrum and L0 estimates",
                 fontsize=10)
    fig.tight_layout()
    path = figdir / "border_kernel_similarity.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def model_choice(ev: pd.DataFrame) -> pd.DataFrame:
    """Share of images for which the border fit picks motion / disc / none."""
    ev = ev[ev.error.astype(str) == ""].copy()
    ev["group"] = [("captured" if s == "ccpd_blur_real" else A.group_of(int(a), int(b)))
                   for s, a, b in zip(ev.source, ev.blur_length, ev.defocus_radius)]
    t = pd.crosstab([ev.source, ev.downsample_factor, ev.group], ev.kind, normalize="index")
    t["images"] = ev.groupby(["source", "downsample_factor", "group"]).size()
    return t.reset_index()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    out = args.out if args.out.is_absolute() else ROOT / args.out
    adir = out / "border" / ("analysis_pilot" if args.pilot else "analysis")
    figdir = adir / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    plates = None
    if args.pilot:
        plates = set(pd.read_csv(out / "border" / "pilot_plates.csv").plate_id)
        rp = out / "border" / "pilot_plates_real.csv"
        if rp.exists():
            plates |= set(pd.read_csv(rp).plate_id)

    res, clean, errors, keys = load_border(out, plates)
    print(f"{len(res)} records, {len(errors)} border errors, {len(keys)} images")
    if len(errors):
        errors.to_csv(adir / "border_errors.csv", index=False)
    sel = A.select_parameters(res)
    chosen = A.apply_selection(res, sel)
    ev = pd.read_csv(out / "border" / "kernel_eval.csv", keep_default_na=False)
    if plates is not None:
        ev = ev[ev.plate_id.isin(plates)]
    l0_eval = out / "l0" / "kernel_eval.csv"
    if l0_eval.exists():                  # Item 2 output, same images where both ran
        l0 = pd.read_csv(l0_eval, keep_default_na=False)[["key", "sim_l0"]]
        ev = ev.merge(l0.drop_duplicates("key"), on="key", how="left")
    by_group, by_bsnr = kernel_error(ev[ev.source != "ccpd_blur_real"])
    ren = {"sim_l0": "sim_border", "sim_l0_lo": "sim_border_lo", "sim_l0_hi": "sim_border_hi",
           "sim_disc2": "sim_l0", "sim_disc2_lo": "sim_l0_lo", "sim_disc2_hi": "sim_l0_hi",
           "l0_minus_cepstrum": "border_minus_cepstrum",
           "l0_minus_cepstrum_lo": "border_minus_cepstrum_lo",
           "l0_minus_cepstrum_hi": "border_minus_cepstrum_hi",
           "median_l0_ms": "median_border_ms"}
    psf = psf_sources(chosen, res, keys).rename(columns=lambda c: c.replace("l0", "border"))
    tables = {"selected_parameters_border": sel[sel.psf_mode == "border"],
              "psf_sources": psf,
              "kernel_error": by_group.rename(columns=ren),
              "kernel_error_by_bsnr": by_bsnr.rename(columns=ren),
              "model_choice": model_choice(ev)}
    cap = captured(out, res, plates)
    if cap is not None:
        tables["captured_border"] = cap
    for name, t in tables.items():
        t.to_csv(adir / f"{name}.csv", index=False)
    figs = [fig_kernel_error(by_group, figdir)]
    print("figures:", ", ".join(p.name for p in figs))
    f = lambda v: f"{v:.3f}"
    for name in ("kernel_error", "kernel_error_by_bsnr", "model_choice"):
        print(tables[name].to_string(float_format=f))
    print(psf[["source", "groups", "method", "plates", "unrestored", "oracle_acc", "blind_acc",
               "border_acc", "border_minus_cepstrum", "border_minus_cepstrum_lo",
               "border_minus_cepstrum_hi", "border_silent_change",
               "cepstrum_silent_change"]].to_string(float_format=f))
    if cap is not None:
        print(cap.to_string(float_format=f))


if __name__ == "__main__":
    main()
