"""Item 1 analysis: TV deconvolution next to the frozen Phase 6 methods.

Reads the frozen ``results.csv`` / ``results_real.csv`` (never written) and the
TV records of ``run_tv_benchmark``; writes only to ``<out>/tv/<analysis-dir>/``.

* Selection, bootstrap and Q1-Q3 use the Phase 6 functions of
  ``analyze_ocr_benchmark`` unchanged.  Selection is per method cell, so
  adding TV rows does not change any Wiener / CLS / RL choice; the script
  checks that its Wiener / CLS / RL headline numbers equal the frozen
  ``analysis/headlines.csv`` (full run only).
* Head-to-head: TV minus Wiener / CLS (paired over plates, accuracy-best,
  test, motion groups) for accuracy and silent rate, per source and kernel arm.
* Ringing (``--ringing``): flat-region RMS error, the RMS difference from the
  clean plate over pixels whose 7 x 7 neighbourhood in the clean plate is flat
  (range < 0.05), at the accuracy-best parameter (x1 test motion rows).  On a
  flat region any deviation is restoration artefact (ringing) or residual
  noise; edges and residual blur are excluded by construction.
* Captured plates: TV with the blind motion estimate (transfer from ccpd_base
  and in-domain choice) and with a disc kernel ((R, parameter) chosen on the
  captured tuning plates), against the unrestored plates and against the
  frozen disc-kernel CLS / Wiener choice.

    python -m experiments.analyze_tv --out experiments/results/ocr/benchmark_v2 --pilot
    python -m experiments.analyze_tv --out experiments/results/ocr/benchmark_v2 --ringing
"""

from __future__ import annotations

import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import analyze_ocr_benchmark as A
from experiments.bootstrap import bootstrap_ci, paired_bootstrap_ci
from license_plate_restoration.tv_deconv import TV_ITERATIONS, TV_LAMBDAS, decode_tv

ROOT = Path(__file__).resolve().parents[1]
COMPARE = ("wiener", "cls", "rl", "tv")
FLAT_WINDOW, FLAT_RANGE = 7, 0.05
TV_COLOUR = "#1baf7a"
ITER_COLOURS = {10: "#9ec5f4", 30: "#3987e5", 100: "#0d366b"}


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def _numeric(d: pd.DataFrame) -> pd.DataFrame:
    for col in ("psnr", "ssim", "char_acc", "line_conf", "param_value", "bsnr_db",
                "restore_ms"):
        if col in d:
            d[col] = pd.to_numeric(d[col], errors="coerce")
    d["exact"] = d["exact"].astype(str) == "True"
    return d


def load_tv(out: Path, plates: set[str] | None = None):
    res, clean, _ = A.load(out)
    res = res[res.method.isin(("degraded", "unsharp", *COMPARE))]
    tv = pd.read_csv(out / "tv" / "results_tv.csv", keep_default_na=False, low_memory=False)
    errors = tv[tv.error.astype(str) != ""]
    tv = _numeric(tv[tv.error.astype(str) == ""].copy())
    tv["group"] = [A.group_of(int(a), int(b)) for a, b in zip(tv.blur_length, tv.defocus_radius)]
    tv["band"] = pd.cut(tv.blur_length.astype(int), A.BANDS[0],
                        labels=A.BANDS[1]).astype(str)
    tv.loc[tv.blur_length.astype(int) == 0, "band"] = "none"
    tv["selset"] = np.where(tv.group.isin(["pure_motion", "mixed"]), "motion", tv.group)
    selgroup = dict(zip(zip(res.source, res.group), res.selgroup))
    tv["selgroup"] = [selgroup[(s, g)] for s, g in zip(tv.source, tv.group)]
    res = pd.concat([res, tv[[c for c in res.columns if c in tv.columns]]], ignore_index=True)
    if plates is not None:
        res = res[res.plate_id.isin(plates)].copy()
    return res, clean, errors


# --------------------------------------------------------------------------- #
# Grid tables
# --------------------------------------------------------------------------- #
def head_to_head(chosen: pd.DataFrame) -> pd.DataFrame:
    """TV minus Wiener / CLS / RL, accuracy-best, test, motion groups, both factors."""
    t = chosen[(chosen.split == "test") & (chosen.selection == "acc_best")
               & (chosen.selset == "motion")]
    rows = []
    for (source, mode), d in t.groupby(["source", "psf_mode"]):
        if source == "ccpd_blur" or mode not in ("oracle", "blind"):
            continue
        tv = d[d.method == "tv"]
        tv_acc = tv.groupby("plate_id").char_acc.mean()
        tv_sil = tv.assign(s=tv.outcome_line == "silent").groupby("plate_id").s.mean()
        for other in ("wiener", "cls", "rl"):
            o = d[d.method == other]
            o_acc = o.groupby("plate_id").char_acc.mean()
            o_sil = o.assign(s=o.outcome_line == "silent").groupby("plate_id").s.mean()
            a = paired_bootstrap_ci(tv_acc, o_acc)
            s = paired_bootstrap_ci(tv_sil, o_sil)
            rows.append({"source": source, "psf_mode": mode, "other": other,
                         "tv_acc": tv_acc.mean(), "other_acc": o_acc.mean(),
                         "acc_diff": a[0], "acc_lo": a[1], "acc_hi": a[2],
                         "tv_silent": tv_sil.mean(), "other_silent": o_sil.mean(),
                         "silent_diff": s[0], "silent_lo": s[1], "silent_hi": s[2],
                         "plates": a[3]})
    return pd.DataFrame(rows)


def tv_choices(sel: pd.DataFrame) -> pd.DataFrame:
    """How often each lambda / iteration count is chosen (accuracy-best)."""
    s = sel[(sel.method == "tv") & sel.acc_best.notna()].copy()
    s["lambda"], s["iterations"] = zip(*[decode_tv(v) for v in s.acc_best])
    return (s.groupby(["source", "psf_mode", "lambda", "iterations"]).size()
            .rename("cells").reset_index())


def check_frozen(head: pd.DataFrame, out: Path) -> pd.DataFrame:
    """Wiener / CLS / RL headline numbers recomputed here vs the frozen file."""
    frozen = pd.read_csv(out / "analysis" / "headlines.csv")
    cols = ["oracle_acc_best", "blind_acc_best", "Q1_acc_lost",
            "Q2_matched_at_oracle_param", "Q3_silent_change_oracle"]
    a = head[head.method.isin(["wiener", "cls", "rl"])].set_index(["source", "method"])[cols]
    b = frozen[frozen.method.isin(["wiener", "cls", "rl"])].set_index(
        ["source", "method"])[cols]
    return (a - b.reindex(a.index)).abs().max().rename("max_abs_diff").reset_index()


# --------------------------------------------------------------------------- #
# Ringing (flat-region error)
# --------------------------------------------------------------------------- #
def flat_mask(clean: np.ndarray, margin: int) -> np.ndarray:
    win = np.lib.stride_tricks.sliding_window_view(
        np.pad(clean, FLAT_WINDOW // 2, mode="edge"), (FLAT_WINDOW, FLAT_WINDOW))
    flat = (win.max(axis=(2, 3)) - win.min(axis=(2, 3))) < FLAT_RANGE
    inner = np.zeros_like(flat)
    inner[margin:-margin, margin:-margin] = True
    return flat & inner


def _ring_job(job: dict) -> list[dict]:
    from experiments import run_ocr_benchmark as B
    from experiments.kernels import oracle_psf
    from license_plate_restoration.degradation import downsample
    from license_plate_restoration.psf_estimation import estimate_motion_psf
    from license_plate_restoration.tv_deconv import tv_filter

    if B._ARCHIVE is None:
        B._init()
    image = B._ARCHIVE[f"{job['key']}_img"]
    idx = int(job["plate_id"].rsplit("_", 1)[1])
    clean = B._CLEAN[job["source"]][idx]
    if int(job["downsample_factor"]) > 1:
        clean = downsample(clean, int(job["downsample_factor"]))
    mask = flat_mask(clean, 12)
    if mask.sum() < 50:
        return []
    est = estimate_motion_psf(image)
    psfs = {"oracle": oracle_psf(job, B._ARCHIVE, "stored"), "blind": est.psf}
    out = [{"key": job["key"], "plate_id": job["plate_id"], "source": job["source"],
            "psf_mode": "none", "method": "degraded", "band": job["band"],
            "flat_rms": float(np.sqrt(((image - clean)[mask] ** 2).mean()))}]
    for mode, method, value in job["picks"]:
        if method == "tv":
            lam, k = decode_tv(value)
            img = tv_filter(image, psfs[mode], lam, k)
        else:
            img = B._restore(method, image, psfs[mode], value)
        out.append({"key": job["key"], "plate_id": job["plate_id"], "source": job["source"],
                    "psf_mode": mode, "method": method, "band": job["band"],
                    "flat_rms": float(np.sqrt(((img - clean)[mask] ** 2).mean()))})
    return out


def ringing(chosen: pd.DataFrame, workers: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    t = chosen[(chosen.split == "test") & (chosen.selection == "acc_best")
               & (chosen.selset == "motion") & (chosen.downsample_factor == 1)
               & chosen.method.isin(["wiener", "cls", "tv"])
               & chosen.source.isin(["synthetic", "ccpd_base"])]
    jobs = []
    for key, d in t.groupby("key"):
        r = d.iloc[0]
        jobs.append({"key": key, "plate_id": r.plate_id, "source": r.source,
                     "downsample_factor": 1, "blur_length": r.blur_length, "angle": r.angle,
                     "defocus_radius": r.defocus_radius, "band": r.band,
                     "picks": [(m, me, float(v)) for m, me, v in
                               zip(d.psf_mode, d.method, d.param_value)]})
    with Pool(workers) as pool:
        recs = [x for chunk in pool.imap_unordered(_ring_job, jobs, chunksize=8) for x in chunk]
    per = pd.DataFrame(recs)
    rows = []
    for source, d in per.groupby("source"):
        deg = d[d.method == "degraded"].groupby("plate_id").flat_rms.mean()
        for mode in ("oracle", "blind"):
            x = d[d.psf_mode == mode]
            tv = x[x.method == "tv"].groupby("plate_id").flat_rms.mean()
            for method in ("wiener", "cls", "tv"):
                m = x[x.method == method].groupby("plate_id").flat_rms.mean()
                mean, lo, hi = bootstrap_ci(m)
                row = {"source": source, "psf_mode": mode, "method": method,
                       "flat_rms": mean, "lo": lo, "hi": hi,
                       "unrestored_flat_rms": deg.reindex(m.index).mean(), "plates": len(m)}
                if method != "tv":
                    dm, dlo, dhi, _ = paired_bootstrap_ci(tv, m)
                    row.update(tv_minus_this=dm, tv_minus_lo=dlo, tv_minus_hi=dhi)
                rows.append(row)
    return per, pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Captured plates
# --------------------------------------------------------------------------- #
def captured(out: Path, res: pd.DataFrame, plates: set[str] | None = None) -> dict:
    path = out / "tv" / "results_tv_real.csv"
    if not path.exists():
        return {}
    tv = _numeric(pd.read_csv(path, keep_default_na=False, low_memory=False))
    tv = tv[tv.error.astype(str) == ""]
    real = A.load_real(out)
    deg = real[real.method == "degraded"].drop_duplicates("plate_id").set_index("plate_id")
    if plates is not None:
        tv = tv[tv.plate_id.isin(plates)]
    tune, test = tv[tv.split == "tune"], tv[tv.split == "test"]
    deg_acc = deg.char_acc.astype(float)
    deg_sil = (deg.outcome_line == "silent").astype(float)

    def report(label: str, x: pd.DataFrame, choice: str) -> dict:
        acc = x.groupby("plate_id").char_acc.mean()
        sil = x.assign(s=x.outcome_line == "silent").groupby("plate_id").s.mean()
        m, lo, hi = bootstrap_ci(acc)
        dm, dlo, dhi, n = paired_bootstrap_ci(acc, deg_acc)
        sm, slo, shi, _ = paired_bootstrap_ci(sil, deg_sil)
        return {"arm": label, "choice": choice, "plates": n, "acc": m, "lo": lo, "hi": hi,
                "unrestored": deg_acc.reindex(acc.index).mean(), "vs_unrestored": dm,
                "vs_lo": dlo, "vs_hi": dhi, "silent": sil.mean(),
                "silent_unrestored": deg_sil.reindex(sil.index).mean(),
                "silent_change": sm, "silent_lo": slo, "silent_hi": shi,
                "median_restore_ms": x.restore_ms.median()}

    rows = []
    # blind motion estimate: transfer (ccpd_base blind x1 motion tuning) and in-domain
    base = res[(res.source == "ccpd_base") & (res.split == "tune") & (res.psf_mode == "blind")
               & (res.downsample_factor == 1) & (res.selset == "motion") & (res.method == "tv")]
    blind_t, blind_x = tune[tune.psf_mode == "blind"], test[test.psf_mode == "blind"]
    picks = {"transfer (ccpd_base)": A._best(base).acc_best if len(base) else np.nan,
             "in-domain (captured tune)":
                 blind_t.groupby("param_value").char_acc.mean().idxmax()}
    for label, code in picks.items():
        if code == code:
            lam, k = decode_tv(code)
            x = blind_x[np.isclose(blind_x.param_value, code)]
            rows.append(report(f"motion estimate, {label}", x, f"lambda={lam:g}, k={k}"))
    # disc kernel: (R, parameter) on the captured tuning plates
    disk_t = tune[tune.psf_mode.str.startswith("disk")]
    t = disk_t.groupby(["psf_mode", "param_value"]).char_acc.mean()
    (mode, code), tune_acc = t.idxmax(), float(t.max())
    lam, k = decode_tv(code)
    x = test[(test.psf_mode == mode) & np.isclose(test.param_value, code)]
    r = report("disc kernel (captured tune)", x, f"R={mode[4:]}, lambda={lam:g}, k={k}")
    r["tune_acc"] = tune_acc
    # against the frozen disc-kernel CLS / Wiener choice (real_disk/disk_check.csv)
    frozen = pd.read_csv(out / "real_disk" / "disk_results.csv", keep_default_na=False)
    frozen = frozen[frozen.error == ""]
    frozen["char_acc"] = pd.to_numeric(frozen.char_acc)
    check = pd.read_csv(out / "real_disk" / "disk_check.csv")
    tv_acc = x.groupby("plate_id").char_acc.mean()
    for c in check.itertuples():
        f = frozen[(frozen.method == c.method) & np.isclose(frozen.radius.astype(float), c.radius)
                   & np.isclose(frozen.param_value.astype(float), c.param)
                   & (frozen.split == "test")]
        dm, dlo, dhi, _ = paired_bootstrap_ci(tv_acc, f.set_index("plate_id").char_acc)
        r[f"tv_minus_{c.method}_disk"] = dm
        r[f"tv_minus_{c.method}_lo"], r[f"tv_minus_{c.method}_hi"] = dlo, dhi
    rows.append(r)
    by_r = (disk_t.groupby(["psf_mode", "param_value"]).char_acc.mean()
            .groupby(level=0).max().rename("tune_acc").reset_index())
    by_r["radius"] = by_r.psf_mode.str[4:].astype(float)
    return {"captured_tv": pd.DataFrame(rows),
            "captured_tv_disk_by_radius": by_r[["radius", "tune_acc"]].sort_values("radius")}


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def fig_tv_lambda(res: pd.DataFrame, figdir: Path) -> Path:
    """Accuracy vs lambda per iteration count, true / estimated kernel, synthetic x1
    motion test plates, per smear band."""
    plt = A._plt()
    d = res[(res.method == "tv") & (res.split == "test") & (res.source == "synthetic")
            & (res.downsample_factor == 1) & (res.selset == "motion")].copy()
    d["lam"], d["iters"] = zip(*[decode_tv(v) for v in d.param_value])
    bands = [b for b in A.BANDS[1] if b in set(d.band)]
    fig, axes = plt.subplots(2, len(bands), figsize=(2.6 * len(bands) + 1, 4.8),
                             sharex=True, sharey=True, squeeze=False)
    for i, mode in enumerate(("oracle", "blind")):
        for j, band in enumerate(bands):
            ax = axes[i, j]
            for k in TV_ITERATIONS:
                s = d[(d.band == band) & (d.psf_mode == mode) & (d.iters == k)].groupby(
                    "lam").char_acc.mean()
                ax.plot(s.index, s * 100, color=ITER_COLOURS[k], linewidth=2, marker="o",
                        markersize=4, label=f"{k} iterations")
            ax.set_xscale("log")
            ax.set_ylim(0, 102)
            A._style(ax)
            if i == 0:
                ax.set_title(f"smear {band} px", fontsize=9, color=A.INK)
            else:
                ax.set_xlabel("lambda", fontsize=9, color=A.INK)
        axes[i, 0].set_ylabel(("true" if mode == "oracle" else "estimated")
                              + " kernel\naccuracy (%)", fontsize=9, color=A.INK)
    axes[0, 0].legend(frameon=False, fontsize=7)
    fig.suptitle("TV deconvolution: accuracy vs lambda, synthetic motion x1, test plates",
                 fontsize=10)
    fig.tight_layout()
    path = figdir / "tv_accuracy_vs_lambda_synthetic_x1.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def fig_ringing_example(chosen: pd.DataFrame, figdir: Path) -> Path | None:
    """One synthetic test plate (long smear, 30 dB, true kernel): unrestored and
    Wiener / CLS / TV at their accuracy-best parameters."""
    from experiments import run_ocr_benchmark as B
    from experiments.kernels import oracle_psf
    from license_plate_restoration.tv_deconv import tv_filter

    t = chosen[(chosen.split == "test") & (chosen.selection == "acc_best")
               & (chosen.source == "synthetic") & (chosen.downsample_factor == 1)
               & (chosen.group == "pure_motion") & (chosen.psf_mode == "oracle")
               & (chosen.bsnr_db == 30) & (chosen.band == "23-31")
               & chosen.method.isin(["wiener", "cls", "tv"])]
    if t.empty:
        return None
    key = sorted(t.key.unique())[0]
    d = t[t.key == key].set_index("method")
    B._init()
    image = B._ARCHIVE[f"{key}_img"]
    r = d.iloc[0]
    psf = oracle_psf(r.to_dict(), B._ARCHIVE, "stored")
    panels = [("unrestored", image, None)]
    for method in ("wiener", "cls", "tv"):
        v = float(d.loc[method, "param_value"])
        if method == "tv":
            lam, k = decode_tv(v)
            img, label = tv_filter(image, psf, lam, k), f"TV (lambda={lam:g}, k={k})"
        else:
            img = B._restore(method, image, psf, v)
            label = f"{method} ({A.GRIDS[method][0]}={v:g})"
        panels.append((label, img, d.loc[method]))
    plt = A._plt()
    fig, axes = plt.subplots(len(panels), 1, figsize=(5.2, 1.9 * len(panels)))
    for ax, (label, img, rec) in zip(axes, panels):
        ax.imshow(img, cmap="gray", vmin=0, vmax=1)
        extra = "" if rec is None else (f": read '{rec.pred_line}', "
                                        f"acc {rec.char_acc * 100:.0f}%, c={rec.line_conf:.0f}")
        ax.set_title(label + extra, fontsize=8, color=A.INK)
        ax.axis("off")
    fig.suptitle(f"{key} (true '{r.true_text}'), smear {r.band} px, 30 dB, true kernel",
                 fontsize=8)
    fig.tight_layout()
    path = figdir / "tv_ringing_example.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true", help="pilot plates only")
    parser.add_argument("--ringing", action="store_true")
    parser.add_argument("--workers", type=int, default=20)
    args = parser.parse_args()
    out = args.out if args.out.is_absolute() else ROOT / args.out
    adir = out / "tv" / ("analysis_pilot" if args.pilot else "analysis")
    figdir = adir / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    plates = (set(pd.read_csv(out / "tv" / "pilot_plates.csv").plate_id)
              | set(pd.read_csv(out / "tv" / "pilot_plates_real.csv").plate_id)
              if args.pilot else None)

    res, clean, errors = load_tv(out, plates)
    print(f"{len(res)} records, {len(errors)} TV errors, "
          f"{res[res.method == 'tv'].plate_id.nunique()} plates with TV")
    if len(errors):
        errors.to_csv(adir / "tv_errors.csv", index=False)
    A.METHODS = COMPARE                     # Q1-Q3 helpers iterate over A.METHODS
    sel = A.select_parameters(res)
    chosen = A.apply_selection(res, sel)
    head = A.headlines(chosen, res, sel)
    tables = {"selected_parameters_tv": sel[sel.method == "tv"],
              "headlines_tv": head,
              "head_to_head": head_to_head(chosen),
              "psnr_tuning_loss_tv": A.psnr_tuning_loss(chosen).query("method == 'tv'"),
              "summary_tv": A.summary_table(chosen, res, clean).query("method == 'tv'"),
              "tv_choices": tv_choices(sel),
              "e9_heatmap_with_tv": A.e9_heatmap(chosen, res)}
    if not args.pilot:
        tables["frozen_check"] = check_frozen(head, out)
        print(tables["frozen_check"].to_string())
    tables.update(captured(out, res, plates))
    if args.ringing:
        per, ring = ringing(chosen, args.workers)
        per.to_csv(adir / "ringing_per_image.csv", index=False)
        tables["ringing"] = ring
    for name, t in tables.items():
        t.to_csv(adir / f"{name}.csv", index=False)
    outcomes = []
    for p in A.fig_e6_outcomes(chosen, res, figdir):     # with TV; renamed so they are not
        q = p.with_name(p.name.replace("e6_outcomes", "tv_outcomes"))   # taken for frozen ones
        p.replace(q)
        outcomes.append(q)
    figs = [fig_tv_lambda(res, figdir), *outcomes, fig_ringing_example(chosen, figdir)]
    print("figures:", ", ".join(p.name for p in figs if p is not None))
    tv_sel = chosen[(chosen.method == "tv") & (chosen.split == "test")
                    & (chosen.selection == "acc_best")]
    print("TV median restore ms at the selected parameter:",
          tv_sel.groupby("downsample_factor").restore_ms.median().to_dict())
    cols = ["source", "method", "oracle_acc_best", "blind_acc_best", "Q1_acc_lost",
            "Q2_matched_at_oracle_param", "Q2_matched_at_blind_param",
            "Q3_silent_change_oracle", "Q3_silent_change_blind"]
    print(head[[c for c in cols if c in head]].to_string(float_format=lambda v: f"{v:.3f}"))
    print(tables["head_to_head"].to_string(float_format=lambda v: f"{v:.3f}"))
    for name in ("captured_tv", "captured_tv_disk_by_radius"):
        if name in tables:
            print(tables[name].to_string(float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
