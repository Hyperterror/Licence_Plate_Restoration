"""Item 2 analysis: L0 text deblurring as a third PSF source.

Reads the frozen ``results.csv`` / ``results_real.csv`` (never written) and the
L0 records of ``run_l0_benchmark``; writes only to ``<out>/l0/<analysis-dir>/``.

* Selection: the Phase 6 functions of ``analyze_ocr_benchmark`` unchanged; the
  selection cell contains ``psf_mode``, so ``l0`` gets its own per-group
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

    python -m experiments.analyze_l0 --out experiments/results/ocr/benchmark_v2 [--pilot]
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
ARM_COLOURS = {"true kernel": "#2a78d6", "cepstrum": "#eb6834", "L0": "#1baf7a",
               "disc R=2 (baseline)": "#8a8984"}
GROUPS = ("pure_motion", "mixed", "none", "pure_defocus")


def _numeric(d: pd.DataFrame) -> pd.DataFrame:
    for col in ("psnr", "ssim", "char_acc", "line_conf", "param_value", "bsnr_db",
                "restore_ms"):
        if col in d:
            d[col] = pd.to_numeric(d[col], errors="coerce")
    d["exact"] = d["exact"].astype(str) == "True"
    return d


def load_l0(out: Path, plates: set[str] | None = None):
    res, clean, _ = A.load(out)
    res = res[res.method.isin(("degraded", *METHODS))]
    l0 = pd.read_csv(out / "l0" / "results_l0.csv", keep_default_na=False, low_memory=False)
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
                arms = {mode: m[m.psf_mode == mode] for mode in ("oracle", "blind", "l0")}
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
    path = out / "l0" / "results_l0_real.csv"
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
    base = res[(res.source == "ccpd_base") & (res.split == "tune") & (res.psf_mode == "l0")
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


def kernel_shape_stats(out: Path) -> pd.DataFrame:
    """How line-like the L0 kernels of the captured plates are: the ratio of the
    second-moment eigenvalues (1 = isotropic blob, large = a straight line), and
    the same for the grid's true kernels per group, for reference."""
    kdir = out / "l0" / "kernels"
    rows = []
    for p in sorted(kdir.glob("*.npy")):
        k = np.load(p)
        r, c = np.mgrid[:k.shape[0], :k.shape[1]]
        m = k.sum()
        cr, cc = (k * r).sum() / m, (k * c).sum() / m
        cov = np.array([[(k * (r - cr) ** 2).sum(), (k * (r - cr) * (c - cc)).sum()],
                        [(k * (r - cr) * (c - cc)).sum(), (k * (c - cc) ** 2).sum()]]) / m
        ev = np.sort(np.linalg.eigvalsh(cov))
        rows.append({"key": p.stem, "support": int((k > 0).sum()),
                     "spread_px": float(np.sqrt(ev.sum())),
                     "anisotropy": float(ev[1] / max(ev[0], 1e-9))})
    return pd.DataFrame(rows)


def stray_mass(out: Path, ev: pd.DataFrame) -> pd.DataFrame:
    """Share of the L0 kernel's mass outside the true kernel's support (dilated by
    1 px), after aligning the two at their best cross-correlation shift.  The
    similarity score is energy-weighted and hardly sees a faint, wide tail; a
    deconvolution with that tail amplifies noise and texture."""
    from experiments import run_ocr_benchmark as B
    from experiments.kernels import oracle_psf

    archive = np.load(B.DEGRADED / "degraded.npz")
    rows = []
    for r in ev[ev.source.isin(["synthetic", "ccpd_base"])].to_dict("records"):
        k = np.load(out / "l0" / "kernels" / f"{r['key']}.npy")
        t = oracle_psf(r, archive, "stored")
        n = (k.shape[0] + t.shape[0], k.shape[1] + t.shape[1])
        c = np.real(np.fft.ifft2(np.fft.fft2(k, s=n) * np.conj(np.fft.fft2(t, s=n))))
        dr, dc = np.unravel_index(np.argmax(c), c.shape)
        sup = np.zeros(n)
        sup[:t.shape[0], :t.shape[1]] = t > 0
        sup = np.roll(sup, (dr, dc), axis=(0, 1))
        dil = sup.copy()
        for sh in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            dil = np.maximum(dil, np.roll(sup, sh, axis=(0, 1)))
        kk = np.zeros(n)
        kk[:k.shape[0], :k.shape[1]] = k
        rows.append({"plate_id": r["plate_id"], "source": r["source"],
                     "group": A.group_of(int(r["blur_length"]), int(r["defocus_radius"])),
                     "downsample_factor": r["downsample_factor"],
                     "stray": float(kk[dil == 0].sum())})
    d = pd.DataFrame(rows)
    out_rows = []
    for k, x in d.groupby(["source", "group", "downsample_factor"]):
        m, lo, hi = bootstrap_ci(x.groupby("plate_id").stray.mean())
        out_rows.append(dict(zip(["source", "group", "downsample_factor"], k), images=len(x),
                             stray_mean=m, stray_lo=lo, stray_hi=hi,
                             stray_median=float(x.stray.median())))
    return pd.DataFrame(out_rows)


def fig_kernel_error(by_group: pd.DataFrame, figdir: Path) -> Path:
    plt = A._plt()
    d = by_group[by_group.downsample_factor == 1]
    sources = [s for s in ("synthetic", "ccpd_base") if s in set(d.source)]
    fig, axes = plt.subplots(1, len(sources), figsize=(5 * len(sources), 3.2), sharey=True,
                             squeeze=False)
    cols = (("sim_disc2", "disc R=2 (baseline)"), ("sim_cepstrum", "cepstrum"), ("sim_l0", "L0"))
    for ax, source in zip(axes[0], sources):
        s = d[d.source == source].set_index("group").reindex(list(GROUPS)).dropna(how="all")
        x = np.arange(len(s))
        for i, (c, label) in enumerate(cols):
            ax.bar(x + (i - 1) * 0.26, s[c], width=0.24, color=ARM_COLOURS[label], label=label,
                   yerr=[s[c] - s[f"{c}_lo"], s[f"{c}_hi"] - s[c]], ecolor=A.INK_MUTED,
                   capsize=2, edgecolor="white", linewidth=1)
        ax.set_xticks(x, [g.replace("_", " ") for g in s.index], fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.set_title(f"{source}, x1", fontsize=9, color=A.INK)
        A._style(ax)
    axes[0, 0].set_ylabel("similarity to true kernel\n(max NCC over shifts)", fontsize=9)
    axes[0, 0].legend(frameon=False, fontsize=7, loc="lower left")
    fig.suptitle("Item 2: kernel error of the L0 estimate vs the cepstrum estimate", fontsize=10)
    fig.tight_layout()
    path = figdir / "l0_kernel_similarity.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def fig_kernels(out: Path, ev: pd.DataFrame, figdir: Path) -> Path:
    """True / cepstrum / L0 kernels for one test image per group (x1, 30 dB), and
    L0 kernels of six captured test plates."""
    from experiments import run_ocr_benchmark as B
    from experiments.kernels import oracle_psf
    from license_plate_restoration.psf_estimation import estimate_motion_psf

    plt = A._plt()
    B._init()
    picks = []
    e = ev[(ev.split == "test") & (pd.to_numeric(ev.downsample_factor) == 1)
           & (pd.to_numeric(ev.bsnr_db) == 30) & (ev.source == "synthetic")]
    e = e.assign(group=[A.group_of(int(a), int(b)) for a, b in zip(e.blur_length,
                                                                  e.defocus_radius)])
    for g in GROUPS:
        x = e[e.group == g].sort_values("key")
        if len(x):
            picks.append(x.iloc[len(x) // 2])
    real = sorted((out / "l0" / "kernels").glob("ccpd_blur_*_real.npy"))[:6]
    n_rows = len(picks) + (1 if real else 0)
    fig, axes = plt.subplots(n_rows, 6 if real else 3, figsize=(10, 1.9 * n_rows),
                             squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for i, r in enumerate(picks):
        img = B._ARCHIVE[f"{r.key}_img"]
        ks = [("true", oracle_psf(r.to_dict(), B._ARCHIVE, "stored")),
              ("cepstrum", estimate_motion_psf(img).psf),
              ("L0", np.load(out / "l0" / "kernels" / f"{r.key}.npy"))]
        for j, (name, k) in enumerate(ks):
            axes[i, j].imshow(k, cmap="gray_r")
            axes[i, j].set_title(f"{r.group.replace('_', ' ')}: {name}", fontsize=7)
    for j, p in enumerate(real):
        axes[-1, j].imshow(np.load(p), cmap="gray_r")
        axes[-1, j].set_title(f"captured {p.stem.split('_')[2]}: L0", fontsize=7)
    fig.suptitle("Kernels: synthetic test images (x1, 30 dB) and captured plates", fontsize=9)
    fig.tight_layout()
    path = figdir / "l0_kernels_examples.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--stray-only", action="store_true",
                        help="only the stray-kernel-mass table (kernel_stray_mass.csv)")
    args = parser.parse_args()
    out = args.out if args.out.is_absolute() else ROOT / args.out
    adir = out / "l0" / ("analysis_pilot" if args.pilot else "analysis")
    figdir = adir / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    plates = None
    if args.pilot:
        plates = set(pd.read_csv(out / "l0" / "pilot_plates.csv").plate_id)
        rp = out / "l0" / "pilot_plates_real.csv"
        if rp.exists():
            plates |= set(pd.read_csv(rp).plate_id)

    if args.stray_only:
        ev = pd.read_csv(out / "l0" / "kernel_eval.csv", keep_default_na=False)
        t = stray_mass(out, ev)
        t.to_csv(adir / "kernel_stray_mass.csv", index=False)
        print(t.to_string(float_format=lambda v: f"{v:.3f}"))
        return
    res, clean, errors, keys = load_l0(out, plates)
    print(f"{len(res)} records, {len(errors)} L0 errors, {len(keys)} images with L0 kernels")
    if len(errors):
        errors.to_csv(adir / "l0_errors.csv", index=False)
    sel = A.select_parameters(res)
    chosen = A.apply_selection(res, sel)
    ev = pd.read_csv(out / "l0" / "kernel_eval.csv", keep_default_na=False)
    if plates is not None:
        ev = ev[ev.plate_id.isin(plates)]
    by_group, by_bsnr = kernel_error(ev)
    tables = {"selected_parameters_l0": sel[sel.psf_mode == "l0"],
              "psf_sources": psf_sources(chosen, res, keys),
              "kernel_error": by_group, "kernel_error_by_bsnr": by_bsnr}
    cap = captured(out, res, plates)
    if cap is not None:
        tables["captured_l0"] = cap
        shapes = kernel_shape_stats(out)
        shapes["kind"] = np.where(shapes.key.str.endswith("_real"), "captured", "grid")
        tables["kernel_shapes"] = shapes
    for name, t in tables.items():
        t.to_csv(adir / f"{name}.csv", index=False)
    figs = [fig_kernel_error(by_group, figdir), fig_kernels(out, ev, figdir)]
    print("figures:", ", ".join(p.name for p in figs))
    f = lambda v: f"{v:.3f}"
    print(by_group.to_string(float_format=f))
    print(by_bsnr.to_string(float_format=f))
    ps = tables["psf_sources"]
    print(ps[["source", "groups", "method", "plates", "unrestored", "oracle_acc", "blind_acc",
              "l0_acc", "l0_minus_cepstrum", "l0_minus_cepstrum_lo", "l0_minus_cepstrum_hi",
              "l0_silent_change", "cepstrum_silent_change"]].to_string(float_format=f))
    if cap is not None:
        print(cap.to_string(float_format=f))


if __name__ == "__main__":
    main()
