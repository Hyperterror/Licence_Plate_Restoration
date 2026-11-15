"""Step 3 evaluation: blind motion-PSF estimation over the degraded grid.

For every row of ``degraded.csv`` the estimator sees only the degraded image.
Truth comes from the CSV, converted to the image's own resolution:

* half-length  ``L_true = blur_length / downsample_factor``
* smear (px)   ``S_true = (2 * blur_length + 1) / downsample_factor``

(never rebuilt into a kernel -- the stored PSF stays the reference for
restoration; here only the scalar parameters are compared).

Primary success rule (agreed): ``|L_hat - L_true| <= 1`` **and** angle error
<= 3 degrees (mod 180).  Absolute smear error ``|S_hat - S_true|`` in px is
reported alongside everywhere.

Groups (per plate, disjoint): pure motion (L>0, R=0), mixed (L>0, R>0),
pure defocus (L=0, R>0; angle undefined, not scored), none (L=0, R=0).
``ccpd_blur`` rows are reported separately: their true blur includes an
unknown real camera blur, so the CSV parameters are not the full truth.

Usage::

    python -m experiments.run_psf_estimation_eval [--limit N] [--workers W]

Writes ``experiments/results/psf/psf_eval.csv``, ``summary_*.csv`` and
figures under ``experiments/results/psf/figures/``.
"""

from __future__ import annotations

import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from license_plate_restoration.psf_estimation import angle_error, estimate_motion_psf

ROOT = Path(__file__).resolve().parents[1]
DEGRADED = ROOT / "license_plate_restoration" / "data" / "degraded"
OUT = ROOT / "experiments" / "results" / "psf"

GROUP_ORDER = ("pure_motion", "mixed", "pure_defocus", "none")
ANGLE_BINS = ("near-horizontal", "diagonal", "near-vertical")
SERIES_COLOURS = ("#2a78d6", "#eb6834", "#1baf7a")   # validated categorical slots 1-3
INK, INK_MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

_ARCHIVE = None


def blur_group(length: int, radius: int) -> str:
    if length > 0 and radius == 0:
        return "pure_motion"
    if length > 0:
        return "mixed"
    if radius > 0:
        return "pure_defocus"
    return "none"


def angle_bin(angle: float) -> str:
    """Bin the true blur direction by its distance from horizontal."""
    off = min(angle % 180.0, 180.0 - angle % 180.0)       # 0 = horizontal, 90 = vertical
    if off < 30.0:
        return "near-horizontal"
    if off < 60.0:
        return "diagonal"
    return "near-vertical"


def _init_worker(npz_path: str) -> None:
    global _ARCHIVE
    _ARCHIVE = np.load(npz_path)


def _estimate_row(row: dict) -> dict:
    image = _ARCHIVE[f"{row['key']}_img"]
    start = time.perf_counter()
    est = estimate_motion_psf(image)
    runtime = (time.perf_counter() - start) * 1000.0
    return {"key": row["key"], "est_half_length": est.half_length,
            "est_smear_px": est.smear_length, "est_dip_lag": est.dip_lag,
            "est_angle": est.angle, "confidence": est.confidence,
            "dip_depth": est.dip_depth,
            "runtime_ms": runtime}


def evaluate(log: pd.DataFrame, workers: int) -> pd.DataFrame:
    with Pool(workers, initializer=_init_worker,
              initargs=(str(DEGRADED / "degraded.npz"),)) as pool:
        estimates = pool.map(_estimate_row, log.to_dict("records"), chunksize=8)
    res = log.merge(pd.DataFrame(estimates), on="key")

    res["source"] = res["plate_id"].str.rsplit("_", n=1).str[0]
    res["group"] = [blur_group(l, r) for l, r in zip(res.blur_length, res.defocus_radius)]
    res["angle_bin"] = res["angle"].map(angle_bin)
    f = res["downsample_factor"].astype(float)
    res["true_half_length"] = res["blur_length"] / f
    res["true_smear_px"] = (2 * res["blur_length"] + 1) / f
    res["half_length_err"] = res["est_half_length"] - res["true_half_length"]
    res["smear_err_px"] = res["est_smear_px"] - res["true_smear_px"]
    res["abs_smear_err_px"] = res["smear_err_px"].abs()
    scored = res["blur_length"] > 0
    res["angle_err"] = np.where(
        scored, [angle_error(a, b) for a, b in zip(res.est_angle, res.angle)], np.nan)
    res["length_ok"] = res["half_length_err"].abs() <= 1.0
    res["angle_ok"] = res["angle_err"] <= 3.0
    res["success"] = np.where(scored, res["length_ok"] & res["angle_ok"], np.nan)
    return res


# --------------------------------------------------------------------------- #
# Summaries
# --------------------------------------------------------------------------- #
def _summ(d: pd.DataFrame) -> pd.Series:
    out = {"rows": len(d), "plates": d["plate_id"].nunique(),
           "median_abs_smear_err_px": d["abs_smear_err_px"].median(),
           "mean_abs_smear_err_px": d["abs_smear_err_px"].mean(),
           "length_ok_rate": d["length_ok"].mean()}
    if d["blur_length"].gt(0).all():
        out.update({"median_angle_err_deg": d["angle_err"].median(),
                    "angle_ok_rate": d["angle_ok"].mean(),
                    "success_rate": d["success"].astype(float).mean()})
    else:
        out.update({"median_angle_err_deg": np.nan, "angle_ok_rate": np.nan,
                    "success_rate": np.nan})
    return pd.Series(out)


def summarise(res: pd.DataFrame) -> dict[str, pd.DataFrame]:
    main = res[res.source != "ccpd_blur"]
    tables = {
        "by_group_factor": main.groupby(["group", "downsample_factor"]).apply(
            _summ, include_groups=False),
        "pure_motion_by_bsnr": main[main.group == "pure_motion"].groupby(
            ["downsample_factor", "bsnr_db"]).apply(_summ, include_groups=False),
        "pure_motion_by_length": main[main.group == "pure_motion"].assign(
            smear_band=pd.cut(main["blur_length"], [0, 2, 5, 10, 15, 21],
                              labels=["3-5", "7-11", "13-21", "23-31", "33-43"])
        ).groupby(["downsample_factor", "smear_band"], observed=True).apply(
            _summ, include_groups=False),
        "pure_motion_by_anglebin": main[main.group == "pure_motion"].groupby(
            ["downsample_factor", "angle_bin"]).apply(_summ, include_groups=False),
        "by_source_group": res.groupby(["source", "group"]).apply(
            _summ, include_groups=False),
    }
    return tables


def confidence_auc(d: pd.DataFrame, column: str = "confidence") -> float:
    """P(score of a success > score of a failure), ties counted half (Mann-Whitney)."""
    ok = d.loc[d.success == 1, column].to_numpy()
    bad = d.loc[d.success == 0, column].to_numpy()
    if len(ok) == 0 or len(bad) == 0:
        return float("nan")
    greater = (ok[:, None] > bad[None, :]).sum()
    ties = (ok[:, None] == bad[None, :]).sum()
    return float((greater + 0.5 * ties) / (len(ok) * len(bad)))


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def _style(ax) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_MUTED)
    ax.tick_params(colors=INK_MUTED, labelsize=9)


def plot_error_vs_bsnr(res: pd.DataFrame, figdir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pm = res[(res.group == "pure_motion") & (res.source != "ccpd_blur")]
    paths = []
    # Top row: median (the agreed statistic).  Most estimates are exact, so the
    # median sits on the quantisation floor; the bottom row (mean) shows the
    # failures that the median hides.
    for metric, label, fname in (
        ("abs_smear_err_px", "|smear error| (px)", "smear_err_vs_bsnr.png"),
        ("angle_err", "angle error (deg)", "angle_err_vs_bsnr.png"),
    ):
        fig, axes = plt.subplots(2, 2, figsize=(10, 6.6), sharex=True)
        for row, stat in enumerate(("median", "mean")):
            for col, factor in enumerate((1, 2)):
                ax = axes[row, col]
                sub = pm[pm.downsample_factor == factor]
                for colour, abin in zip(SERIES_COLOURS, ANGLE_BINS):
                    s = sub[sub.angle_bin == abin].groupby("bsnr_db")[metric].agg(stat)
                    n = sub[sub.angle_bin == abin]["plate_id"].nunique()
                    ax.plot(s.index, s.values, color=colour, linewidth=2, marker="o",
                            markersize=6, label=f"{abin} ({n} plates)")
                if row == 0:
                    ax.set_title(f"pure motion, downsample x{factor}", color=INK, fontsize=10)
                if row == 1:
                    ax.set_xlabel("BSNR (dB)", color=INK)
                if col == 0:
                    ax.set_ylabel(f"{stat} {label}", color=INK)
                ax.set_xticks([20, 25, 30, 40])
                ax.set_ylim(bottom=0)
                _style(ax)
        axes[1, 0].legend(frameon=False, fontsize=8, title="true blur direction",
                          title_fontsize=8)
        fig.tight_layout()
        path = figdir / fname
        fig.savefig(path, dpi=150)
        plt.close(fig)
        paths.append(path)
    return paths


def plot_success_by_group(res: pd.DataFrame, figdir: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    main = res[res.source != "ccpd_blur"]
    groups = ("pure_motion", "mixed")
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    width = 0.36
    x = np.arange(len(groups))
    for i, (colour, factor) in enumerate(zip(SERIES_COLOURS, (1, 2))):
        rates = [main[(main.group == g) & (main.downsample_factor == factor)]
                 ["success"].astype(float).mean() * 100 for g in groups]
        bars = ax.bar(x + (i - 0.5) * (width + 0.02), rates, width, color=colour,
                      label=f"downsample x{factor}")
        for b, r in zip(bars, rates):
            ax.text(b.get_x() + b.get_width() / 2, r + 1.5, f"{r:.0f}%",
                    ha="center", fontsize=8, color=INK)
    ax.set_xticks(x, [f"{g.replace('_', ' ')}\n({main[main.group == g].plate_id.nunique()} plates)"
                      for g in groups])
    ax.set_ylabel("success rate (%)\n|L err| <= 1 and angle err <= 3 deg", color=INK)
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    fig.tight_layout()
    path = figdir / "success_by_group.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_error_vs_smear(res: pd.DataFrame, figdir: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pm = res[(res.group == "pure_motion") & (res.source != "ccpd_blur")
             & (res.downsample_factor == 1)]
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for colour, bsnr in zip(SERIES_COLOURS, (40.0, 30.0, 20.0)):
        s = pm[pm.bsnr_db == bsnr].groupby("true_smear_px")["length_ok"].mean() * 100
        ax.plot(s.index, s.values, color=colour, linewidth=2, marker="o", markersize=5,
                label=f"BSNR {bsnr:.0f} dB")
    ax.set_xlabel("true smear length 2L+1 (px), downsample x1", color=INK)
    ax.set_ylabel("length within 1 half-length unit (%)", color=INK)
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    fig.tight_layout()
    path = figdir / "length_ok_vs_smear.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, default=None, help="first N plates only")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    log = pd.read_csv(DEGRADED / "degraded.csv")
    if args.limit:
        keep = log["plate_id"].drop_duplicates().iloc[:args.limit]
        log = log[log["plate_id"].isin(keep)]

    OUT.mkdir(parents=True, exist_ok=True)
    figdir = OUT / "figures"
    figdir.mkdir(exist_ok=True)

    start = time.perf_counter()
    res = evaluate(log, args.workers)
    print(f"estimated {len(res)} rows in {time.perf_counter() - start:.0f} s "
          f"(median {res.runtime_ms.median():.0f} ms / image / worker)")
    res.to_csv(OUT / "psf_eval.csv", index=False)

    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", lambda v: f"{v:.3f}")
    for name, table in summarise(res).items():
        table.to_csv(OUT / f"summary_{name}.csv")
        print(f"\n== {name} ==\n{table}")

    pm = res[(res.group == "pure_motion") & (res.source != "ccpd_blur")]
    mixed = res[(res.group == "mixed") & (res.source != "ccpd_blur")]
    print()
    for col in ("confidence", "dip_depth"):
        for factor in (1, 2):
            p = pm[pm.downsample_factor == factor]
            m = mixed[mixed.downsample_factor == factor]
            print(f"{col} AUC (success vs failure), x{factor}: pure motion "
                  f"{confidence_auc(p, col):.3f}, mixed {confidence_auc(m, col):.3f}")

    for p in plot_error_vs_bsnr(res, figdir) + [plot_success_by_group(res, figdir),
                                                 plot_error_vs_smear(res, figdir)]:
        print(f"wrote {p.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
