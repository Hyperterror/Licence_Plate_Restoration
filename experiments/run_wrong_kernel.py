"""E5: wrong-kernel sensitivity -- how accurate must the blind estimate be?

On x1 **pure-motion test plates** (synthetic and ccpd_base, all four BSNRs),
Wiener, CLS and RL restore with the **true kernel perturbed one parameter at a
time**, each at its own selected (accuracy-best, oracle arm) parameter for the
plate's selection cell:

* half-length ``L + d``, ``d`` in {+-1, +-2, +-3, +-5} (skipped when ``L + d < 1``);
* angle ``theta + d``, ``d`` in {+-2, +-5, +-10, +-15} degrees;
* ``d = 0`` (the true kernel) as the paired reference.

Two parameter sources are run side by side (``--param-sources``):

* ``oracle``: each method's accuracy-best value of the *true-kernel* arm
  (lightly regularised, best when the kernel is right);
* ``blind``: the accuracy-best value of the *estimated-kernel* arm (more
  regularised), which trades accuracy at the correct kernel for robustness.

Results are cached per record (``key|method|kind|delta|param``) in
``<out>/e5/e5_results.csv``; after the final rerun the same command, pointed at
the final ``analysis`` folder, computes only records whose selected parameter
changed.  ``--analyze`` turns the records into the accuracy-change curves and
puts them next to the blind estimator's error distribution on the same plates.

Usage::

    python -m experiments.run_wrong_kernel --out experiments/results/ocr/benchmark_v2 \\
        --analysis analysis_x1_prerun
    python -m experiments.run_wrong_kernel --out ... --analysis analysis_x1_prerun --analyze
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
from experiments.kernels import true_psf
from experiments.run_ocr_benchmark import _ocr_fields, _restore
from experiments.splits import load_splits
from experiments.stage8_utils import compute_interior_psnr
from license_plate_restoration.scoring import normalize_text

ROOT = Path(__file__).resolve().parents[1]
DEGRADED = ROOT / "license_plate_restoration" / "data" / "degraded"
PLATES = ROOT / "license_plate_restoration" / "data" / "plates.npz"
METHODS = ("wiener", "cls", "rl")
LENGTH_DELTAS = (-5, -3, -2, -1, 1, 2, 3, 5)
ANGLE_DELTAS = (-15, -10, -5, -2, 2, 5, 10, 15)
BANDS = ([0, 2, 5, 10, 15, 21], ["3-5", "7-11", "13-21", "23-31", "33-43"])
COLUMNS = ["task_id", "key", "plate_id", "source", "bsnr_db", "band", "blur_length", "angle",
           "method", "param_value", "kind", "delta", "psnr", "char_acc", "exact",
           "outcome_line", "error"]
METHOD_COLOURS = {"wiener": "#2a78d6", "cls": "#eb6834", "rl": "#1baf7a"}
INK, INK_MUTED, GRID_C, HIST_C = "#0b0b0b", "#52514e", "#e4e3df", "#898781"

_ARCHIVE = None
_CLEAN = None


def _init() -> None:
    global _ARCHIVE, _CLEAN
    _ARCHIVE = np.load(DEGRADED / "degraded.npz")
    plates = np.load(PLATES)
    _CLEAN = {"synthetic": plates["synthetic_imgs"], "ccpd_base": plates["base_imgs"]}


def task_id(key: str, method: str, kind: str, delta: float, value: float) -> str:
    return f"{key}|{method}|{kind}|{delta:+g}|{float(value):.6g}"


def perturbations(length: int) -> list[tuple[str, int]]:
    out = [("none", 0)]
    out += [("length", d) for d in LENGTH_DELTAS if length + d >= 1]
    out += [("angle", d) for d in ANGLE_DELTAS]
    return out


def process_row(job: dict) -> list[dict]:
    key, source = job["key"], job["source"]
    idx = int(job["plate_id"].rsplit("_", 1)[1])
    image = _ARCHIVE[f"{key}_img"]
    clean = _CLEAN[source][idx]
    truth = normalize_text(job["true_text"])
    out = []
    for method, value, kind, delta, tid in job["tasks"]:
        length = int(job["blur_length"]) + (delta if kind == "length" else 0)
        angle = float(job["angle"]) + (delta if kind == "angle" else 0)
        rec = {"task_id": tid, "key": key, "plate_id": job["plate_id"], "source": source,
               "bsnr_db": job["bsnr_db"], "band": job["band"],
               "blur_length": job["blur_length"], "angle": job["angle"], "method": method,
               "param_value": value, "kind": kind, "delta": delta}
        try:
            psf = true_psf(length, angle, 0)               # pure motion: no defocus
            restored = _restore(method, image, psf, float(value))
            ocr = _ocr_fields(restored, source, 1, truth)
            rec.update(psnr=compute_interior_psnr(restored, clean, 12),
                       char_acc=ocr["char_acc"], exact=ocr["exact"],
                       outcome_line=ocr["outcome_line"])
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {exc}"
        out.append(rec)
    return out


PARAM_SOURCES = ("oracle", "blind")


def selected_params(adir: Path, param_source: str = "oracle") -> pd.DataFrame:
    """Accuracy-best value of the ``param_source`` arm (``oracle`` = true kernel,
    ``blind`` = estimated kernel) per x1 pure-motion selection cell."""
    sel = pd.read_csv(adir / "selected_parameters.csv")
    sel = sel[(sel.psf_mode == param_source) & sel.method.isin(METHODS)
              & (sel.downsample_factor == 1)
              & sel.selgroup.isin(["pure_motion", "motion"])]
    return sel[["source", "selgroup", "method", "bsnr_db", "band", "acc_best"]]


def cell_picks(adir: Path, param_source: str) -> dict:
    """(source, method, bsnr, band) -> selected value; the pure_motion cell wins
    over a pooled "motion" cell when both exist."""
    picks = {}
    for r in selected_params(adir, param_source).itertuples():
        k = (r.source, r.method, float(r.bsnr_db), r.band)
        if r.selgroup == "pure_motion" or k not in picks:
            picks[k] = float(r.acc_best)
    return picks


def build_jobs(adir: Path, path: Path,
               param_sources: tuple[str, ...] = PARAM_SOURCES) -> list[dict]:
    log = pd.read_csv(DEGRADED / "degraded.csv").merge(load_splits(), on="plate_id")
    log["source"] = log.plate_id.str.rsplit("_", n=1).str[0]
    log = log[(log.downsample_factor == 1) & (log.split == "test")
              & log.source.isin(["synthetic", "ccpd_base"])
              & (log.blur_length > 0) & (log.defocus_radius == 0)].copy()
    log["band"] = pd.cut(log.blur_length.astype(int), BANDS[0], labels=BANDS[1]).astype(str)
    picks_by = {ps: cell_picks(adir, ps) for ps in param_sources}
    done = set(pd.read_csv(path, usecols=["task_id", "error"], keep_default_na=False)
               .query("error == ''").task_id) if path.exists() else set()
    jobs = []
    for r in log.to_dict("records"):
        tasks, seen = [], set()
        for picks in picks_by.values():
            for method in METHODS:
                value = picks.get((r["source"], method, float(r["bsnr_db"]), r["band"]))
                if value is None or value != value:
                    continue
                for kind, delta in perturbations(int(r["blur_length"])):
                    tid = task_id(r["key"], method, kind, delta, value)
                    if tid not in done and tid not in seen:
                        seen.add(tid)
                        tasks.append((method, value, kind, delta, tid))
        if tasks:
            jobs.append({**r, "tasks": tasks})
    return jobs


# --------------------------------------------------------------------------- #
# analysis
# --------------------------------------------------------------------------- #
def signed_angle_error(est: np.ndarray, true: np.ndarray) -> np.ndarray:
    """Estimated minus true motion angle, wrapped to (-90, 90] (lines are 180-periodic)."""
    d = (np.asarray(est, float) - np.asarray(true, float) + 90.0) % 180.0 - 90.0
    return np.where(d == -90.0, 90.0, d)


def analyze(out: Path, adir: Path) -> None:
    e5dir = out / "e5"
    res = pd.read_csv(e5dir / "e5_results.csv", keep_default_na=False, low_memory=False)
    res = res[res.error == ""].copy()
    res["char_acc"] = pd.to_numeric(res.char_acc)
    res["param_value"] = pd.to_numeric(res.param_value)
    curves = pd.concat([curves_for(res, adir, ps) for ps in PARAM_SOURCES],
                       ignore_index=True)
    curves.to_csv(e5dir / "e5_curves.csv", index=False)
    tradeoff(curves).to_csv(e5dir / "e5_tradeoff.csv", index=False)
    print(tradeoff(curves).to_string(float_format=lambda v: f"{v:.3f}"))

    # blind estimator error on the same images (from the benchmark records)
    bench = pd.read_csv(out / "results.csv", usecols=["key", "blur_length", "angle",
                                                      "est_half_length", "est_angle",
                                                      "psf_mode"], low_memory=False)
    est = bench[bench.psf_mode == "blind"].drop_duplicates("key")
    est = est[est.key.isin(set(res.key))].copy()
    est["source"] = est.key.str.extract(r"^(synthetic|ccpd_base)")[0]
    est["length_err"] = est.est_half_length - est.blur_length
    est["angle_err"] = signed_angle_error(est.est_angle, est.angle)
    est.to_csv(e5dir / "e5_blind_errors.csv", index=False)

    # "accurate enough": the largest |d| at which the mean accuracy change stays
    # within 5 pts on both sides, and the share of blind estimates inside it
    summary = []
    for (source, method, kind), c in curves[curves.param_source == "oracle"].groupby(
            ["source", "method", "kind"]):
        tol = 0.0
        for a in sorted(set(c.delta.abs())):
            both = c[c.delta.abs() == a]
            if len(both) == 2 and (both.acc_change >= -0.05).all():
                tol = a
            else:
                break
        e = est[est.source == source][f"{kind}_err"].abs()
        summary.append({"source": source, "method": method, "kind": kind,
                        "tolerance_5pts": tol, "blind_within_tolerance": float((e <= tol).mean()),
                        "blind_median_abs_err": float(e.median()), "images": len(e)})
    pd.DataFrame(summary).to_csv(e5dir / "e5_tolerance.csv", index=False)
    for source in sorted(set(curves.source)):
        fig_e5(curves[curves.source == source], est[est.source == source], source,
               e5dir / f"e5_wrong_kernel_{source}.png")
    print(pd.DataFrame(summary).to_string(float_format=lambda v: f"{v:.3f}"))


def curves_for(res: pd.DataFrame, adir: Path, param_source: str) -> pd.DataFrame:
    """Paired accuracy change vs the unperturbed kernel, at ``param_source``'s values."""
    picks = cell_picks(adir, param_source)
    want = np.array([picks.get((s, m, float(b), bd)) == float(v) for s, m, b, bd, v in
                     zip(res.source, res.method, res.bsnr_db, res.band, res.param_value)])
    d0 = res[want]
    base = d0[d0.kind == "none"].set_index(["key", "method"]).char_acc
    rows = []
    for (source, method, kind, delta), d in d0[d0.kind != "none"].groupby(
            ["source", "method", "kind", "delta"]):
        ref = base.reindex(list(zip(d.key, d.method))).to_numpy()
        ok = np.isfinite(ref)
        diff = pd.Series(d.char_acc.to_numpy()[ok] - ref[ok], index=d.plate_id.to_numpy()[ok])
        per_plate = diff.groupby(level=0).mean()
        m, lo, hi = bootstrap_ci(per_plate)
        rows.append({"param_source": param_source, "source": source, "method": method,
                     "kind": kind, "delta": float(delta), "acc_change": m, "lo": lo, "hi": hi,
                     "plates": len(per_plate), "acc": d.char_acc.mean(),
                     "acc_true_kernel": float(np.nanmean(ref))})
    return pd.DataFrame(rows)


def tradeoff(curves: pd.DataFrame) -> pd.DataFrame:
    """Accuracy at the correct kernel vs the mean loss at |dL| = 1, 2 and |dtheta| = 5."""
    rows = []
    for (ps, source, method), c in curves.groupby(["param_source", "source", "method"]):
        def loss(kind, a):
            x = c[(c.kind == kind) & (c.delta.abs() == a)]
            return float(x.acc_change.mean()) if len(x) else np.nan
        rows.append({"source": source, "method": method, "param_source": ps,
                     "acc_true_kernel": float(c.acc_true_kernel.iloc[0]),
                     "change_length_1": loss("length", 1), "change_length_2": loss("length", 2),
                     "change_angle_5": loss("angle", 5)})
    return pd.DataFrame(rows).sort_values(["source", "method", "param_source"])


def fig_e5(curves: pd.DataFrame, est: pd.DataFrame, source: str, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(10, 5.6), sharex="col",
                             gridspec_kw={"height_ratios": [3, 1.3]})
    for j, (kind, xlabel, lim) in enumerate((("length", "half-length error (px)", 6.5),
                                             ("angle", "angle error (deg)", 17))):
        ax = axes[0, j]
        ax.axhline(0, color=INK_MUTED, linewidth=0.8)
        for method, ps in [(m, p) for m in METHODS for p in PARAM_SOURCES]:
            c = curves[(curves.kind == kind) & (curves.method == method)
                       & (curves.param_source == ps)].sort_values("delta")
            if c.empty:
                continue
            style = "-" if ps == "oracle" else "--"
            x = np.r_[c.delta[c.delta < 0], 0, c.delta[c.delta > 0]]
            y = np.r_[c.acc_change[c.delta < 0], 0, c.acc_change[c.delta > 0]] * 100
            lo = np.r_[c.lo[c.delta < 0], 0, c.lo[c.delta > 0]] * 100
            hi = np.r_[c.hi[c.delta < 0], 0, c.hi[c.delta > 0]] * 100
            col = METHOD_COLOURS[method]
            if ps == "oracle":
                ax.fill_between(x, lo, hi, color=col, alpha=0.12, linewidth=0)
            label = f"{method}, " + ("true-kernel param" if ps == "oracle"
                                     else "estimated-kernel param")
            ax.plot(x, y, color=col, linewidth=2, linestyle=style, marker="o",
                    markersize=4 if ps == "oracle" else 3, label=label)
        ax.set_xlim(-lim, lim)
        ax.set_ylabel("accuracy change vs true kernel (pts)" if j == 0 else "",
                      fontsize=9, color=INK)
        ax.set_title(f"{kind} perturbed (one at a time)", fontsize=9, color=INK)
        ax.grid(color=GRID_C, linewidth=0.6)
        hax = axes[1, j]
        e = est[f"{kind}_err"].to_numpy()
        e = e[np.isfinite(e)]
        bins = (np.arange(-6.5, 7.0, 1.0) if kind == "length" else np.arange(-17, 18, 2.0))
        hax.hist(np.clip(e, bins[0], bins[-1]), bins=bins, color=HIST_C,
                 edgecolor="#fcfcfb", linewidth=1)
        hax.set_xlabel(xlabel, fontsize=9, color=INK)
        hax.set_ylabel("blind estimates" if j == 0 else "", fontsize=9, color=INK)
        within = np.mean(np.abs(e) <= (1 if kind == "length" else 2)) * 100
        hax.set_title(f"blind estimator error on the same images "
                      f"({within:.0f}% within ±{1 if kind == 'length' else 2})",
                      fontsize=8, color=INK_MUTED)
        for a in (ax, hax):
            for side in ("top", "right"):
                a.spines[side].set_visible(False)
            a.tick_params(colors=INK_MUTED, labelsize=8)
    axes[0, 1].legend(frameon=False, fontsize=7, loc="lower right")
    fig.suptitle(f"E5: wrong-kernel sensitivity, {source}, x1 pure motion, test "
                 "(solid: true-kernel parameter, dashed: estimated-kernel parameter)",
                 fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--analysis", default="analysis",
                        help="analysis folder (under --out) whose selected_parameters.csv is used")
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--analyze", action="store_true")
    args = parser.parse_args()
    out = args.out if args.out.is_absolute() else ROOT / args.out
    adir = out / args.analysis
    if args.analyze:
        analyze(out, adir)
        return
    (out / "e5").mkdir(parents=True, exist_ok=True)
    path = out / "e5" / "e5_results.csv"
    jobs = build_jobs(adir, path)
    n = sum(len(j["tasks"]) for j in jobs)
    print(f"{len(jobs)} images, {n} records to run", flush=True)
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
                if (i + 1) % 50 == 0 or i + 1 == len(jobs):
                    print(f"  {i + 1}/{len(jobs)} images, {time.perf_counter() - start:.0f} s",
                          flush=True)


if __name__ == "__main__":
    main()
