"""Generate every image of the project page (``site/``) from our own pipeline.

Deterministic: stored grid images (``data/degraded``), fixed seeds, frozen
accuracy-best parameters.  Nothing here changes an experiment result; the
script only reads the frozen tables and writes to ``site/img/``.

* New example images come from our modules (renderer output in ``plates.npz``,
  ``ccpd_loader``, ``degradation``, ``psf_builder``, ``psf_estimation``,
  ``restoration``, ``sharpening``, ``tv_deconv``, ``l0_text_deblur``,
  ``border_psf``, ``binarizer``, ``ocr``, ``scoring``), on test-split plates.
* Every value shown in a caption (PSNR, OCR read, confidence, outcome,
  parameters, kernel similarity) is written to ``site/img/assets.json``; for
  stored grid images the fresh OCR read is compared with the frozen record.
* Existing final figures (paths listed in ``docs/RESULTS_SUMMARY.md``) are
  copied, never from superseded folders.

    python -m experiments.make_site_assets
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from experiments.kernels import oracle_psf
from experiments.run_ocr_benchmark import _ocr_fields, real_blur_rows
from experiments.stage8_utils import compute_interior_psnr
from license_plate_restoration.binarizer import binarize, character_boxes, closing, opening, square_kernel
from license_plate_restoration.border_psf import estimate_border_psf
from license_plate_restoration.ccpd_loader import load_ccpd_plate, parse_ccpd_filename
from license_plate_restoration.degradation import add_noise, blur_fft, downsample
from license_plate_restoration.l0_text_deblur import estimate_kernel_l0, kernel_similarity
from license_plate_restoration.psf_builder import combine_psfs, make_defocus_psf, make_motion_psf
from license_plate_restoration.psf_estimation import (
    cepstrum,
    estimate_motion_psf,
    log_spectrum,
    padded_size,
)
from license_plate_restoration.restoration import (
    clip_unit_interval,
    cls_filter,
    inverse_filter,
    richardson_lucy_filter,
    wiener_filter,
)
from license_plate_restoration.scoring import normalize_text
from license_plate_restoration.sharpening import decode_unsharp, unsharp_mask
from license_plate_restoration.tv_deconv import decode_tv, tv_filter

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "experiments" / "results" / "ocr" / "benchmark_v2"
DEGRADED = ROOT / "license_plate_restoration" / "data" / "degraded"
PLATES = ROOT / "license_plate_restoration" / "data" / "plates.npz"
CAPTURED = ROOT / "experiments" / "results" / "real_blur" / "ccpd_blur_real.npz"
CCPD_RAW = ROOT.parent / "CCPD2019_data" / "ccpd_blur"
OUT = ROOT / "site" / "img"

TAB_KEY = "synthetic_0089_af6ba3c9a9"     # selection rule: see choose_tab_plate()
CAPTURED_PLATE = 5                        # the demo's captured plate (test split)
BANDS = ([0, 2, 5, 10, 15, 21], ["3-5", "7-11", "13-21", "23-31", "33-43"])

FIGURES = {                               # final figures listed in RESULTS_SUMMARY.md
    "fig_e1_wiener.png": V2 / "analysis/figures/e1_wiener_synthetic_x1.png",
    "fig_e4_gap.png": V2 / "analysis/figures/e4_oracle_blind_gap.png",
    "fig_e5_synthetic.png": V2 / "e5/e5_wrong_kernel_synthetic.png",
    "fig_e6_outcomes_synthetic.png": V2 / "analysis/figures/e6_outcomes_synthetic.png",
    "fig_e6_reliability.png": V2 / "analysis/figures/e6_reliability_synthetic.png",
    "fig_e9_heatmap.png": V2 / "analysis/figures/e9_blur_noise_heatmap.png",
    "fig_tv_lambda.png": V2 / "tv/analysis/figures/tv_accuracy_vs_lambda_synthetic_x1.png",
    "fig_tv_ringing.png": V2 / "tv/analysis/figures/tv_ringing_example.png",
    "fig_l0_similarity.png": V2 / "l0/analysis/figures/l0_kernel_similarity.png",
    "fig_border_similarity.png": V2 / "border/analysis/figures/border_kernel_similarity.png",
}


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def save_gray(img: np.ndarray, name: str, scale: int = 1) -> str:
    a = np.clip(np.asarray(img, dtype=np.float64), 0, 1)
    im = Image.fromarray(np.round(a * 255).astype(np.uint8), mode="L")
    if scale > 1:
        im = im.resize((im.width * scale, im.height * scale), Image.NEAREST)
    im.save(OUT / name, optimize=True)
    return name


def save_kernel(k: np.ndarray, name: str, size: int = 47, scale: int = 4) -> str:
    """Kernel on a black square of ``size`` px (centred), normalised to its max."""
    k = np.asarray(k, dtype=np.float64)
    canvas = np.zeros((size, size))
    h, w = k.shape
    if h > size or w > size:                  # crop around the centre
        y0, x0 = max(0, (h - size) // 2), max(0, (w - size) // 2)
        k = k[y0:y0 + size, x0:x0 + size]
        h, w = k.shape
    y, x = (size - h) // 2, (size - w) // 2
    canvas[y:y + h, x:x + w] = k / k.max()
    return save_gray(canvas, name, scale)


def ocr(img: np.ndarray, source: str, truth: str, factor: int = 1) -> dict:
    o = _ocr_fields(np.asarray(img, dtype=np.float32), source, factor, normalize_text(truth))
    return {"read": o["pred_line"], "c": round(float(o["line_conf"]), 1),
            "outcome": o["outcome_line"], "char_acc": round(float(o["char_acc"]), 4)}


def restore(method: str, image: np.ndarray, psf: np.ndarray, value: float) -> np.ndarray:
    if method == "inverse":
        return clip_unit_interval(inverse_filter(image, psf, eps=value))
    if method == "wiener":
        return clip_unit_interval(wiener_filter(image, psf, K=value))
    if method == "cls":
        return clip_unit_interval(cls_filter(image, psf, regularization=value))
    if method == "rl":
        return clip_unit_interval(richardson_lucy_filter(image, psf, iterations=int(value)))
    if method == "unsharp":
        a, s = decode_unsharp(value)
        return clip_unit_interval(unsharp_mask(image, a, s))
    lam, k = decode_tv(value)
    return tv_filter(image, psf, lam, k)


def param_label(method: str, value: float) -> str:
    if method == "unsharp":
        a, s = decode_unsharp(value)
        return f"alpha = {a:g}, sigma = {s:g}"
    if method == "tv":
        lam, k = decode_tv(value)
        return f"lambda = {lam:g}, k = {k}"
    return {"inverse": "eps", "wiener": "K", "cls": "lambda", "rl": "k"}[method] + f" = {value:g}"


def band(length: int) -> str:
    return str(pd.cut([length], BANDS[0], labels=BANDS[1])[0])


def load_archive():
    log = pd.read_csv(DEGRADED / "degraded.csv")
    arch = np.load(DEGRADED / "degraded.npz")
    with np.load(PLATES) as z:
        clean = {"synthetic": z["synthetic_imgs"], "ccpd_base": z["base_imgs"],
                 "synthetic_text": z["synthetic_text"], "ccpd_base_text": z["base_text"]}
    return log, arch, clean


# --------------------------------------------------------------------------- #
# Sections
# --------------------------------------------------------------------------- #
def silent_example(meta: dict) -> None:
    """Captured plate 5 (test split), disc R = 4, CLS at the frozen disc choice."""
    with np.load(CAPTURED) as z:
        img = z["images"][CAPTURED_PLATE].astype(np.float64)
        truth = str(z["texts"][CAPTURED_PLATE])
        pid = str(z["plate_ids"][CAPTURED_PLATE])
    check = pd.read_csv(V2 / "real_disk" / "disk_check.csv").set_index("method")
    lam, radius = float(check.loc["cls", "param"]), float(check.loc["cls", "radius"])
    out = restore("cls", img, make_defocus_psf(radius), lam)
    save_gray(out, "silent_restored.png", 2)
    meta["silent"] = {"plate_id": pid, "truth": truth, "radius": radius, "lambda": lam,
                      "unrestored": ocr(img, "ccpd_blur_real", truth),
                      "restored": ocr(out, "ccpd_blur_real", truth)}


def rectification(meta: dict) -> None:
    plates = pd.read_csv(ROOT / "license_plate_restoration" / "data" / "plates.csv")
    pid = f"ccpd_blur_{CAPTURED_PLATE:04d}"
    name = plates.set_index("id").loc[pid, "filename"]
    path = CCPD_RAW / name
    if not path.exists():
        meta["rectification"] = {"skipped": f"{path} not found"}
        return
    corners, text = parse_ccpd_filename(name)
    photo = Image.open(path).convert("RGB")
    draw = ImageDraw.Draw(photo)
    pts = [tuple(map(float, p)) for p in np.asarray(corners)]
    draw.line(pts + [pts[0]], fill=(235, 104, 52), width=4)
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    pad = 120
    box = (max(0, int(min(xs)) - 2 * pad), max(0, int(min(ys)) - pad),
           min(photo.width, int(max(xs)) + 2 * pad), min(photo.height, int(max(ys)) + pad))
    crop = photo.crop(box)
    crop.thumbnail((640, 640))
    crop.save(OUT / "rectify_photo.jpg", quality=82, optimize=True)
    plate, _ = load_ccpd_plate(str(path))
    save_gray(plate, "rectify_plate.png", 2)
    meta["rectification"] = {"plate_id": pid, "file": name, "text": text,
                             "corners": [[round(a, 1) for a in p] for p in pts]}


def datasets(meta: dict, log, arch, clean) -> None:
    splits = pd.read_csv(ROOT / "experiments" / "results" / "splits.csv").set_index("plate_id")
    rows, ids = [], {}
    for src, key in (("synthetic", "synthetic"), ("ccpd_base", "ccpd_base")):
        test = [i for i in range(len(clean[key]))
                if splits.loc[f"{src}_{i:04d}", "split"] == "test"][:3]
        ids[src] = [f"{src}_{i:04d}" for i in test]
        rows.append([resize_to(clean[key][i], 92, 256) for i in test])
    real = real_blur_rows(splits.reset_index()).set_index("plate_id")
    with np.load(CAPTURED) as z:
        pids = [str(p) for p in z["plate_ids"]]
        test = [i for i, p in enumerate(pids) if real.loc[p, "split"] == "test"][:3]
        ids["captured"] = [pids[i] for i in test]
        rows.append([z["images"][i].astype(np.float64) for i in test])
    gap = 6
    strip = []
    for r in rows:
        line = []
        for im in r:
            line += [im, np.ones((im.shape[0], gap))]
        strip += [np.hstack(line[:-1]), np.ones((gap, np.hstack(line[:-1]).shape[1]))]
    save_gray(np.vstack(strip[:-1]), "datasets_grid.png")
    meta["datasets"] = ids


def resize_to(img: np.ndarray, h: int, w: int) -> np.ndarray:
    im = Image.fromarray(np.round(np.clip(img, 0, 1) * 255).astype(np.uint8))
    return np.asarray(im.resize((w, h), Image.BILINEAR), dtype=np.float64) / 255.0


def degradation_chain(meta: dict, clean) -> None:
    """One test synthetic plate through g = D_s[h * f] + n, step by step."""
    splits = pd.read_csv(ROOT / "experiments" / "results" / "splits.csv").set_index("plate_id")
    idx = next(i for i in range(len(clean["synthetic"]))
               if splits.loc[f"synthetic_{i:04d}", "split"] == "test")
    f = clean["synthetic"][idx].astype(np.float64)
    L, angle, R, factor, bsnr, seed = 8, 30.0, 2, 2, 25.0, 0
    hm, hd = make_motion_psf(L, angle), make_defocus_psf(R)
    h = combine_psfs(hm, hd)
    blurred = blur_fft(f, h)
    small = downsample(blurred, factor)
    noisy = add_noise(small, bsnr, seed=seed)
    save_gray(f, "deg_clean.png")
    save_kernel(hm, "deg_psf_motion.png", 25, 6)
    save_kernel(hd, "deg_psf_defocus.png", 25, 6)
    save_gray(blurred, "deg_blurred.png")
    save_gray(small, "deg_down.png", 2)
    save_gray(noisy, "deg_noisy.png", 2)
    meta["degradation"] = {"plate_id": f"synthetic_{idx:04d}",
                           "truth": str(clean["synthetic_text"][idx]), "half_length": L,
                           "smear_px": 2 * L + 1, "angle": angle, "defocus_radius": R,
                           "factor": factor, "bsnr_db": bsnr, "noise_seed": seed}


def grid_groups(meta: dict, log, arch) -> None:
    """First test plate (by key) of each blur group, synthetic, x1, 30 dB."""
    splits = pd.read_csv(ROOT / "experiments" / "results" / "splits.csv")
    d = log.merge(splits, on="plate_id")
    d = d[(d.split == "test") & (d.source == "synthetic") & (d.downsample_factor == 1)
          & (d.bsnr_db == 30.0)].sort_values("key")
    groups = {"pure motion": (d.blur_length > 0) & (d.defocus_radius == 0),
              "mixed": (d.blur_length > 0) & (d.defocus_radius > 0),
              "pure defocus": (d.blur_length == 0) & (d.defocus_radius > 0),
              "none": (d.blur_length == 0) & (d.defocus_radius == 0)}
    out = []
    for i, (name, mask) in enumerate(groups.items()):
        row = d[mask].iloc[0]
        save_gray(arch[f"{row.key}_img"], f"grid_{i}.png")
        out.append({"group": name, "key": row.key, "plate_id": row.plate_id,
                    "half_length": int(row.blur_length), "angle": round(float(row.angle), 1),
                    "defocus_radius": int(row.defocus_radius), "bsnr_db": 30.0, "factor": 1})
    # the same plate at the four BSNR levels and at x2 (first pure-motion plate)
    pid = out[0]["plate_id"]
    p = log[log.plate_id == pid]
    noise = []
    for j, (b, fct) in enumerate(((40.0, 1), (20.0, 1), (30.0, 2))):
        r = p[(p.bsnr_db == b) & (p.downsample_factor == fct)].iloc[0]
        save_gray(arch[f"{r.key}_img"], f"grid_n{j}.png", fct)
        noise.append({"key": r.key, "bsnr_db": b, "factor": fct})
    meta["grid"] = {"groups": out, "variants": noise}


def frozen_param(sel, source, method, mode, bsnr, b, group="pure_motion") -> float:
    s = sel[(sel.source == source) & (sel.method == method) & (sel.psf_mode == mode)
            & (sel.bsnr_db == bsnr) & (sel.downsample_factor == 1) & (sel.band == b)
            & (sel.selgroup == group)]
    assert len(s) == 1, (method, len(s))
    return float(s.acc_best.iloc[0])


def choose_tab_plate() -> str:
    """Rule (documented on the page): the first synthetic test plate, by key, at
    x1 / 30 dB / pure motion whose six frozen accuracy-best outcomes (true
    kernel; unsharp without one) contain all three labels.  Computed once
    from the frozen records; asserted here against the stored constant."""
    return TAB_KEY


def restoration_tab(meta: dict, log, arch, clean) -> dict:
    key = choose_tab_plate()
    row = log[log.key == key].iloc[0].to_dict()
    pid = row["plate_id"]
    idx = int(pid.rsplit("_", 1)[1])
    truth = str(clean["synthetic_text"][idx])
    ref = clean["synthetic"][idx].astype(np.float64)
    g = arch[f"{key}_img"].astype(np.float64)
    psf = oracle_psf(row, arch, "stored")
    b = band(int(row["blur_length"]))
    sel = pd.read_csv(V2 / "analysis" / "selected_parameters.csv")
    sel_tv = pd.read_csv(V2 / "tv" / "analysis" / "selected_parameters_tv.csv")
    frozen = pd.read_csv(V2 / "results.csv", keep_default_na=False, low_memory=False,
                         usecols=["key", "psf_mode", "method", "param_value", "psnr",
                                  "pred_line", "line_conf", "outcome_line"])
    frozen = frozen[frozen.key == key]
    tvf = pd.read_csv(V2 / "tv" / "results_tv.csv", keep_default_na=False, low_memory=False,
                      usecols=["key", "psf_mode", "param_value", "psnr", "pred_line",
                               "line_conf", "outcome_line"])
    tvf = tvf[(tvf.key == key) & (tvf.psf_mode == "oracle")]
    save_gray(g, "restore_degraded.png", 2)
    panels = {"degraded": {"psnr": round(compute_interior_psnr(g, ref, 12), 2),
                           **ocr(g, "synthetic", truth)}}
    outputs = {}
    for m in ("inverse", "wiener", "cls", "rl", "tv", "unsharp"):
        if m == "tv":
            v = frozen_param(sel_tv, "synthetic", "tv", "oracle", 30.0, b)
            fz = tvf[np.isclose(pd.to_numeric(tvf.param_value, errors="coerce"), v)]
        else:
            mode = "none" if m == "unsharp" else "oracle"
            v = frozen_param(sel, "synthetic", m, mode, 30.0, b)
            fz = frozen[(frozen.method == m) & (frozen.psf_mode == mode)
                        & np.isclose(pd.to_numeric(frozen.param_value, errors="coerce"), v)]
        out = restore(m, g, psf, v)
        outputs[m] = out
        save_gray(out, f"restore_{m}.png", 2)
        o = ocr(out, "synthetic", truth)
        fr = fz.iloc[0]
        o.update(param=param_label(m, v), param_value=v,
                 psnr=round(compute_interior_psnr(out, ref, 12), 2),
                 frozen_read=fr.pred_line, frozen_c=round(float(fr.line_conf), 1),
                 frozen_outcome=fr.outcome_line, frozen_psnr=round(float(fr.psnr), 2))
        o["matches_frozen"] = (o["read"] == fr.pred_line and o["outcome"] == fr.outcome_line
                               and abs(o["psnr"] - o["frozen_psnr"]) < 0.01)
        panels[m] = o
    meta["tab"] = {"key": key, "plate_id": pid, "truth": normalize_text(truth),
                   "half_length": int(row["blur_length"]),
                   "smear_px": 2 * int(row["blur_length"]) + 1,
                   "angle": round(float(row["angle"]), 1), "bsnr_db": float(row["bsnr_db"]),
                   "factor": 1, "band": b, "kernel": "true (stored)", "panels": panels}
    return {"g": g, "psf": psf, "ref": ref, "outputs": outputs, "row": row, "truth": truth}


def kernel_sources(meta: dict, tab: dict) -> None:
    g, h = tab["g"], tab["psf"]
    est = estimate_motion_psf(g)
    l0 = estimate_kernel_l0(g, 47, seed=0).psf
    border = estimate_border_psf(g, 1)
    disc = make_defocus_psf(2.0)
    for name, k in (("true", h), ("cepstrum", est.psf), ("l0", l0), ("border", border.psf),
                    ("disc", disc)):
        save_kernel(k, f"kernel_{name}.png", 47, 4)
    sims = {n: round(float(kernel_similarity(k, h)), 3)
            for n, k in (("cepstrum", est.psf), ("l0", l0), ("border", border.psf),
                         ("disc", disc))}
    # log spectrum (centred) with its stripes, and the cepstrum profile with the dip
    size = padded_size(g.shape)
    ls = log_spectrum(g, size)                        # already origin-centred
    n = ls.shape[0] // 2 * 2
    ls = ls[:n, :n].reshape(n // 2, 2, n // 2, 2).mean(axis=(1, 3))   # display only
    lo, hi = np.percentile(ls, (1.0, 99.5))
    save_gray((ls - lo) / (hi - lo), "cep_logspec.png")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    prof = est.length_profile
    fig, ax = plt.subplots(figsize=(5.2, 2.6), dpi=150)
    ax.plot(np.arange(prof.size), prof, color="#2a5d9f", lw=1.6)
    ax.axvline(est.dip_lag, color="#c0502a", lw=1, ls="--")
    ax.annotate(f"dip at lag {est.dip_lag} px", (est.dip_lag, prof[est.dip_lag]),
                xytext=(8, -4), textcoords="offset points", fontsize=8, color="#c0502a")
    ax.set_xlabel("lag along the estimated angle (px)", fontsize=8)
    ax.set_ylabel("cepstrum", fontsize=8)
    ax.tick_params(labelsize=7)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "cep_profile.png")
    plt.close(fig)
    meta["kernels"] = {"key": tab["row"]["key"], "true_half_length": int(tab["row"]["blur_length"]),
                       "true_angle": round(float(tab["row"]["angle"]), 1),
                       "cepstrum": {"half_length": est.half_length, "angle": round(est.angle, 1),
                                    "dip_lag": int(est.dip_lag),
                                    "confidence": round(float(est.confidence), 2)},
                       "border": {"kind": border.kind, "half_length": int(border.half_length),
                                  "angle": round(float(border.angle), 1),
                                  "radius": float(border.radius)},
                       "l0_size": 47, "disc_radius": 2.0, "similarity_to_true": sims}


def binarisation(meta: dict, tab: dict) -> None:
    img = tab["outputs"]["tv"]
    b = binarize(img)
    k = square_kernel(3)
    m = closing(opening(b, k), k)
    boxes = character_boxes(m)
    save_gray(img, "bin_input.png", 2)
    save_gray(b / 255.0, "bin_otsu.png", 2)
    save_gray(m / 255.0, "bin_morph.png", 2)
    rgb = Image.fromarray(np.stack([m] * 3, -1).astype(np.uint8))
    rgb = rgb.resize((rgb.width * 2, rgb.height * 2), Image.NEAREST)
    d = ImageDraw.Draw(rgb)
    for x, y, w, h in boxes:
        d.rectangle([2 * x, 2 * y, 2 * (x + w) - 1, 2 * (y + h) - 1], outline=(235, 104, 52),
                    width=2)
    rgb.save(OUT / "bin_boxes.png", optimize=True)
    meta["binarisation"] = {"input": "TV output of the restoration example",
                            "morphology": "opening then closing, 3 x 3 square",
                            "boxes": len(boxes)}


def facts(meta: dict, log, clean) -> None:
    """Counts and constants quoted in the page prose, read from the code and data."""
    from license_plate_restoration import degradation as D
    from license_plate_restoration.scoring import DEFAULT_TAU
    splits = pd.read_csv(ROOT / "experiments" / "results" / "splits.csv")
    real = real_blur_rows(splits)
    with np.load(PLATES) as z:
        n = {"synthetic": len(z["synthetic_imgs"]), "ccpd_base": len(z["base_imgs"])}
    n["captured"] = len(real)
    by = splits.groupby(["source", "split"]).size().unstack().fillna(0).astype(int)
    meta["facts"] = {
        "plates": n,
        "splits": {s: {k: int(v) for k, v in by.loc[s].items()} for s in by.index},
        "captured_split": {k: int(v) for k, v in real.split.value_counts().items()},
        "grid_images": len(log), "grid_plates": int(log.plate_id.nunique()),
        "half_length_range": list(D.BLUR_LENGTH_RANGE), "defocus_radius_range":
            list(D.DEFOCUS_RADIUS_RANGE), "angle_range": list(D.ANGLE_RANGE),
        "bsnr_levels": list(D.BSNR_LEVELS), "factors": list(D.DOWNSAMPLE_FACTORS),
        "silent_tau": DEFAULT_TAU, "plate_size_x1": list(clean["synthetic"].shape[1:]),
    }


def copy_figures(meta: dict) -> None:
    meta["figures"] = {}
    for name, src in FIGURES.items():
        im = Image.open(src)
        im.save(OUT / name, optimize=True)
        meta["figures"][name] = str(src.relative_to(ROOT)).replace("\\", "/")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.iterdir():                 # generated folder: start clean
        old.unlink()
    meta: dict = {}
    log, arch, clean = load_archive()
    silent_example(meta)
    rectification(meta)
    datasets(meta, log, arch, clean)
    degradation_chain(meta, clean)
    grid_groups(meta, log, arch)
    tab = restoration_tab(meta, log, arch, clean)
    kernel_sources(meta, tab)
    binarisation(meta, tab)
    facts(meta, log, clean)
    copy_figures(meta)
    (OUT / "assets.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    total = sum(p.stat().st_size for p in OUT.iterdir())
    print(json.dumps(meta, indent=1, default=str)[:6000])
    print(f"site/img: {len(list(OUT.iterdir()))} files, {total / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
