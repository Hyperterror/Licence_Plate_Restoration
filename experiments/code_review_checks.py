"""Evidence for docs/code_review_team.md: correctness checks on steps 1, 2, 4, 5.

Read-only with respect to the team's modules: everything here *calls*
``degradation``, ``psf_builder``, ``restoration``, ``binarizer`` and the Stage 8
metric helpers, and writes CSVs to ``experiments/results/code_review/``.

Checks
------
forward   stored image / PSF vs a recomputation from the logged parameters
          (exact noise regeneration, D(h*f) vs h_eff * D(f), and the circular
          model the restoration inverts), 50 stratified grid rows
oracle    noise-free restoration with the stored PSF (Wiener tiny K, CLS tiny
          lambda), centre auto vs pixel, sub-pixel shift of the result, plus a
          circular-model control that isolates the algorithm from the data
bsnr      measured vs target BSNR on 20 random grid rows
taper     edge taper: interior unchanged, centroid shift, mean change
binarize  binarize + segment_characters on restored plates: failure reasons
effpsf    stored x2 kernel vs a centred odd candidate (evaluation only)
edgetaper x1 wide kernels: Wiener with / without a blur-based edgetaper (evaluation only)
surprise3 blind vs oracle on synthetic pure motion 40 dB x1, with/without reflect padding

Usage::

    python -m experiments.code_review_checks forward oracle bsnr taper binarize
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.stage8_utils import compute_interior_psnr, compute_interior_rmse
from license_plate_restoration.binarizer import binarize, character_boxes
from license_plate_restoration.degradation import (
    add_noise,
    blur_fft,
    downsample,
    effective_psf,
    measure_bsnr,
    noise_sigma,
)
from license_plate_restoration.psf_builder import (
    combine_psfs,
    make_defocus_psf,
    make_motion_psf,
)
from license_plate_restoration.restoration import (
    cls_filter,
    psf_centre_offset,
    psf_frequency_response,
    richardson_lucy_filter,
    taper_edges,
    wiener_filter,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "license_plate_restoration" / "data"
OUT = ROOT / "experiments" / "results" / "code_review"
CLEAN_KEY = {"synthetic": "synthetic_imgs", "ccpd_base": "base_imgs", "ccpd_blur": "blur_imgs"}
SEED = 20261128


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def group_of(length: int, radius: int) -> str:
    if length > 0:
        return "pure_motion" if radius == 0 else "mixed"
    return "pure_defocus" if radius > 0 else "none"


def load():
    grid = pd.read_csv(DATA / "degraded" / "degraded.csv")
    grid["source"] = grid.plate_id.str.rsplit("_", n=1).str[0]
    grid["group"] = [group_of(l, r) for l, r in zip(grid.blur_length, grid.defocus_radius)]
    return grid, np.load(DATA / "degraded" / "degraded.npz"), dict(np.load(DATA / "plates.npz"))


def clean_of(plates: dict, plate_id: str) -> np.ndarray:
    source, idx = plate_id.rsplit("_", 1)
    return np.asarray(plates[CLEAN_KEY[source]][int(idx)], dtype=np.float32)


def true_psf(row) -> np.ndarray:
    return combine_psfs(make_motion_psf(int(row.blur_length), float(row.angle)),
                        make_defocus_psf(int(row.defocus_radius)))


def forward_noise_free(clean: np.ndarray, psf: np.ndarray, factor: int) -> np.ndarray:
    blurred = blur_fft(clean, psf)
    return downsample(blurred, factor) if factor > 1 else blurred


def circular_blur(img: np.ndarray, psf: np.ndarray, centre: str = "auto") -> np.ndarray:
    """The forward model the restoration filters invert (circular, centre=auto)."""
    H = psf_frequency_response(psf, img.shape, centre=centre)
    return np.real(np.fft.ifft2(np.fft.fft2(img.astype(np.float64)) * H)).astype(np.float32)


def xcorr_shift(a: np.ndarray, ref: np.ndarray, margin: int = 0) -> tuple[float, float]:
    """Sub-pixel (dy, dx) such that a(x) ~ ref(x - d): FFT cross-correlation peak
    with a 3-point parabolic refinement on each axis."""
    if margin:
        a, ref = a[margin:-margin, margin:-margin], ref[margin:-margin, margin:-margin]
    a = a.astype(np.float64) - a.mean()
    ref = ref.astype(np.float64) - ref.mean()
    c = np.real(np.fft.ifft2(np.fft.fft2(a) * np.conj(np.fft.fft2(ref))))
    py, px = np.unravel_index(int(np.argmax(c)), c.shape)
    out = []
    for axis, p in ((0, py), (1, px)):
        n = c.shape[axis]
        idx = [py, px]
        vals = []
        for o in (-1, 0, 1):
            idx[axis] = (p + o) % n
            vals.append(c[idx[0], idx[1]])
        den = vals[0] - 2 * vals[1] + vals[2]
        frac = 0.5 * (vals[0] - vals[2]) / den if den != 0 else 0.0
        s = p + frac
        out.append(s - n if s > n / 2 else s)
    return out[0], out[1]


def fourier_shift(img: np.ndarray, dy: float, dx: float) -> np.ndarray:
    fy = np.fft.fftfreq(img.shape[0])[:, None]
    fx = np.fft.fftfreq(img.shape[1])[None, :]
    ramp = np.exp(-2j * np.pi * (fy * dy + fx * dx))
    return np.real(np.fft.ifft2(np.fft.fft2(img) * ramp))


def sample_rows(grid: pd.DataFrame, n_per: int, extra: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    parts = []
    for (_, _), d in grid.groupby(["group", "downsample_factor"]):
        parts.append(d.iloc[rng.choice(len(d), size=min(n_per, len(d)), replace=False)])
    picked = pd.concat(parts)
    rest = grid.drop(picked.index)
    picked = pd.concat([picked, rest.iloc[rng.choice(len(rest), size=extra, replace=False)]])
    return picked.sort_values(["downsample_factor", "group", "plate_id"])


# --------------------------------------------------------------------------- #
# check 1: stored PSF / image vs the forward model
# --------------------------------------------------------------------------- #
def check_forward(grid, arc, plates) -> pd.DataFrame:
    rows = []
    for r in sample_rows(grid, 6, 2, SEED).itertuples():
        f = int(r.downsample_factor)
        clean = clean_of(plates, r.plate_id)
        h = true_psf(r)
        stored_img, stored_psf = arc[f"{r.key}_img"], arc[f"{r.key}_psf"]
        g0 = forward_noise_free(clean, h, f)
        regen = np.clip(add_noise(g0, float(r.bsnr_db), int(r.seed)), 0, 1)
        ref = downsample(clean, f) if f > 1 else clean
        m = 12 if f == 1 else 6
        sigma = noise_sigma(g0, float(r.bsnr_db))
        circ = circular_blur(ref, stored_psf)
        rec = {"key": r.key, "source": r.source, "group": r.group, "factor": f,
               "bsnr_db": r.bsnr_db, "blur_length": r.blur_length,
               "defocus_radius": r.defocus_radius, "psf_shape": "x".join(map(str, stored_psf.shape)),
               "psf_even": stored_psf.shape[0] % 2 == 0,
               "psf_vs_effective_maxabs": float(np.abs(stored_psf - effective_psf(h, f)).max()),
               "img_vs_regenerated_maxabs": float(np.abs(stored_img - regen).max()),
               "noise_sigma": sigma,
               "resid_rms_over_sigma": float(np.std(stored_img.astype(np.float64) - g0) / sigma),
               # the circular, resolution-matched model the restoration filters invert
               "circ_model_rmse": compute_interior_rmse(circ, g0, m),
               "circ_model_rmse_over_sigma": compute_interior_rmse(circ, g0, m) / sigma,
               "circ_model_rmse_full": float(np.sqrt(np.mean((circ - g0) ** 2))),
               }
        rec["circ_shift_dy"], rec["circ_shift_dx"] = xcorr_shift(circ, g0, m)
        if f > 1:
            alt = blur_fft(ref, stored_psf)        # blur(downsample(f), h_eff)
            rec["order_rmse"] = compute_interior_rmse(alt, g0, m)
            rec["order_rmse_over_sigma"] = rec["order_rmse"] / sigma
            rec["order_shift_dy"], rec["order_shift_dx"] = xcorr_shift(alt, g0, m)
        rows.append(rec)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# check 2: noise-free oracle restoration
# --------------------------------------------------------------------------- #
def check_oracle(grid, arc, plates) -> pd.DataFrame:
    rows = []
    for r in sample_rows(grid[grid.group != "none"], 8, 2, SEED + 1).itertuples():
        f = int(r.downsample_factor)
        clean = clean_of(plates, r.plate_id)
        ref = downsample(clean, f) if f > 1 else clean
        m = 12 if f == 1 else 6
        psf = arc[f"{r.key}_psf"]
        g0 = forward_noise_free(clean, true_psf(r), f)     # the data, no noise
        gc = circular_blur(ref, psf)                        # circular-model control
        off = psf_centre_offset(psf)
        for data_name, g in (("grid_forward", np.clip(g0, 0, 1)), ("circular_control", gc)):
            for method, value in (("wiener", 1e-8), ("wiener", 1e-6), ("wiener", 1e-4),
                                  ("cls", 1e-8), ("cls", 1e-6), ("rl", 200)):
                for centre in ("auto", "pixel"):
                    if centre == "pixel" and (off == (0.0, 0.0) or data_name != "grid_forward"):
                        continue
                    if method == "rl" and data_name == "circular_control":
                        g_in = np.clip(g, 0, 1)
                    else:
                        g_in = g if data_name == "circular_control" else g
                    if method == "wiener":
                        est = wiener_filter(np.clip(g_in, 0, 1), psf, K=value, centre=centre)
                    elif method == "cls":
                        est = cls_filter(np.clip(g_in, 0, 1), psf, regularization=value,
                                         centre=centre)
                    else:
                        est = richardson_lucy_filter(np.clip(g_in, 0, 1), psf,
                                                     iterations=int(value), centre=centre)
                    dy, dx = xcorr_shift(est, ref, m)
                    rows.append({"key": r.key, "source": r.source, "group": r.group,
                                 "factor": f, "blur_length": r.blur_length,
                                 "defocus_radius": r.defocus_radius,
                                 "psf_shape": "x".join(map(str, psf.shape)),
                                 "psf_even": psf.shape[0] % 2 == 0,
                                 "centre_offset": f"{off[0]:+.3f},{off[1]:+.3f}",
                                 "data": data_name, "method": method, "param": value,
                                 "centre": centre,
                                 "psnr": compute_interior_psnr(est, ref, m),
                                 "shift_dy": dy, "shift_dx": dx})
    return pd.DataFrame(rows)


def shift_calibration() -> pd.DataFrame:
    from license_plate_restoration.renderer import render_plate
    plate = render_plate("MH 12 AB 3456").astype(np.float64)
    rows = []
    for d in (0.0, 0.25, 0.5, 1.0):
        dy, dx = xcorr_shift(fourier_shift(plate, d, d), plate, 12)
        rows.append({"true_shift": d, "measured_dy": dy, "measured_dx": dx})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# check 5: BSNR calibration
# --------------------------------------------------------------------------- #
def check_bsnr(grid, arc, plates) -> pd.DataFrame:
    rng = np.random.default_rng(SEED + 2)
    rows = []
    for r in grid.iloc[rng.choice(len(grid), size=20, replace=False)].itertuples():
        f = int(r.downsample_factor)
        g0 = forward_noise_free(clean_of(plates, r.plate_id), true_psf(r), f)
        stored = arc[f"{r.key}_img"]
        rows.append({"key": r.key, "source": r.source, "factor": f, "target_db": r.bsnr_db,
                     "measured_db": measure_bsnr(g0, stored),
                     "clipped_fraction": float(((stored <= 0) | (stored >= 1)).mean())})
    out = pd.DataFrame(rows)
    out["error_db"] = out.measured_db - out.target_db
    return out


# --------------------------------------------------------------------------- #
# edge taper
# --------------------------------------------------------------------------- #
def check_taper(plates) -> pd.DataFrame:
    rows = []
    for name in ("synthetic_0000", "synthetic_0001", "ccpd_base_0000"):
        img = clean_of(plates, name)
        for profile in ("tukey", "linear"):
            t = taper_edges(img, profile=profile)
            w = int(round(0.1 * min(img.shape)))
            inner = (slice(w, -w), slice(w, -w))
            dy, dx = xcorr_shift(t, img, w)
            ys, xs = np.mgrid[:img.shape[0], :img.shape[1]]
            ink_t, ink_i = 1 - t.astype(np.float64), 1 - img.astype(np.float64)
            rows.append({"plate": name, "profile": profile, "taper_width": w,
                         "interior_maxabs_change": float(np.abs(t[inner] - img[inner]).max()),
                         "xcorr_shift_dy": dy, "xcorr_shift_dx": dx,
                         "mean_before": float(img.mean()), "mean_after": float(t.mean()),
                         "border_mean_before": float(np.r_[img[0], img[-1]].mean()),
                         "border_mean_after": float(np.r_[t[0], t[-1]].mean())})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# binarizer on restored plates
# --------------------------------------------------------------------------- #
def _reasons(binary: np.ndarray) -> dict:
    """Classify every non-border connected component like character_boxes does."""
    import cv2  # experiments only, mirrors binarizer's own call
    ink = (binary == 0).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    height, width = binary.shape
    out = {"kept": 0, "too_small": 0, "height": 0, "aspect_wide": 0, "aspect_thin": 0}
    if count <= 1:
        return out
    comps = list(range(1, count))
    largest = max(comps, key=lambda l: stats[l, 4])
    lx, ly, lw, lh, _ = (int(v) for v in stats[largest])
    border = (lw >= 0.9 * width or lh >= 0.9 * height or lx <= 1 or ly <= 1
              or lx + lw >= width - 1 or ly + lh >= height - 1)
    for l in comps:
        if l == largest and border:
            continue
        x, y, w, h, area = (int(v) for v in stats[l])
        if area < 50:
            out["too_small"] += 1
        elif not (0.2 * height <= h <= 0.9 * height):
            out["height"] += 1
        elif h / max(w, 1) < 1.0:
            out["aspect_wide"] += 1          # usually merged glyphs
        elif h / max(w, 1) > 6.0:
            out["aspect_thin"] += 1          # usually a broken glyph
        else:
            out["kept"] += 1
    return out


def check_binarize(grid, arc, plates) -> pd.DataFrame:
    """Synthetic test plates, x1, motion: clean / unrestored / oracle Wiener / oracle RL
    at the deployable-ish settings, binarised exactly as read_by_characters does."""
    splits = pd.read_csv(ROOT / "experiments" / "results" / "splits.csv")
    test = set(splits[splits.split == "test"].plate_id)
    d = grid[(grid.source == "synthetic") & (grid.downsample_factor == 1)
             & grid.group.isin(["pure_motion", "mixed"]) & grid.plate_id.isin(test)
             & (grid.bsnr_db == 30)]
    rng = np.random.default_rng(SEED + 3)
    d = d.iloc[rng.choice(len(d), size=60, replace=False)]
    rows = []
    for r in d.itertuples():
        clean = clean_of(plates, r.plate_id)
        g = arc[f"{r.key}_img"]
        psf = arc[f"{r.key}_psf"]
        raw_wiener = None
        for arm, img in (("clean", clean), ("unrestored", g),
                         ("oracle_wiener_K1e-3", wiener_filter(g, psf, K=1e-3)),
                         ("oracle_rl_k30", richardson_lucy_filter(g, psf, iterations=30))):
            b = binarize(img, margin=8)
            n = len(character_boxes(b))
            rec = {"key": r.key, "group": r.group, "blur_length": r.blur_length, "arm": arm,
                   "n_segments": n, "ten": n == 10,
                   "frac_at_0": float((img <= 0).mean()), "frac_at_1": float((img >= 1).mean())}
            rec.update(_reasons(b))
            rows.append(rec)
        # values outside [0, 1] before the final clip: does clipping change Otsu?
        H = psf_frequency_response(psf, g.shape)
        G = np.fft.fft2(g.astype(np.float64))
        raw_wiener = np.real(np.fft.ifft2(np.conj(H) * G / (np.abs(H) ** 2 + 1e-3)))
        rows.append({"key": r.key, "group": r.group, "blur_length": r.blur_length,
                     "arm": "oracle_wiener_raw_range",
                     "raw_min": float(raw_wiener.min()), "raw_max": float(raw_wiener.max()),
                     "frac_outside": float(((raw_wiener < 0) | (raw_wiener > 1)).mean())})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checks", nargs="+",
                        choices=["forward", "oracle", "bsnr", "taper", "binarize", "surprise3", "effpsf", "edgetaper"])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    grid, arc, plates = load()
    for name in args.checks:
        if name == "forward":
            df = check_forward(grid, arc, plates)
        elif name == "oracle":
            shift_calibration().to_csv(OUT / "shift_calibration.csv", index=False)
            df = check_oracle(grid, arc, plates)
        elif name == "bsnr":
            df = check_bsnr(grid, arc, plates)
        elif name == "taper":
            df = check_taper(plates)
        elif name == "edgetaper":
            df = check_edgetaper(grid, arc, plates)
        elif name == "effpsf":
            df = check_effpsf(grid, arc, plates)
        elif name == "surprise3":
            df = check_surprise3(grid, arc, plates)
        else:
            df = check_binarize(grid, arc, plates)
        df.to_csv(OUT / f"{name}.csv", index=False)
        print(f"{name}: {len(df)} rows -> {OUT / (name + '.csv')}", flush=True)



# --------------------------------------------------------------------------- #
# surprise 3: blind beat oracle on synthetic pure motion, 40 dB, x1
# --------------------------------------------------------------------------- #
def _reflect_restore(fn, img: np.ndarray, psf: np.ndarray, **kw) -> np.ndarray:
    """Restore after reflect-padding by the kernel half-size (the boundary model
    blur_fft used), then crop: the circular filters then see a consistent edge."""
    pad = max(psf.shape) // 2
    out = fn(np.pad(img, pad, mode="reflect"), psf, **kw)
    return out[pad:pad + img.shape[0], pad:pad + img.shape[1]]


def check_surprise3(grid, arc, plates) -> pd.DataFrame:
    from experiments.analyze_ocr_benchmark import BANDS
    from experiments.run_ocr_benchmark import _ocr_fields
    from license_plate_restoration.psf_estimation import estimate_motion_psf
    splits = pd.read_csv(ROOT / "experiments" / "results" / "splits.csv")
    test = set(splits[splits.split == "test"].plate_id)
    sel = pd.read_csv(ROOT / "experiments/results/ocr/benchmark/analysis/selected_parameters.csv")
    sel = sel[(sel.source == "synthetic") & (sel.selset == "motion") & (sel.bsnr_db == 40)
              & (sel.downsample_factor == 1)]
    pick = {(m, mode, b): v for m, mode, b, v in
            zip(sel.method, sel.psf_mode, sel.band, sel.acc_best)}
    d = grid[(grid.source == "synthetic") & (grid.group == "pure_motion") & (grid.bsnr_db == 40)
             & (grid.downsample_factor == 1) & grid.plate_id.isin(test)].copy()
    d["band"] = pd.cut(d.blur_length.astype(int), BANDS[0], labels=BANDS[1]).astype(str)
    rows = []
    for r in d.itertuples():
        clean = clean_of(plates, r.plate_id)
        g = arc[f"{r.key}_img"]
        oracle = arc[f"{r.key}_psf"]
        blind = estimate_motion_psf(g).psf
        arms = []
        for method, fn, kw_name in (("wiener", wiener_filter, "K"),
                                    ("rl", richardson_lucy_filter, "iterations")):
            for mode, psf in (("oracle", oracle), ("blind", blind)):
                v = pick[(method, mode, r.band)]
                kw = {kw_name: int(v) if method == "rl" else float(v)}
                arms.append((method, mode, "selected", v, False, fn, psf, kw))
                arms.append((method, mode, "selected", v, True, fn, psf, kw))
            if method == "wiener":
                arms.append((method, "oracle", "fixed", 1e-4, False, fn, oracle, {"K": 1e-4}))
                arms.append((method, "oracle", "fixed", 1e-4, True, fn, oracle, {"K": 1e-4}))
        for method, mode, how, v, padded, fn, psf, kw in arms:
            est = _reflect_restore(fn, g, psf, **kw) if padded else fn(g, psf, **kw)
            ocr = _ocr_fields(est, "synthetic", 1, r.true_text.replace(" ", ""))
            dy, dx = xcorr_shift(est, clean, 12)
            rows.append({"key": r.key, "band": r.band, "blur_length": r.blur_length,
                         "kernel": psf.shape[0], "method": method, "psf_mode": mode,
                         "param": how, "value": v, "reflect_pad": padded,
                         "psnr": compute_interior_psnr(est, clean, 12),
                         "char_acc": ocr["char_acc"], "shift": math.hypot(dy, dx)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# candidate fix for effective_psf (evaluated here, NOT applied to degradation.py)
# --------------------------------------------------------------------------- #
def effective_psf_centred(psf: np.ndarray, factor: int) -> np.ndarray:
    """Low-resolution impulse response of D(h * .) to one low-res pixel.

    A factor x factor block of mass 1 (one low-res pixel, upsampled) is blurred
    with ``psf`` at full resolution and block-averaged.  The block and the
    decimation cells share a grid, so the result is odd-sized, centred on its
    middle sample (no half-pixel ramp needed), non-negative and sums to 1."""
    psf = np.asarray(psf, dtype=np.float64)
    if factor == 1:
        return psf.astype(np.float32)
    n = psf.shape[0]
    half_low = (n // 2 + factor) // factor + 1          # low-res radius that holds the support
    size_low = 2 * half_low + 1
    canvas = np.zeros((size_low * factor, size_low * factor))
    c = half_low * factor
    canvas[c:c + factor, c:c + factor] = 1.0
    padded = np.zeros_like(canvas)
    padded[:n, :n] = psf
    padded = np.roll(padded, (-(n // 2), -(n // 2)), axis=(0, 1))
    blurred = np.real(np.fft.ifft2(np.fft.fft2(canvas) * np.fft.fft2(padded)))
    low = blurred.reshape(size_low, factor, size_low, factor).mean(axis=(1, 3))
    low = np.maximum(low, 0.0)
    return (low / low.sum()).astype(np.float32)


def check_effpsf(grid, arc, plates) -> pd.DataFrame:
    rows = []
    sample = sample_rows(grid[grid.downsample_factor == 2], 12, 2, SEED + 4)
    for r in sample.itertuples():
        clean = clean_of(plates, r.plate_id)
        h = true_psf(r)
        ref = downsample(clean, 2)
        g0 = forward_noise_free(clean, h, 2)
        sigma = noise_sigma(g0, 40.0)
        for name, k in (("stored", arc[f"{r.key}_psf"]), ("centred", effective_psf_centred(h, 2))):
            circ = circular_blur(ref, k)
            w = wiener_filter(np.clip(g0, 0, 1), k, K=1e-4)
            rl = richardson_lucy_filter(np.clip(g0, 0, 1), k, iterations=50)
            rows.append({"key": r.key, "group": r.group, "kernel": name,
                         "shape": "x".join(map(str, k.shape)),
                         "model_rmse_over_sigma40": compute_interior_rmse(circ, g0, 6) / sigma,
                         "wiener_1e-4_psnr": compute_interior_psnr(w, ref, 6),
                         "rl_50_psnr": compute_interior_psnr(rl, ref, 6),
                         "rl_50_mean": float(rl.mean())})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# candidate fix for the x1 boundary mismatch (evaluated here only)
# --------------------------------------------------------------------------- #
def edgetaper_by_blur(img: np.ndarray, psf: np.ndarray) -> np.ndarray:
    """MATLAB-style edgetaper: g_t = w g + (1 - w) (h circ* g), with a Tukey ramp
    as wide as the kernel radius.  The border then matches the circular model
    the filters invert; the interior (w = 1) is unchanged."""
    from license_plate_restoration.restoration import edge_taper_window
    width = max(1, min(max(psf.shape) // 2, min(img.shape) // 2))
    w = edge_taper_window(img.shape, width=width).astype(np.float64)
    blurred = circular_blur(img, psf).astype(np.float64)
    return np.clip(w * img + (1.0 - w) * blurred, 0.0, 1.0).astype(np.float32)


def check_edgetaper(grid, arc, plates) -> pd.DataFrame:
    """x1 rows with kernels wider than 17 px: noise-free and stored (noisy) data,
    Wiener at small K, with and without edgetaper_by_blur."""
    rows = []
    d = grid[(grid.downsample_factor == 1) & (grid.blur_length > 0)]
    d = d[[arc[f"{k}_psf"].shape[0] > 17 for k in d.key]]
    rng = np.random.default_rng(SEED + 5)
    for r in d.iloc[rng.choice(len(d), size=40, replace=False)].itertuples():
        clean = clean_of(plates, r.plate_id)
        psf = arc[f"{r.key}_psf"]
        g0 = np.clip(forward_noise_free(clean, true_psf(r), 1), 0, 1)
        for data_name, g in (("noise_free", g0), (f"stored_{int(r.bsnr_db)}dB", arc[f"{r.key}_img"])):
            for K in (1e-6, 1e-5, 1e-4, 1e-3):
                for taper in (False, True):
                    gi = edgetaper_by_blur(g, psf) if taper else g
                    est = wiener_filter(gi, psf, K=K)
                    rows.append({"key": r.key, "kernel": psf.shape[0], "data": data_name,
                                 "bsnr_db": r.bsnr_db, "K": K, "edgetaper": taper,
                                 "psnr": compute_interior_psnr(est, clean, 12)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
