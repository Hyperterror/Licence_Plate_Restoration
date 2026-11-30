"""Interactive restoration demo (matplotlib only; runs offline from the repo).

Load a plate (synthetic, CCPD base, or a captured ccpd_blur plate), choose the
blur (motion half-length and angle, defocus radius) and the noise (BSNR), and
see every method's output with its PSNR (when a clean plate exists), the
frozen OCR's read, its confidence (c), and the outcome label:

* ``correct``: exact read;
* ``honest``: wrong, and c < 70 (the OCR signals doubt);
* ``silent``: wrong, and c >= 70 (a confident wrong read).

Parameters are the frozen Phase 6 accuracy-best choices
(``analysis/selected_parameters.csv``) for the matching cell; captured plates
use the in-domain choices (``analysis/real_blur_choices.csv``) and the
disc-kernel check (``real_disk/disk_check.csv``).  TV deconvolution is shown
when its module is present.

    python -m demo.app                       # interactive window
    python -m demo.app --source synthetic --plate 3 --length 8 --angle 30 \
        --bsnr 30 --kernel true --save demo.png   # headless, one figure

Nothing is downloaded: images come from ``license_plate_restoration/data/plates.npz``
(and the extended captured set when it exists), OCR is the local Tesseract.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.kernels import true_psf
from license_plate_restoration.degradation import add_noise, blur_fft
from license_plate_restoration.psf_builder import make_defocus_psf
from license_plate_restoration.psf_estimation import estimate_motion_psf
from license_plate_restoration.restoration import (
    clip_unit_interval,
    cls_filter,
    inverse_filter,
    richardson_lucy_filter,
    wiener_filter,
)
from license_plate_restoration.sharpening import decode_unsharp, unsharp_mask

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "experiments" / "results" / "ocr" / "benchmark_v2"
PLATES = ROOT / "license_plate_restoration" / "data" / "plates.npz"
BANDS = ([0, 2, 5, 10, 15, 21], ["3-5", "7-11", "13-21", "23-31", "33-43"])
BSNRS = (20.0, 25.0, 30.0, 40.0)
METHODS = ("wiener", "cls", "rl", "unsharp")
FALLBACK = {"inverse": 0.1, "wiener": 0.01, "cls": 0.01, "rl": 30.0, "unsharp": 21.0}
SOURCES = ("synthetic", "ccpd_base", "captured")

try:                                         # Item 1, when merged
    from license_plate_restoration.tv_deconv import decode_tv, encode_tv, tv_filter
    METHODS = (*METHODS, "tv")
except ImportError:                          # pragma: no cover - depends on the branch
    tv_filter = None


@dataclass
class Panel:
    title: str
    image: np.ndarray
    psnr: float | None = None
    read: str = ""
    conf: float = float("nan")
    outcome: str = ""


def load_plates() -> dict[str, tuple[np.ndarray, list[str]]]:
    with np.load(PLATES) as z:
        data = {"synthetic": (z["synthetic_imgs"], list(z["synthetic_text"])),
                "ccpd_base": (z["base_imgs"], list(z["base_text"])),
                "captured": (z["blur_imgs"], list(z["blur_text"]))}
    ext = ROOT / "experiments" / "results" / "real_blur" / "ccpd_blur_real.npz"
    if ext.exists():
        with np.load(ext) as z:
            data["captured"] = (z["images"], [str(t) for t in z["texts"]])
    return data


def _band(length: int) -> str:
    if length <= 0:
        return "none"
    return str(pd.cut([length], BANDS[0], labels=BANDS[1])[0])


def _group(length: int, radius: float) -> str:
    if length > 0:
        return "pure_motion" if radius == 0 else "mixed"
    return "pure_defocus" if radius > 0 else "none"


def choose_params(source: str, length: int, radius: float, bsnr: float,
                  kernel: str) -> dict[str, float]:
    """Frozen accuracy-best parameter per method for this cell (fallbacks noted)."""
    if source == "captured":
        c = pd.read_csv(V2 / "analysis" / "real_blur_choices.csv").set_index("method")
        out = {m: float(c.loc[m, "indomain_acc_best"]) for m in METHODS if m in c.index}
        if kernel == "disk":
            d = pd.read_csv(V2 / "real_disk" / "disk_check.csv").set_index("method")
            out.update({m: float(d.loc[m, "param"]) for m in d.index})
    else:
        sel = pd.read_csv(V2 / "analysis" / "selected_parameters.csv")
        group = _group(length, radius)
        bs = min(BSNRS, key=lambda b: abs(b - bsnr))
        mode = "oracle" if kernel == "true" else "blind"
        out = {}
        for m in METHODS:
            d = sel[(sel.source == source) & (sel.method == m) & (sel.bsnr_db == bs)
                    & (sel.downsample_factor == 1) & (sel.band == _band(length))
                    & (sel.psf_mode == ("none" if m == "unsharp" else mode))]
            d = d[d.selgroup.isin([group, "motion" if length > 0 else "non_motion"])]
            if len(d) and d.acc_best.notna().any():
                out[m] = float(d.acc_best.dropna().iloc[0])
    if "tv" in METHODS and source == "captured":
        cap = V2 / "tv" / "analysis" / "captured_tv.csv"
        if cap.exists():                         # the captured-plate TV choices
            c = pd.read_csv(cap)
            arm = ("disc kernel" if kernel == "disk" else "motion estimate, in-domain")
            row = c[c.arm.str.startswith(arm)]
            if len(row):
                bits = dict(b.strip().split("=") for b in row.choice.iloc[0].split(",")
                            if "=" in b and not b.strip().startswith("R"))
                out["tv"] = encode_tv(float(bits["lambda"]), int(bits["k"]))
    if "tv" in METHODS:
        tv_sel = V2 / "tv" / "analysis" / "selected_parameters_tv.csv"
        if tv_sel.exists() and source != "captured":
            s = pd.read_csv(tv_sel)
            d = s[(s.source == source) & (s.bsnr_db == min(BSNRS, key=lambda b: abs(b - bsnr)))
                  & (s.downsample_factor == 1) & (s.band == _band(length))
                  & (s.psf_mode == ("oracle" if kernel == "true" else "blind"))]
            if len(d):
                out["tv"] = float(d.acc_best.iloc[0])
        out.setdefault("tv", encode_tv(3e-3, 30))
    for m, v in FALLBACK.items():
        out.setdefault(m, v)
    return out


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


def _label(method: str, value: float) -> str:
    if method == "unsharp":
        a, s = decode_unsharp(value)
        return f"unsharp (alpha={a:g}, sigma={s:g})"
    if method == "tv":
        lam, k = decode_tv(value)
        return f"TV (lambda={lam:g}, k={k})"
    name = {"wiener": "K", "cls": "lambda", "rl": "k", "inverse": "eps"}[method]
    return f"{method} ({name}={value:g})"


def run_case(source: str, plate: int, length: int, angle: float, radius: float,
             bsnr: float, kernel: str, ocr: bool = True, seed: int = 0) -> list[Panel]:
    from experiments.stage8_utils import compute_interior_psnr

    data = load_plates()
    images, texts = data[source]
    plate = int(plate) % len(images)
    truth = str(texts[plate])
    src = "ccpd_blur_real" if source == "captured" else source
    if source == "captured":
        clean, degraded = None, np.asarray(images[plate], dtype=np.float64)
        psf = (make_defocus_psf(4.0) if kernel == "disk"
               else estimate_motion_psf(degraded).psf)
        what = f"captured as is, true '{truth}'"
    else:
        clean = np.asarray(images[plate], dtype=np.float64)
        h = true_psf(int(length), float(angle), int(round(radius)))
        degraded = add_noise(blur_fft(clean, h), float(bsnr), seed=seed)
        psf = h if kernel == "true" else estimate_motion_psf(degraded).psf
        what = f"half-length {length}, angle {angle:g}, R {radius:g}, {bsnr:g} dB"
    params = choose_params(source, int(length), float(radius), float(bsnr), kernel)

    def panel(title: str, img: np.ndarray, reference: bool = True) -> Panel:
        p = Panel(title, img)
        if clean is not None and reference:
            p.psnr = compute_interior_psnr(img, clean, 12)
        if ocr:
            from experiments.run_ocr_benchmark import _ocr_fields
            from license_plate_restoration.scoring import normalize_text
            o = _ocr_fields(img, src, 1, normalize_text(truth))
            p.read, p.conf, p.outcome = o["pred_line"], o["line_conf"], o["outcome_line"]
        return p

    panels = []
    if clean is not None:
        panels.append(panel(f"clean ('{truth}')", clean, reference=False))
    panels.append(panel(f"degraded ({what})", degraded))
    for m in METHODS:
        panels.append(panel(_label(m, params[m]), restore(m, degraded, psf, params[m])))
    return panels


def draw(fig, panels: list[Panel], header: str) -> None:
    fig.clear()
    n = len(panels)
    cols = 2
    rows = int(np.ceil(n / cols))
    colours = {"correct": "#1baf7a", "honest": "#2a78d6", "silent": "#eb6834"}
    for i, p in enumerate(panels):
        ax = fig.add_subplot(rows, cols, i + 1)
        ax.imshow(p.image, cmap="gray", vmin=0, vmax=1)
        ax.axis("off")
        bits = [p.title]
        line = []
        if p.psnr is not None:
            line.append(f"PSNR {p.psnr:.1f} dB")
        if p.outcome:
            line.append(f"read '{p.read}'  c={p.conf:.0f}  {p.outcome}")
        if line:
            bits.append("  |  ".join(line))
        ax.set_title("\n".join(bits), fontsize=8,
                     color=colours.get(p.outcome, "#0b0b0b"))
    fig.suptitle(header, fontsize=9)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.9, bottom=0.2, hspace=0.6, wspace=0.05)


def interactive() -> None:
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Button, RadioButtons, Slider

    fig = plt.figure(figsize=(12, 9))
    state = {"source": "synthetic", "kernel": "true"}
    ax_src = fig.add_axes([0.02, 0.02, 0.1, 0.12])
    ax_ker = fig.add_axes([0.13, 0.02, 0.1, 0.12])
    src = RadioButtons(ax_src, SOURCES)
    ker = RadioButtons(ax_ker, ("true", "estimated", "disk"))
    sliders = {}
    specs = [("plate", 0, 49, 3, 1), ("length", 0, 21, 8, 1), ("angle", 0, 179, 30, 1),
             ("radius", 0, 5, 0, 1), ("bsnr", 20, 40, 30, 1)]
    for i, (name, lo, hi, v, step) in enumerate(specs):
        ax = fig.add_axes([0.32, 0.13 - i * 0.027, 0.45, 0.02])
        sliders[name] = Slider(ax, name, lo, hi, valinit=v, valstep=step)
    ax_run = fig.add_axes([0.82, 0.04, 0.12, 0.06])
    run = Button(ax_run, "Run")

    def update(_=None):
        s = {k: sl.val for k, sl in sliders.items()}
        kernel = state["kernel"]
        if state["source"] != "captured" and kernel == "disk":
            kernel = "true"
        panels = run_case(state["source"], int(s["plate"]), int(s["length"]), s["angle"],
                          s["radius"], s["bsnr"], kernel)
        keep = fig.axes[:len(sliders) + 3]
        for ax in fig.axes[len(sliders) + 3:]:
            ax.remove()
        n, cols = len(panels), 2
        rows = int(np.ceil(n / cols))
        colours = {"correct": "#1baf7a", "honest": "#2a78d6", "silent": "#eb6834"}
        for i, p in enumerate(panels):
            ax = fig.add_axes([0.02 + (i % cols) * 0.49, 0.9 - (i // cols + 1) * (0.7 / rows),
                               0.47, 0.7 / rows * 0.7])
            ax.imshow(p.image, cmap="gray", vmin=0, vmax=1)
            ax.axis("off")
            t = p.title
            if p.psnr is not None:
                t += f" | PSNR {p.psnr:.1f} dB"
            if p.outcome:
                t += f"\nread '{p.read}'  c={p.conf:.0f}  {p.outcome}"
            ax.set_title(t, fontsize=8, color=colours.get(p.outcome, "#0b0b0b"))
        fig.suptitle(f"{state['source']}, kernel: {kernel}", fontsize=10)
        del keep
        fig.canvas.draw_idle()

    src.on_clicked(lambda label: state.update(source=label))
    ker.on_clicked(lambda label: state.update(kernel=label))
    run.on_clicked(update)
    update()
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", choices=SOURCES, default=None)
    parser.add_argument("--plate", type=int, default=3)
    parser.add_argument("--length", type=int, default=8)
    parser.add_argument("--angle", type=float, default=30.0)
    parser.add_argument("--radius", type=float, default=0.0)
    parser.add_argument("--bsnr", type=float, default=30.0)
    parser.add_argument("--kernel", choices=("true", "estimated", "disk"), default="true")
    parser.add_argument("--no-ocr", action="store_true")
    parser.add_argument("--save", type=Path, default=None, help="write one figure and exit")
    args = parser.parse_args()
    if args.save is None and args.source is None:
        interactive()
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    source = args.source or "synthetic"
    panels = run_case(source, args.plate, args.length, args.angle, args.radius, args.bsnr,
                      args.kernel, ocr=not args.no_ocr)
    fig = plt.figure(figsize=(11, 1.6 * int(np.ceil(len(panels) / 2)) + 0.8))
    draw(fig, panels, f"{source} plate {args.plate}, kernel: {args.kernel}")
    out = args.save or Path("demo.png")
    fig.savefig(out, dpi=120)
    for p in panels:
        print(f"{p.title:45s} psnr={p.psnr if p.psnr is None else round(p.psnr, 1)} "
              f"read={p.read!r} c={p.conf:.0f} {p.outcome}")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
