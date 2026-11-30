"""Single-process restoration timing (no OCR), to complement the benchmark's
``restore_ms``, which was measured with many worker processes sharing the CPU.

Times Wiener, CLS, RL and TV on the same images (test plates, motion groups,
true kernel), and the three kernel estimators (cepstrum, L0 when present, plate
border when present), one process, after one warm-up call per method.  Run
while no other benchmark job is using the CPU.  Writes
``<out>/runtime_single_process.csv`` (median and quartiles per method x
setting x factor).

    python -m experiments.time_methods --out experiments/results/ocr/benchmark_v2 --n 40
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import run_ocr_benchmark as B
from experiments.kernels import oracle_psf
from experiments.splits import load_splits
from license_plate_restoration.psf_estimation import estimate_motion_psf
from license_plate_restoration.tv_deconv import tv_filter

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = [("wiener", "K=0.01", lambda g, h: B._restore("wiener", g, h, 0.01)),
            ("cls", "lambda=0.01", lambda g, h: B._restore("cls", g, h, 0.01)),
            ("rl", "k=30", lambda g, h: B._restore("rl", g, h, 30)),
            ("rl", "k=100", lambda g, h: B._restore("rl", g, h, 100)),
            ("tv", "k=10", lambda g, h: tv_filter(g, h, 1e-3, 10)),
            ("tv", "k=30", lambda g, h: tv_filter(g, h, 1e-3, 30)),
            ("tv", "k=100", lambda g, h: tv_filter(g, h, 1e-3, 100)),
            ("estimator", "cepstrum", lambda g, h: estimate_motion_psf(g))]
try:
    from license_plate_restoration.l0_text_deblur import estimate_kernel_l0
    SETTINGS.append(("estimator", "L0", lambda g, h, f=1: estimate_kernel_l0(
        g, 47 if g.shape[0] > 60 else 25)))
except ImportError:                                  # branch without Item 2
    pass
try:
    from license_plate_restoration.border_psf import estimate_border_psf
    SETTINGS.append(("estimator", "border", lambda g, h: estimate_border_psf(
        g, 1 if g.shape[0] > 60 else 2)))
except ImportError:                                  # branch without Item 3
    pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n", type=int, default=40, help="images per factor")
    args = parser.parse_args()
    out = args.out if args.out.is_absolute() else ROOT / args.out
    log = pd.read_csv(B.DEGRADED / "degraded.csv").merge(load_splits(), on="plate_id")
    log = log[(log.split == "test") & (log.blur_length > 0)
              & log.source.isin(["synthetic", "ccpd_base"])]
    archive = np.load(B.DEGRADED / "degraded.npz")
    rows = []
    for factor in (1, 2):
        sample = log[log.downsample_factor == factor].sample(args.n, random_state=0)
        images = [(archive[f"{r['key']}_img"], oracle_psf(r, archive, "stored"))
                  for r in sample.to_dict("records")]
        for method, setting, fn in SETTINGS:
            fn(*images[0])                                    # warm-up
            ms = []
            subset = images[:10] if setting == "L0" else images   # L0 takes seconds
            for g, h in subset:
                t = time.perf_counter()
                fn(g, h)
                ms.append((time.perf_counter() - t) * 1000.0)
            q = np.quantile(ms, [0.25, 0.5, 0.75])
            rows.append({"method": method, "setting": setting, "factor": factor,
                         "images": len(ms), "median_ms": q[1], "q25_ms": q[0], "q75_ms": q[2]})
            print(rows[-1], flush=True)
    path = out / "runtime_single_process.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


if __name__ == "__main__":
    main()
