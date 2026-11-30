"""Rerun Stage 8 cells C13-C16 (factor 2) with the odd, centred x2 kernels.

PR #2 changed ``degradation.effective_psf`` at factor 2 (odd, centred,
non-negative kernels).  Only the four decimated cells use it, so only their raw
records are regenerated; the other twelve cells keep their raw JSON.  The
aggregated matrix, CSV tables, ``summary.json`` and the three figures built
from the whole matrix (3: PSNR, 4: SSIM, 5: runtime/quality) are then rebuilt
from the raw files.  Seeds are the benchmark's own (``1000 + trial``).

    python -m experiments.rerun_stage8_x2_cells
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from experiments.run_stage8_benchmark import ROOT_DIR, Stage8BenchmarkRunner

X2_CELLS = ("C13", "C14", "C15", "C16")


def main() -> None:
    out_dir = ROOT_DIR / "experiments/results/stage8"
    runner = Stage8BenchmarkRunner(out_dir=out_dir, num_samples=20)
    for cell in X2_CELLS:
        runner.run_cell(cell)
    core = runner.reaggregate_from_existing_raw()
    with open(runner.dir_agg / "extensions_results.json", encoding="utf-8") as f:
        ext = json.load(f)
    summary_path = out_dir / "summary.json"
    with open(summary_path, encoding="utf-8") as f:
        summary = json.load(f)
    summary["core_benchmark"] = core
    summary["extensions"] = ext
    summary["metadata"]["x2_cells_rerun"] = {
        "cells": list(X2_CELLS),
        "reason": "odd, centred x2 effective_psf (PR #2)",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    fig = runner.dir_fig
    runner._plot_metric_matrix_bars(core, metric="psnr",
                                    out_path=fig / "figure3_psnr_comparison_core_matrix.png")
    runner._plot_metric_matrix_bars(core, metric="ssim",
                                    out_path=fig / "figure4_ssim_comparison_core_matrix.png")
    runner._plot_runtime_pareto(core, out_path=fig / "figure5_runtime_vs_quality_pareto.png")
    for cell in X2_CELLS:
        m = core[cell]["metrics"]
        print(cell, {k: round(v["psnr"]["mean"], 2) for k, v in m.items()})


if __name__ == "__main__":
    main()
