# Results summary: the single source for the paper and slides

Final numbers only, from the rerun of 2026-11-30 (`ujwal/psf-ocr-scoring`). Experiments are frozen.
The full tables, method details and corrections are in `report_ujwal.md` (Phase 6). The raw tables
are in `experiments/results/ocr/benchmark_v2/`.

**Conventions**
- **Accuracy** is Tesseract line-mode character accuracy, in % or in percentage points (pts).
- **CIs** are 95% bootstrap over plates (1000 resamples). Differences use a paired bootstrap.
- **Selection.** Parameters are chosen on the tuning split. Every number is on the test split.
- **True kernel** is the stored degradation PSF; at ×2 it is an *approximate* oracle. **Estimated
  kernel** comes from the blind estimator.
- **Grid headline population.** The motion groups (pure_motion and mixed), all BSNRs, ×1 and ×2.
  That is 397 synthetic and 267 ccpd_base test plates. Unrestored accuracy is 27.7% (synthetic) and
  32.4% (ccpd_base). Source: `analysis/headlines.csv`.
- **Captured plates.** 300 ccpd_blur plates: the original 50 plus 250 drawn with seed 20261130, none
  skipped. The split is 90 tuning and 210 test plates.
- **Silent failure.** A wrong read with confidence (c) ≥ 70, meaning Tesseract raised no flag.

---

## Q1: is the PSNR-best parameter also the accuracy-best one?

Accuracy lost by tuning on PSNR instead of accuracy (true kernel):

| Source | inverse | Wiener | CLS | RL |
|---|---|---|---|---|
| synthetic | 1.7 [1.2, 2.2] | 0.7 [0.1, 1.3] | 0.4 [−0.0, 0.8] | 1.2 [−0.1, 2.5] |
| ccpd_base | 1.8 [0.7, 2.9] | −0.3 [−1.3, 0.7] | 0.7 [0.0, 1.4] | 0.1 [−0.5, 0.7] |

Accuracy-best (true kernel), for reference:

| Source | inverse | Wiener | CLS | RL |
|---|---|---|---|---|
| synthetic | 84.7 | 89.3 | 89.9 | 62.5 |
| ccpd_base | 71.9 | 74.0 | 72.3 | 77.2 |

**Takeaway.** PSNR tuning costs at most 1.8 pts on average, so PSNR is a good proxy for a filter's
strength. The worst single cell loses 8.3 [5.1, 11.5] pts (estimated-kernel Wiener, synthetic mixed,
×1). PSNR does not rank methods for OCR: RL is the weakest true-kernel method on synthetic plates and
the strongest on CCPD.

## Q2: what does estimating the kernel cost?

The gap is true-kernel minus estimated-kernel accuracy, with both arms at the same parameter (pts):
- at the true-kernel arm's parameter, the gap is an upper bound on the cost;
- at the estimated-kernel arm's parameter, it is a lower bound.

| Source | Method | Gap, upper bound | Gap, lower bound | Separately tuned gap (secondary) |
|---|---|---|---|---|
| synthetic | inverse | 31.5 [28.6, 34.4] | 17.0 [14.5, 19.6] | 24.0 [21.4, 26.6] |
| synthetic | Wiener | 36.8 [33.8, 39.9] | 15.8 [13.3, 18.4] | 26.1 [23.4, 28.8] |
| synthetic | CLS | 38.3 [35.2, 41.4] | 18.8 [16.1, 21.8] | 28.6 [25.8, 31.6] |
| synthetic | RL | 13.1 [10.3, 15.9] | 2.8 [0.8, 4.7] | 7.2 [4.7, 9.5] |
| ccpd_base | inverse | 18.2 [15.4, 21.2] | 12.5 [10.1, 15.2] | 14.2 [11.7, 16.7] |
| ccpd_base | Wiener | 21.6 [18.7, 24.5] | 10.5 [8.1, 12.8] | 13.3 [10.5, 16.2] |
| ccpd_base | CLS | 23.1 [20.2, 26.2] | 15.2 [12.7, 18.1] | 16.9 [14.1, 19.9] |
| ccpd_base | RL | 16.8 [14.1, 19.5] | 5.8 [4.1, 7.3] | 9.7 [7.8, 11.5] |

The ×1 (exact) and ×2 (approximate) splits are in `report_ujwal.md`. For example, synthetic CLS at
the true-kernel parameter: 29.9 [26.4, 33.6] at ×1 and 46.6 [42.6, 50.6] at ×2.

**Takeaway.**
- Estimating the kernel costs the linear filters 10–38 pts and RL 3–17 pts. RL is the most robust
  to a wrong kernel.
- The cost is mostly mixed blur: 33–42 pts for the linear filters on synthetic mixed blur, against
  2–8 pts on pure motion.
- The estimator always returns a motion kernel, so on plates without motion blur, estimated-kernel
  linear filters ruin readable plates (synthetic: 100% → 45–58%).

## Q3: does restoration create silent failures?

Change in silent rate against the same images unrestored (pts):

| Source, kernel | Unrestored | inverse | Wiener | CLS | RL |
|---|---|---|---|---|---|
| synthetic, true | 4.9% | −1.1 [−2.8, 0.7] | −1.7 [−3.3, 0.1] | −2.5 [−4.2, −0.7] | +0.4 [−1.4, 2.2] |
| synthetic, estimated | 4.9% | +4.3 [2.2, 6.4] | +4.7 [2.6, 6.8] | +5.8 [3.9, 7.8] | +3.6 [1.8, 5.4] |
| ccpd_base, true | 10.8% | +4.1 [0.1, 7.9] | +4.2 [0.1, 8.4] | +8.0 [3.4, 12.7] | +6.9 [2.5, 11.3] |
| ccpd_base, estimated | 10.8% | +6.8 [2.9, 10.3] | +11.8 [7.6, 15.9] | +9.4 [5.3, 13.3] | +10.3 [6.3, 14.3] |

**Takeaway.**
- With the true kernel on synthetic plates, restoration does not add silent failures (CLS removes
  some).
- With the estimated kernel, which is the deployable case, every method adds them: +3.6 to +5.8 pts
  on synthetic and +6.8 to +11.8 on CCPD.
- Restoration also worsens calibration on CCPD (ECE 0.15–0.17 → 0.19–0.48).

## Real blur: 300 captured ccpd_blur plates (210 test)

| Method | Tuned on ccpd_base (transfer) | Change [CI] | Tuned on the captured plates (in-domain) | Change [CI] |
|---|---|---|---|---|
| unrestored | 34.8 [30.6, 38.8] | — | — | — |
| inverse | ε = 0.1: 3.6 | −31.3 [−35.2, −27.0] | ε = 1: 21.9 | −12.9 [−16.6, −9.2] |
| Wiener | K = 0.01: 9.0 | −25.8 [−29.8, −21.5] | K = 0.3: 25.1 | −9.8 [−13.3, −6.2] |
| CLS | λ = 0.1: 11.7 | −23.2 [−27.5, −18.8] | λ = 1: 22.6 | −12.2 [−16.4, −8.2] |
| RL | k = 100: 8.6 | −26.3 [−30.4, −22.4] | k = 1: 36.7 | +1.8 [−0.4, 4.1] |
| unsharp | 34.0 | −0.9 [−3.0, 1.3] | 35.4 | +0.6 [−1.3, 2.9] |

**Disk kernel instead of the motion estimate**, with (R, parameter) chosen on the 90 tuning plates:

| Method | R | Parameter | Accuracy [CI] | Change [CI] | Silent |
|---|---|---|---|---|---|
| Wiener | 4 | K = 0.3 | 38.6 [34.5, 42.8] | +3.7 [1.3, 6.3] | 14.3% |
| CLS | 4 | λ = 1 | 41.0 [37.0, 44.8] | +6.1 [3.4, 8.7] | 13.8% |
| RL | 3 | k = 1 | 36.8 [33.1, 40.8] | +2.0 [−0.4, 4.2] | 15.2% |

Tuning accuracy across R = 1, 1.5, 2, 3, 4:

| Method | R = 1 | 1.5 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Wiener | 37.6 | 35.2 | 38.0 | 37.8 | 40.7 |
| CLS | 38.9 | 38.1 | 36.7 | 38.0 | 39.8 |
| RL | 35.7 | 35.4 | 35.7 | 36.3 | 36.3 |

**Takeaway.**
- Motion-kernel deconvolution does not transfer to captured blur. It loses 23–31 pts when tuned on
  ccpd_base and still 10–13 pts (linear filters) when tuned on the captured plates themselves. No
  motion-kernel method significantly beats doing nothing.
- A heavily regularised disc kernel gives a small, significant gain (CLS +6.1, Wiener +3.7). That is
  **mild deblurring, and the radius is not identified**: tuning accuracy moves only 3–5 pts across
  R, and R = 4 is the grid edge.

## Unsharp masking (PSF-free baseline)

| Source | Unsharp | Unsharp − unrestored | True kernel − unsharp | Estimated kernel − unsharp |
|---|---|---|---|---|
| synthetic | 33.0 [29.5, 36.3] | +5.3 [3.8, 7.0] | 29.5 [25.9, 32.8] (RL) to 56.9 [53.5, 60.2] (CLS) | 22.3 [19.0, 25.5] (RL) to 30.2 [25.7, 34.3] (Wiener) |
| ccpd_base | 32.1 [27.9, 36.3] | −0.2 [−1.1, 0.6] | 39.8 [35.9, 43.8] (inverse) to 45.1 [41.2, 49.2] (RL) | 23.3 [18.2, 28.1] (CLS) to 35.4 [31.3, 39.3] (RL) |
| captured (test 210) | 35.4 (in-domain) | +0.6 [−1.3, 2.9] | — | — |

**Takeaway.** On the grid, deconvolution beats PSF-free sharpening by 22–57 pts, even with the
estimated kernel. Unsharp masking itself is a small gain on synthetic plates and neutral on CCPD and
on captured plates. It also adds silent failures on synthetic plates: +3.5 [1.9, 5.2].

## E5: sensitivity to a wrong kernel (×1, pure motion)

**At each method's selected parameter** (change vs the correct kernel, pts):

| Source | Method | Correct kernel | Half-length ±1 | ±2 | Angle ±5° |
|---|---|---|---|---|---|
| synthetic | Wiener | 96.5 | −47.9 | −77.7 | −53.1 |
| synthetic | CLS | 99.5 | −77.2 | −89.4 | −65.8 |
| synthetic | RL | 88.9 | −41.0 | −57.8 | −44.7 |
| ccpd_base | Wiener | 81.6 | −15.8 | −39.4 | −15.3 |
| ccpd_base | CLS | 80.1 | −31.0 | −55.4 | −20.4 |
| ccpd_base | RL | 79.7 | −8.4 | −28.7 | −12.3 |

**Wiener at fixed K** (the regularisation trade-off):

| Source | K | Correct kernel [CI] | Half-length ±1 [CI] | Angle ±5° |
|---|---|---|---|---|
| synthetic | 1e-4 | 72.8 [68.8, 76.4] | −48.7 [−56.7, −40.2] | −43.0 |
| synthetic | 1e-3 | 99.9 [99.8, 100] | −56.6 [−73.4, −37.8] | −57.4 |
| synthetic | 1e-2 | 85.2 [78.2, 91.2] | −24.6 [−37.0, −13.5] | −30.6 |
| synthetic | 1e-1 | 42.3 [33.8, 50.6] | −1.0 [−6.2, 4.7] | −2.6 |
| ccpd_base | 1e-4 | 63.8 [53.0, 73.7] | −35.9 [−51.0, −20.7] | −25.3 |
| ccpd_base | 1e-3 | 78.5 [68.7, 86.8] | −18.3 [−26.2, −10.7] | −21.3 |
| ccpd_base | 1e-2 | 81.9 [75.5, 87.7] | −9.0 [−14.9, −4.2] | −13.8 |
| ccpd_base | 1e-1 | 52.7 [40.5, 64.1] | −1.6 [−5.3, 1.3] | −5.1 |

The selected-parameter curves are almost identical whether the parameter comes from the true-kernel
or the estimated-kernel arm (`e5/e5_tradeoff.csv`).

**Takeaway.**
- A one-pixel error in half-length costs 8–77 pts at the selected parameter. Deconvolution for OCR
  is fragile.
- Fixed-K Wiener shows the trade-off directly: the K that is best with the correct kernel loses
  most when the kernel is wrong, and K = 0.1 is robust but reaches only 42–53%.

## E9: accuracy by smear and noise (×1, motion groups)

Accuracy (%) at 20 dB / 40 dB. Cell means from `e9_heatmap.csv`, which has no per-cell CIs; plate
counts per cell are in the file.

| Source, arm | 3–5 px | 7–11 | 13–21 | 23–31 | 33–43 |
|---|---|---|---|---|---|
| synthetic, unrestored | 82 / 95 | 55 / 89 | 28 / 27 | 7 / 7 | 2 / 2 |
| synthetic, true-kernel Wiener | 100 / 100 | 90 / 100 | 78 / 100 | 70 / 100 | 58 / 96 |
| synthetic, estimated-kernel CLS | 64 / 68 | 85 / 90 | 71 / 76 | 59 / 75 | 46 / 67 |
| ccpd_base, unrestored | 89 / 89 | 85 / 87 | 43 / 44 | 8 / 11 | 6 / 6 |
| ccpd_base, true-kernel RL | 89 / 91 | 89 / 92 | 81 / 86 | 80 / 86 | 62 / 61 |
| ccpd_base, estimated-kernel RL | 90 / 89 | 80 / 74 | 73 / 84 | 70 / 75 | 51 / 60 |

**Takeaway.**
- The benefit of restoration grows with the smear: on 33–43 px smears, synthetic plates go from 2%
  to 46–96%.
- Noise limits the true-kernel linear filters on long smears (58% at 20 dB against 96% at 40 dB).
- On the shortest smears, estimated-kernel CLS is worse than doing nothing, because the estimate is
  too long.

## E11: confidence-gated restoration

Restore only when the estimator's stripe confidence passes a threshold tuned on tuning plates.
Estimated kernel, all groups.

| Source | Factor | inverse | Wiener | CLS | RL |
|---|---|---|---|---|---|
| synthetic | ×1 | +1.6 [0.6, 2.7] | −0.5 [−1.5, 0.6] | −0.7 [−1.7, 0.5] | +0.1 [−0.2, 0.4] |
| synthetic | ×2 | +3.8 [2.2, 5.6] | +2.7 [1.1, 4.4] | +2.7 [0.8, 4.6] | +0.3 [0.0, 0.7] |
| ccpd_base | ×1 | +2.2 [0.5, 4.1] | +1.2 [0.2, 2.4] | +2.9 [0.8, 5.0] | 0.0 [−0.6, 0.7] |
| ccpd_base | ×2 | +3.8 [2.0, 5.7] | +3.7 [2.1, 5.5] | +3.9 [2.3, 6.0] | +0.2 [−0.3, 0.9] |
| captured, gated − **unrestored** | | −24.6 [−28.9, −20.7] | −23.3 [−27.3, −19.1] | −18.0 [−22.1, −14.4] | −23.9 [−28.0, −20.1] |

The grid rows are gated − ungated (pts); the captured row is gated − unrestored.

**Takeaway.**
- On the grid the gate is a small, safe gain: 0–4 pts, and the silent rate is unchanged or lower,
  except ccpd ×2 inverse (+2.0).
- On the captured plates the gate still restores 76–89% of them, and accuracy stays 18–25 pts below
  doing nothing. The stripe confidence cannot tell that the motion model is wrong.

## E12: self-tuning by OCR confidence (no clean reference)

The rule picks, per image, the parameter with the highest (c). The table gives self-tuned minus
accuracy-best, in pts; the silent rate is shown as self-tuned / accuracy-best.

| Source | Kernel | inverse | Wiener | CLS | RL | Silent: self / accuracy-best |
|---|---|---|---|---|---|---|
| synthetic ×1 | estimated | +13.7 [11.6, 15.6] | +15.2 [13.2, 17.3] | +16.7 [14.1, 19.3] | +21.1 [18.8, 23.4] | 10–17% / 7–8% |
| synthetic ×1 | true | +4.6 [3.5, 5.7] | +5.4 [4.4, 6.6] | +8.1 [6.4, 10.0] | +17.1 [14.8, 19.8] | 4–16% / 1–5% |
| synthetic ×2 | estimated | +5.8 [4.1, 7.8] | +10.8 [9.1, 12.8] | +15.4 [12.9, 17.8] | +16.0 [13.9, 18.0] | 17–21% / 9–13% |
| synthetic ×2 | true | +1.5 [0.6, 2.5] | +3.0 [2.1, 4.0] | +2.1 [1.4, 3.1] | +6.5 [4.9, 8.4] | 6–13% / 3–6% |
| ccpd_base ×1 | estimated | −27.3 [−30.6, −23.9] | −23.3 [−26.4, −20.2] | −15.3 [−17.9, −12.7] | −13.2 [−15.9, −10.4] | 38–50% / 16–21% |
| ccpd_base ×1 | true | −35.6 [−39.2, −31.5] | −23.2 [−26.2, −19.8] | −14.8 [−17.6, −12.2] | −14.0 [−16.8, −11.0] | 34–48% / 12–17% |
| ccpd_base ×2 | estimated | −23.5 [−26.3, −20.4] | −20.6 [−23.4, −17.7] | −15.2 [−17.9, −12.6] | −13.7 [−16.6, −10.6] | 38–55% / 18–23% |
| ccpd_base ×2 | true | −30.7 [−34.4, −27.0] | −22.3 [−25.4, −19.0] | −17.5 [−20.1, −14.7] | −13.6 [−16.3, −11.0] | 36–49% / 15–19% |
| captured, self − **unrestored** | estimated | −26.8 [−31.0, −22.5] | −21.7 [−26.0, −17.5] | −25.6 [−30.1, −21.3] | −16.3 [−20.0, −12.0] | 16–39% / 12.4% unrestored |

The self-tuned pick agrees with accuracy-best on 20–61% of images on synthetic and 11–20% on CCPD.

**Takeaway.**
- Self-tuning works where Tesseract's confidence is trustworthy: synthetic plates, +1.5 to +21.1 pts,
  at the cost of 2–12 pts more silent failures.
- On CCPD and on the captured plates it fails badly (−13 to −36 pts), and the silent rate doubles.
  The most confident read is often a confident wrong read.

## Runtime (CPU, median per image at the selected parameter)

| Method | ×1 (96 × 336) | ×2 (48 × 168) |
|---|---|---|
| inverse | 4.0 ms | 1.0 ms |
| Wiener | 3.3 ms | 1.0 ms |
| CLS | 4.2 ms | 1.1 ms |
| RL | 268 ms (k = 1: 4.8, k = 100: 273, k = 500: 1128) | 81 ms |
| unsharp | 3.5 ms | 0.8 ms |
| Tesseract OCR (one read) | 160–169 ms | 145–162 ms |

**Caveat.** These were measured inside the benchmark with 20 worker processes sharing the CPU, so
absolute times are inflated compared with a single process. Ratios between methods are comparable.
The blind PSF estimator was not timed.

**Takeaway.** The linear filters cost a few ms, which is negligible next to OCR (about 165 ms). RL
costs about 2.5 ms per iteration at ×1, so at the iteration counts it needs on long smears
(k ≥ 100) it costs more than the OCR itself.

---

## Final figures

**OCR benchmark** (`experiments/results/ocr/benchmark_v2/`):

| Path | Content |
|---|---|
| `analysis/figures/e1_inverse_synthetic_x1.png` | E1: PSNR and accuracy vs ε for the inverse filter, synthetic motion ×1, per smear band. |
| `analysis/figures/e1_wiener_synthetic_x1.png` | E1: the same for Wiener vs K. |
| `analysis/figures/e1_cls_synthetic_x1.png` | E1: the same for CLS vs λ. |
| `analysis/figures/e1_rl_synthetic_x1.png` | E1: the same for RL vs iterations k. |
| `analysis/figures/e4_oracle_blind_gap.png` | Q2/E4: true minus estimated kernel accuracy at matched parameters vs BSNR, synthetic ×1, per group. |
| `analysis/figures/e6_outcomes_synthetic.png` | Q3/E6: correct / honest / silent shares per method and smear band, synthetic, true kernel. |
| `analysis/figures/e6_outcomes_ccpd_base.png` | Q3/E6: the same for ccpd_base. |
| `analysis/figures/e6_reliability_synthetic.png` | Q3/E6: reliability diagram of confidence (c), synthetic motion. |
| `analysis/figures/rl_vs_iterations_synthetic_x1.png` | RL accuracy vs k per smear band, true and estimated kernel, synthetic ×1. |
| `analysis/figures/e9_blur_noise_heatmap.png` | E9: accuracy heatmaps over smear × BSNR, unrestored / best true-kernel / best estimated-kernel method, both sources. |
| `e5/e5_wrong_kernel_synthetic.png` | E5: accuracy change vs half-length and angle error, with a histogram of the estimator's error underneath, synthetic. |
| `e5/e5_wrong_kernel_ccpd_base.png` | E5: the same for ccpd_base. |

There are no figures for the real-blur table, the disk-kernel check, E11, E12, fixed-K E5 or runtime.
Use the tables above.

**Other final figures** (other steps, unaffected by the rerun):
- `experiments/results/psf/figures/`: step 3 estimator accuracy.
  - `smear_err_vs_bsnr.png`, `angle_err_vs_bsnr.png`: smear and angle error vs BSNR.
  - `length_ok_vs_smear.png`: share of correct lengths vs smear.
  - `success_by_group.png`: success rate per group.
- `experiments/results/stage8/figures/`: Stage 8 restoration study (Ashish), figures 1–9.
  - `figure1_panel_comparison_small_30db.png`, `figure2_panel_comparison_large_20db.png`: visual
    panels.
  - `figure3_psnr_comparison_core_matrix.png`, `figure4_ssim_comparison_core_matrix.png`: PSNR and
    SSIM matrices. Figures 3–5 were redrawn with the corrected ×2 kernels (C13–C16).
  - `figure5_runtime_vs_quality_pareto.png`: runtime vs quality Pareto.
  - `figure6_rl_semi_convergence.png`: RL semi-convergence.
  - `figure7_parameter_sensitivity.png`: parameter sensitivity.
  - `figure8_ccpd_real_blur_gallery.png`: real-blur gallery.
  - `figure9_failure_modes_gallery.png`: failure modes.
- `license_plate_restoration/data/preview_*.png`: dataset previews (renderer, synthetic, CCPD
  base / blur / warp, binarisation, degradation demo).

Do **not** use `benchmark/`, `pilot/`, `pilot_v2/` or `benchmark_v2/analysis_x1_prerun/`. They hold
superseded runs.

---

## Claims we must NOT make

1. **"The estimated kernel beats the true kernel on synthetic pure motion at high BSNR."** (v1
   surprise 3, retracted.) It was a selection artefact. At matched parameters, the true kernel is
   better there: +5.7 to +6.0 pts for the linear filters at 40 dB.
2. **"RL with one iteration improves real captured plates by +5.7 pts."** That came from the 50-plate
   sample. On the 210 test plates of the 300-plate set it is +1.8 [−0.4, 4.1], not significant. No
   motion-kernel method significantly beats doing nothing on captured blur.
3. **"The captured plates are defocused by radius R" (or any specific R).** The disc-kernel gain is
   mild, heavily regularised deblurring. Tuning accuracy is flat across R (3–5 pts), with the best
   value at the grid edge, so the radius is not identified.
4. **"Classical restoration beats deep learning"**, or any comparison with learned methods. No
   learned method was run. The project is classical DIP by design.
5. Related overreach to avoid:
   - "PSNR is a good criterion for choosing a method": it ranks RL wrongly (Q1).
   - "Restoration reduces silent failures": true only with the true kernel on synthetic plates.
   - "The confidence gate / self-tuning makes deployment safe on real plates": both fail on the
     captured plates.
   - Absolute runtime figures as single-process speeds: they were measured with 20 parallel workers.
   - ×2 true-kernel results as an exact oracle: they are approximate.
6. **"TV deconvolution beats the frozen methods everywhere."** With the estimated kernel on
   ccpd_base, RL is still better: TV − RL = −5.0 [−7.5, −2.8]. TV's large estimated-kernel gain is
   on synthetic plates, which are rendered exactly piecewise constant, the ideal case for its prior.
7. **"TV identifies the defocus of the captured plates."** TV with a disc kernel improves captured
   plates by +8.5 pts, but tuning accuracy is again flat across R (40.6–43.7%), and it is not
   significantly better than the frozen disc-kernel CLS (+2.4 [−0.1, 5.2]).
8. **"The L0 text prior (Pan et al.) handles the captured, non-straight blur."** No L0 choice
   significantly beats doing nothing on the 210 captured test plates. The best is RL k = 1, at
   +0.3 [−2.5, 3.1].
9. **"A more accurate kernel gives better OCR."** On ccpd_base mixed blur, L0 kernels are much
   closer to the true kernel than the cepstrum's (0.86 against 0.60), yet OCR is 10–21 pts worse.
   The kernel-similarity score does not see the stray kernel mass (about 20%) that hurts the
   deconvolution.
10. **"Our L0 implementation reproduces Pan et al."** It follows the paper's equations, but the
    parameters, the polarity normalisation, the kernel pruning and the final non-blind step are
    ours. It was not compared with the authors' code (not used, by rule) or with their reported
    numbers.
11. **"The disc-kernel gain on captured plates is deblurring."** A CLS with a 1 × 1 delta kernel,
    which is plain Laplacian smoothing with no deblurring at all, already gains +3.7 [1.7, 5.6] pts
    on the captured test plates (Item 3). Part of the frozen disc-kernel gain (CLS +6.1, Wiener
    +3.7) and of the TV disc gain may be regularisation or smoothing rather than deblurring.
12. **"Blur can be measured from the plate border on real plates."** On our captured crops the
    grey margin was added after capture, so the border is sharp. The estimator finds no blur on
    299 of 300 plates. That says nothing about the real blur.
13. **Any statement about human legibility.** The human study (Item 4) is prepared but has not been
    run. There are no human numbers. The OCR accuracies of the 90 study images describe only those
    images; they are not a new benchmark result.
14. **"All of the captured disc-TV gain (+8.5 pts) is deblurring."** TV with a 1 × 1 delta kernel,
    i.e. pure TV denoising, already gains +3.7 [0.9, 6.6] pts on the captured test plates. Only the
    difference, disc-TV − delta-TV = +4.8 [1.8, 7.9], can be credited to the disc kernel. Even
    that does not identify a defocus radius (claim 7).

---

# Final-phase additions (Items 1–5, 2026-12-01)

These sections were added after the freeze. The sections above are unchanged. New methods are new
rows; no frozen record was rerun or changed.

## Item 1: TV-regularised deconvolution

**Method** (`license_plate_restoration/tv_deconv.py`):
- The objective is `min ½‖h∗f − g‖² + λ·TV(f)`, with isotropic TV.
- It is solved by ADMM: an FFT solve for the f-step, isotropic shrinkage for the gradient step, then
  the dual update. The penalty is ρ = 10λ.
- The sweep is λ ∈ {1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1} × iterations k ∈ {10, 30, 100}.
- Both kernel arms were run on all 8,400 grid images and the 300 captured plates: 382,200 records,
  0 errors.
- The frozen selection, bootstrap and Q1–Q3 code was reused unchanged. As a check, the recomputed
  Wiener / CLS / RL headline numbers match the frozen file to 1e-16.

**Q1–Q3 for TV** (headline population as above: motion groups, ×1 and ×2):

| Source | Accuracy-best, true / estimated kernel | Q1: lost by PSNR tuning | Q2 gap, upper bound | Q2 gap, lower bound | Q3 silent change, true | Q3 silent change, estimated |
|---|---|---|---|---|---|---|
| synthetic | 91.3 / 74.3 | 4.6 [3.2, 6.1] | 26.9 [24.1, 29.9] | 11.9 [9.7, 14.3] | −1.8 [−3.5, 0.0] | +3.2 [1.2, 5.3] |
| ccpd_base | 78.9 / 62.5 | 0.4 [−0.4, 1.2] | 21.9 [19.2, 24.9] | 14.6 [12.1, 17.1] | +2.6 [−1.4, 6.7] | +5.6 [1.8, 9.3] |

The Q2 upper bound splits by factor:

| Source | ×1 (exact) | ×2 (approximate) |
|---|---|---|
| synthetic | 21.9 [18.8, 24.9] | 31.9 [28.5, 35.6] |
| ccpd_base | 16.8 [13.8, 19.8] | 27.1 [23.6, 31.0] |

**TV minus the frozen methods** (paired over plates, accuracy-best, test, motion groups; pts):

| Source, kernel | vs Wiener | vs CLS | vs RL | Silent rate: TV vs best of others |
|---|---|---|---|---|
| synthetic, true | +2.0 [0.7, 3.4] | +1.4 [−0.0, 2.8] | +28.8 [26.1, 32.2] | 3.1% vs 2.4–5.4% |
| synthetic, estimated | +11.1 [9.1, 13.0] | +13.0 [10.9, 15.1] | +19.0 [16.1, 22.0] | 8.1% vs 8.5–10.7% |
| ccpd_base, true | +4.9 [2.9, 6.8] | +6.6 [4.7, 8.6] | +1.7 [0.0, 3.5] | 13.4% vs 14.9–18.8% |
| ccpd_base, estimated | +1.8 [−0.1, 3.7] | +7.0 [5.5, 8.6] | −5.0 [−7.5, −2.8] | 16.4% vs 20.1–22.5% |

Silent-rate differences, TV minus each other method (pts):

| Source, kernel | vs Wiener | vs CLS | vs RL |
|---|---|---|---|
| ccpd_base, estimated | −6.1 [−9.0, −3.3] | −3.7 [−6.6, −0.9] | −4.7 [−7.2, −2.1] |
| ccpd_base, true | −1.5 [−4.4, 1.0] | −5.4 [−8.5, −2.3] | −4.3 [−7.1, −1.6] |
| synthetic, estimated | −1.5 [−2.9, 0.0] | −2.6 [−4.3, −0.8] | −0.4 [−1.9, 1.3] |
| synthetic, true | −0.1 [−1.2, 0.9] | +0.7 [−0.2, 1.5] | −2.2 [−3.3, −1.0] |

The estimated-kernel gain on synthetic plates comes mostly from mixed blur. At ×1, accuracy-best
accuracy is:

| Method | Synthetic mixed, ×1, estimated kernel |
|---|---|
| TV | 73.0 |
| CLS | 59.7 |
| Wiener | 57.4 |
| RL | 47.9 |

Here the motion estimate misses the defocus, and TV tolerates the kernel error.

**Ringing.**
- Measure: flat-region RMS error against the clean plate, ×10⁻³, ×1 test motion images, at the
  accuracy-best parameter.
- Flat region: pixels whose 7 × 7 clean neighbourhood has a range < 0.05.

| Source, kernel | Unrestored | Wiener | CLS | TV | TV − CLS |
|---|---|---|---|---|---|
| synthetic, true | 102.1 | 81.8 | 56.2 | 14.8 [13.5, 16.2] | −41.4 [−43.6, −39.5] |
| synthetic, estimated | 102.1 | 153.3 | 69.1 | 30.9 [28.1, 33.9] | −38.2 [−42.8, −34.2] |
| ccpd_base, true | 50.0 | 58.3 | 47.0 | 29.3 [25.1, 34.1] | −17.6 [−19.6, −15.8] |
| ccpd_base, estimated | 50.0 | 58.8 | 63.3 | 43.3 [38.2, 48.7] | −20.0 [−24.9, −15.7] |

**Captured plates** (210 test plates; unrestored 34.8%, silent 12.4%):

| TV variant | Choice (tuning plates) | Accuracy [CI] | Change vs unrestored | Silent change |
|---|---|---|---|---|
| motion estimate, tuned on ccpd_base | λ = 1e-3, k = 30 | 7.5 [5.8, 9.5] | −27.3 [−31.6, −23.2] | −6.2 [−11.9, −0.5] |
| motion estimate, tuned on captured | λ = 0.03, k = 30 | 26.5 [22.4, 31.0] | −8.3 [−12.1, −4.0] | −1.0 [−6.2, 4.3] |
| disc kernel, tuned on captured | R = 4, λ = 0.01, k = 10 | 43.3 [39.1, 47.3] | **+8.5 [5.4, 11.8]** | +0.5 [−4.8, 6.2] |

- The disc-kernel TV against the frozen disc-kernel choices:

| Frozen disc-kernel method | TV − frozen |
|---|---|
| Wiener | +4.8 [2.0, 7.5] |
| CLS | +2.4 [−0.1, 5.2] |
| RL | +6.5 [3.7, 9.4] |

- Tuning accuracy across R = 1, 1.5, 2, 3, 4 is flat: 41.7, 40.6, 41.7, 43.5, 43.7.

**Runtime.**
- Median restore time at the selected parameter, measured inside the benchmark with about 20
  parallel workers: 117 ms at ×1 and 19 ms at ×2. That compares with 3–4 ms for Wiener / CLS and
  268 ms for RL, measured the same way.
- Single process: about 1.1–1.5 ms per ADMM iteration at ×1 (k = 30: 44 ms). The full single-process
  timing is in the runtime addendum below.

**Takeaways.**
- **Does a piecewise-constant prior reduce silent failures?**
  - With the true kernel, TV is the most accurate method on both sources.
  - It does not create more silent failures than the linear filters, and it creates fewer than
    CLS/RL on ccpd_base.
  - With the estimated kernel, it adds fewer silent failures than every frozen method on ccpd_base
    (−3.7 to −6.1 pts) and fewer than CLS on synthetic plates. It still adds some relative to
    unrestored images (+3.2 / +5.6).
  - The mechanism is visible in the ringing measure: TV removes most of the flat-region artefacts
    that Wiener and CLS leave.
- **Does it help on real blur?**
  - With the motion estimate, no: like every motion-kernel method, it loses to doing nothing.
  - With a heavily regularised disc kernel, yes: +8.5 [5.4, 11.8] pts. That is the largest
    captured-plate gain so far, but not significantly above disc-kernel CLS, and the radius is
    still not identified.
- **Caveat on Q1.** PSNR is a worse proxy for TV than for the linear filters on synthetic plates:
  4.6 pts are lost, mostly in mixed ×1 cells, at 10.6–11.8 pts.

**Figures** (`experiments/results/ocr/benchmark_v2/tv/analysis/figures/`):

| Path | Content |
|---|---|
| `tv_accuracy_vs_lambda_synthetic_x1.png` | Accuracy vs λ per iteration count, true and estimated kernel, per smear band. |
| `tv_outcomes_synthetic.png`, `tv_outcomes_ccpd_base.png` | Correct / honest / silent shares per method (with TV) and smear band, true kernel. |
| `tv_ringing_example.png` | One plate (23–31 px smear, 30 dB, true kernel): Wiener and CLS ringing against TV. |

**Tables:** `tv/analysis/` (`headlines_tv.csv`, `head_to_head.csv`, `ringing.csv`,
`captured_tv.csv`, `selected_parameters_tv.csv`, `frozen_check.csv`).

## Item 2: L0 text deblurring as a third PSF source (Pan, Hu, Su & Yang, CVPR 2014)

**Method** (`license_plate_restoration/l0_text_deblur.py`; plan and parameter choice in
`docs/plan_l0_text_deblur.md`):
- Written from the paper's equations, with no published code.
- Coarse-to-fine pyramid, with ratio 1/√2.
- Alternating latent and kernel steps:
  - **Latent:** half-quadratic L0 on intensity and gradient, solved by FFT.
  - **Kernel:** gradient-domain Tikhonov, then non-negative, pruned below 0.15·max, normalised and
    exactly centred.
- The kernel is 47 px at ×1 and 25 px at ×2.
- The kernel is then used, like the cepstrum estimate, with the frozen Wiener / CLS / RL grids and
  the frozen per-group selection.
- **Runs:** all 8,400 grid images and the 300 captured plates; 213,260 records, 0 errors.
- **Pilots.** Two grid pilots failed and were archived. In both, RL refused kernels whose centre
  of mass was off the middle pixel: the first time by up to 0.5 px, the second time in 11 kernels
  whose mass reached the border. Both were fixed by exact sub-pixel centring with padding, before
  the full run.
- **Runtime:** median 6.7 s per ×1 image and 2.0 s per ×2 image, with 17 parallel workers.

**Kernel error.** Similarity to the true kernel, as the maximum normalised cross-correlation over
shifts (1 = identical up to a shift), ×1, mean [CI]:

| Source | Group | Images | L0 | Cepstrum | Disc R = 2 (trivial baseline) | L0 − cepstrum |
|---|---|---|---|---|---|---|
| synthetic | pure motion | 444 | 0.81 [0.80, 0.82] | 0.95 [0.92, 0.98] | 0.37 | −0.14 [−0.17, −0.12] |
| synthetic | mixed | 1848 | 0.93 [0.92, 0.93] | 0.60 [0.59, 0.62] | 0.47 | +0.32 [0.31, 0.34] |
| synthetic | pure defocus | 88 | 0.93 [0.90, 0.96] | 0.37 [0.34, 0.41] | 0.72 | +0.55 [0.51, 0.60] |
| synthetic | none | 20 | 0.52 [0.50, 0.53] | 0.28 [0.22, 0.35] | 0.31 | +0.23 [0.17, 0.31] |
| ccpd_base | pure motion | 264 | 0.70 [0.68, 0.73] | 0.93 [0.90, 0.96] | 0.38 | −0.23 [−0.27, −0.19] |
| ccpd_base | mixed | 1276 | 0.86 [0.85, 0.87] | 0.60 [0.58, 0.62] | 0.43 | +0.26 [0.24, 0.29] |
| ccpd_base | pure defocus | 44 | 0.92 [0.89, 0.95] | 0.33 [0.30, 0.38] | 0.72 | +0.59 [0.52, 0.64] |
| ccpd_base | none | 16 | 0.48 [0.43, 0.54] | 0.34 [0.25, 0.42] | 0.31 | +0.15 [0.06, 0.27] |

- **×2:** the same ordering. For example, mixed blur scores 0.97 / 0.92 (L0, synthetic / ccpd)
  against 0.77 / 0.75 (cepstrum).
- **Noise:** L0 on mixed blur degrades from 0.96 at 40 dB to 0.86 at 20 dB. The cepstrum is flat,
  at 0.67–0.69 (`kernel_error_by_bsnr.csv`).
- **Stray mass** (`kernel_stray_mass.csv`): the share of L0 kernel mass outside the true kernel's
  support, ×1:

| Group | ccpd_base | synthetic |
|---|---|---|
| mixed | 18.9% | 10.9% |
| pure motion | 20.5% | 6.4% |

**OCR accuracy** (accuracy-best, test plates, both factors; true / cepstrum / L0, and L0 −
cepstrum, paired):

| Source, groups | Method | True | Cepstrum | L0 [CI] | L0 − cepstrum | Silent change vs unrestored: L0 / cepstrum |
|---|---|---|---|---|---|---|
| synthetic, motion (397) | Wiener | 89.3 | 63.2 | 63.9 [60.8, 66.9] | +0.7 [−2.5, 4.2] | +3.0 [1.3, 4.8] / +4.7 [2.6, 6.8] |
| synthetic, motion | CLS | 89.9 | 61.3 | 62.6 [59.2, 65.7] | +1.3 [−2.0, 4.6] | +1.1 [−0.6, 2.7] / +5.8 [3.9, 7.8] |
| synthetic, motion | RL | 62.5 | 55.3 | 49.3 [46.0, 52.6] | −6.0 [−8.6, −3.4] | +3.3 [1.6, 5.0] / +3.6 [1.8, 5.4] |
| synthetic, mixed (314) | Wiener | 87.5 | 55.8 | 62.8 [59.5, 66.5] | +7.0 [3.4, 10.5] | +2.9 / +5.8 |
| synthetic, pure motion (83) | Wiener | 95.9 | 91.1 | 68.0 [62.1, 73.4] | −23.1 [−29.4, −16.8] | +3.5 / +0.5 |
| synthetic, pure defocus (19) | CLS | 100 | 44.2 | 100.0 | +55.8 [41.1, 69.6] | −2.0 / +1.3 |
| ccpd_base, motion (267) | Wiener | 74.0 | 60.7 | 45.1 [41.5, 49.0] | −15.6 [−19.4, −11.6] | +3.5 [0.3, 6.3] / +11.8 [7.6, 15.9] |
| ccpd_base, motion | CLS | 72.3 | 55.4 | 45.5 [42.0, 49.3] | −10.0 [−13.8, −5.6] | +4.7 [1.2, 7.8] / +9.4 [5.3, 13.2] |
| ccpd_base, motion | RL | 77.2 | 67.5 | 46.7 [43.2, 50.5] | −20.8 [−23.9, −17.3] | +3.7 [0.2, 6.9] / +10.3 [6.3, 14.3] |
| ccpd_base, pure defocus (10) | CLS | 89.2 | 32.5 | 87.5 | +55.0 [39.2, 71.9] | +3.8 / +3.8 |

Unrestored accuracy: synthetic motion 27.7%, ccpd_base motion 32.4%, pure defocus 86–89%. All
cells are in `psf_sources.csv`.

**Captured plates** (210 test plates; unrestored 34.8%):

| Method | Parameter chosen on | Parameter | Accuracy [CI] | vs unrestored | vs cepstrum kernel, in-domain |
|---|---|---|---|---|---|
| Wiener | ccpd_base | K = 0.01 | 18.8 [15.6, 21.8] | −16.0 [−19.3, −12.3] | −6.3 [−9.9, −2.2] |
| Wiener | captured tuning | K = 1 | 30.4 [26.2, 34.6] | −4.4 [−7.9, −0.6] | +5.3 [1.4, 9.5] |
| CLS | ccpd_base | λ = 0.1 | 23.0 [19.2, 26.4] | −11.8 [−15.6, −7.9] | +0.4 [−3.6, 4.6] |
| CLS | captured tuning | λ = 1 | 30.6 [26.9, 34.5] | −4.3 [−7.9, −0.4] | +7.9 [4.0, 12.3] |
| RL | ccpd_base | k = 200 | 15.6 [12.6, 18.6] | −19.3 [−22.8, −15.7] | −21.1 [−25.0, −17.6] |
| RL | captured tuning | k = 1 | 35.2 [30.9, 39.0] | +0.3 [−2.5, 3.1] | −1.5 [−4.3, 1.0] |

The L0 kernels of the captured plates are irregular, neither lines nor discs:
- median spread 6.1 px;
- median second-moment eigenvalue ratio 7.3, against 5.1 for the grid's L0 kernels
  (`kernel_shapes.csv`).

**Takeaways.**
- **Kernel accuracy.** L0 estimates the kernel far better than the cepstrum whenever the blur is
  not a pure straight line: mixed blur +0.26 to +0.32, defocus +0.55 to +0.59, no blur +0.15 to
  +0.23. It is worse on pure motion (−0.14 to −0.23): it under-estimates long smears.
- **OCR on synthetic plates.** It helps where the kernel gain is large (mixed, defocus, none) and
  hurts on pure motion. Overall it is even with the cepstrum for the linear filters, and it adds
  fewer silent failures.
- **OCR on ccpd_base.** It is 10–21 pts worse despite better kernels: about 20% of the L0 kernel
  mass is stray, and deconvolution amplifies it on textured real plates.
- **The main test, captured blur that is not a straight line.** L0 does produce non-line kernels,
  and it beats the cepstrum kernel with in-domain Wiener / CLS (+5.3 / +7.9). But **nothing beats
  the unrestored plate**: the best is +0.3 [−2.5, 3.1]. The disc-kernel CLS / TV results remain the
  only captured-plate gains.

**Figures** (`experiments/results/ocr/benchmark_v2/l0/analysis/figures/`):

| Path | Content |
|---|---|
| `l0_kernel_similarity.png` | Kernel similarity per group, ×1: L0 vs cepstrum vs the disc baseline. |
| `l0_kernels_examples.png` | True / cepstrum / L0 kernels for one synthetic test image per group, and L0 kernels of six captured plates. |

**Tables:** `l0/analysis/` (`kernel_error.csv`, `kernel_error_by_bsnr.csv`,
`kernel_stray_mass.csv`, `psf_sources.csv`, `captured_l0.csv`, `kernel_shapes.csv`).

## Item 3: blur estimation from the plate border

**Method** (`license_plate_restoration/border_psf.py`):
- **Profiles.** Every plate sits in a margin of constant grey (8 px at ×1) and was blurred
  together with it. The profile across each of the four borders, averaged along the border (an
  ESF), depends only on the PSF's projection onto the border normal. Its derivative is the line
  spread function (tested).
- **Fit.** Motion (length, angle, step 3° then refined to 1° and ±1 px) and disc (radius 0.5–6 px)
  models are fitted jointly to the four profiles by least squares.
  - The margin level is known.
  - The plate side is left free per pixel, with a ridge towards the observed values.
  - The fit is reflect-padded like the degradation.
- **Choice.** The model with the smaller residual is kept. A delta (no blur) is a member of both.
- **Angle sign.** The two axes cannot tell θ from 180° − θ. A 2-D fit of the margin pixels of the
  four corners decides, using three plate rings (0–2, 2–6, ≥ 6 px).
- **How the design was chosen** (grid tuning images only):
  - A two-level plate model fitted plate texture with long smears, so the per-pixel plate side
    replaced it.
  - A single-level corner model picked the mirrored angle. That was found in the pilot and fixed
    before the full run; the first pilot is archived.
- **Runs:** all 8,400 grid images and the 300 captured plates, with the frozen Wiener / CLS / RL
  grids and selection; 213,260 records, 0 errors.
- **Runtime:** median about 0.85 s per ×1 image and 0.25 s per ×2 image, with 20 parallel workers.

**Kernel error, where each estimator wins.** Similarity to the true kernel, mean [CI]:

| Source | Group | Factor | Border | Cepstrum | L0 (Item 2) | Border − cepstrum |
|---|---|---|---|---|---|---|
| synthetic | none | ×1 | **1.00** [1.00, 1.00] | 0.28 [0.22, 0.35] | 0.52 | +0.72 [0.65, 0.78] |
| synthetic | pure defocus | ×1 | **0.93** [0.85, 0.99] | 0.37 [0.34, 0.41] | **0.93** | +0.55 [0.48, 0.62] |
| synthetic | pure motion | ×1 | 0.87 [0.82, 0.91] | **0.95** [0.92, 0.98] | 0.81 | −0.09 [−0.14, −0.03] |
| synthetic | mixed | ×1 | 0.66 [0.64, 0.68] | 0.60 [0.59, 0.62] | **0.93** | +0.06 [0.04, 0.08] |
| ccpd_base | none | ×1 | **1.00** [1.00, 1.00] | 0.34 [0.25, 0.42] | 0.48 | +0.66 [0.58, 0.75] |
| ccpd_base | pure defocus | ×1 | 0.90 [0.77, 1.00] | 0.33 [0.30, 0.38] | **0.92** | +0.57 [0.43, 0.68] |
| ccpd_base | pure motion | ×1 | **0.93** [0.90, 0.97] | **0.93** [0.90, 0.96] | 0.70 | +0.00 [−0.05, 0.06] |
| ccpd_base | mixed | ×1 | 0.64 [0.62, 0.66] | 0.60 [0.58, 0.62] | **0.86** | +0.04 [0.02, 0.07] |

- **×2:** the same ordering. The border estimate is the best on ccpd_base pure motion: 0.95 against
  0.91 for the cepstrum and 0.84 for L0.
- **Model choice:** the border fit names the blur type correctly as follows.

| Group | Called correctly |
|---|---|
| No blur | 100% of images |
| Pure defocus, disc | 82–88% at ×1 |
| Pure motion, motion | 100% at ×1 |

  Mixed blur is called "motion" in 80–90% of images (`model_choice.csv`).
- **High noise** (by BSNR, 40 → 20 dB): the border estimate is the most stable.

| Group | Border | Cepstrum | L0 |
|---|---|---|---|
| Pure motion | 0.90 → 0.90 | 0.95 → 0.92 | 0.84 → 0.79 |
| Mixed | 0.72 → 0.72 | 0.69 → 0.68 | 0.96 → 0.86 |

**OCR accuracy** (accuracy-best, test, both factors; border − cepstrum, paired):

| Source, groups | Method | Cepstrum | Border [CI] | Border − cepstrum | Silent change: border / cepstrum |
|---|---|---|---|---|---|
| synthetic, motion (397) | Wiener | 63.2 | 50.1 [46.3, 53.5] | −13.1 [−17.1, −9.2] | +3.1 / +4.7 |
| synthetic, motion | CLS | 61.3 | 48.2 [44.4, 51.6] | −13.1 [−16.9, −9.2] | +4.6 / +5.8 |
| synthetic, pure defocus (19) | CLS | 44.2 | 90.1 [78.6, 100] | +45.9 [29.5, 60.8] | −0.7 / +1.3 |
| synthetic, none (4) | CLS | 34.7 | 100.0 | +65.3 [52.5, 80.3] | 0.0 / +6.2 |
| ccpd_base, motion (267) | Wiener | 60.7 | 57.0 [53.2, 60.9] | −3.7 [−7.1, −0.4] | +8.0 [4.3, 11.7] / +11.8 [7.6, 15.9] |
| ccpd_base, motion | CLS | 55.4 | 53.7 [49.8, 57.7] | −1.7 [−5.7, 2.1] | +6.2 / +9.4 |
| ccpd_base, motion | RL | 67.5 | 58.4 [54.7, 62.2] | −9.1 [−11.9, −6.4] | +7.7 / +10.3 |
| ccpd_base, pure motion (39) | CLS | 63.4 | 69.2 [59.2, 78.5] | +5.8 [−4.6, 15.9] | +7.1 / +8.0 |
| ccpd_base, pure defocus (10) | CLS | 32.5 | 79.6 [60.8, 93.5] | +47.1 [25.2, 67.3] | +1.2 / +3.8 |

**Captured plates** (210 test plates; unrestored 34.8%):
- The border fit finds no blur on 299 of 300 plates, because the margin was added after capture
  and the border is sharp. The restoration therefore uses a 1 × 1 delta kernel:

| Method with the delta kernel | Parameter | Change vs unrestored | What it is |
|---|---|---|---|
| RL | k = 1 | 0.0 | identical to unrestored |
| Wiener | K = 0.1 | +0.6 [−0.0, 1.2] | a contrast scale |
| CLS | λ = 0.3 | **+3.7 [1.7, 5.6]** | Laplacian smoothing |

- The CLS gain comes from smoothing, not deblurring (claim 6 in the list).

**Takeaways (where each estimator wins).**
- **The border ESF is the best "is there blur, and is it a disc?" detector.** It names no-blur and
  defocus images that the cepstrum turns into long false smears (similarity 1.00 / 0.9 against
  0.3). That makes it +40 to +65 pts better than the cepstrum for OCR on those groups.
- **Cepstrum** remains best on pure motion at ×1.
- **L0** is clearly best on mixed blur.
- **The border estimate is the most noise-stable.**
- On the motion groups as a whole, the border kernel gives worse OCR than the cepstrum on synthetic
  plates (−13 pts): small length and angle errors are costly (E5). On ccpd_base it is close
  (Wiener −3.7, CLS −1.7, RL −9.1), with fewer silent failures than the cepstrum.
- **It cannot be used on our captured plates,** whose border carries no blur.

**Figures and tables:**
- `experiments/results/ocr/benchmark_v2/border/analysis/figures/border_kernel_similarity.png`:
  kernel similarity per group, ×1, for the cepstrum, L0 and border estimates.
- Tables in `border/analysis/`: `kernel_error.csv`, `kernel_error_by_bsnr.csv`, `model_choice.csv`,
  `psf_sources.csv`, `captured_border.csv`.

## Item 4: human legibility study (materials only; not run)

**Material.**
- 30 test plates, chosen by a fixed rule:
  - grid: ×1, motion groups, 30 dB. For each smear band × source, the 2 plates with the smallest
    SHA-256 of their id, giving 5 × 2 × 2 = 20 plates;
  - captured: the 10 test plates with the smallest hash.
- Three versions of each plate, restored exactly as in the frozen benchmark at that image's
  frozen accuracy-best parameter:

| Group | Unrestored | Second version | Third version |
|---|---|---|---|
| synthetic | as degraded | true kernel, CLS (best true-kernel method) | estimated kernel, Wiener (best estimated-kernel method) |
| ccpd_base | as degraded | true kernel, RL | estimated kernel, RL |
| captured | as captured | disc kernel R = 4, CLS λ = 1 (best real-plate restoration) | motion estimate, RL k = 1 (best in-domain motion method) |

- Frozen OCR accuracy on these 90 images (10 per cell):

| Group | Unrestored | Second version | Third version |
|---|---|---|---|
| synthetic | 37.0% | 90.0% | 78.0% |
| ccpd_base | 41.7% | 73.3% | 61.7% |
| captured | 15.0% | 16.7% | 16.7% |

  - Re-reading 12 of the restored images with the frozen OCR reproduced the stored reads exactly.
  - The captured cells read lower than the 210-plate test set; they are a 10-plate sample.

**Design.**
- Three forms, A / B / C, arranged as a Latin square over the plates. Each participant sees each
  plate once, in one version, so no plate is read twice.
- Each form has 30 images: 10 unrestored, 10 of the third version, and 10 of the second (true kernel
  or real-plate).
- Order is random with a fixed seed, and file names are anonymised.
- The key is kept apart from the participant material.

**Scoring.** `experiments/score_human_study.py` scores the returned sheets exactly like the OCR:
- character accuracy, and exact match;
- CCPD plates on the last 6 characters, with the O→0 / I→1 rule;
- an unreadable `?` counts as wrong.

It reports human accuracy with bootstrap CIs over plates, the OCR on the same images, human minus
OCR (paired), and agreement: both right or both wrong, Cohen's κ on exact match, the per-image
accuracy correlation, and human confidence on right and on wrong readings. It is tested on fake
sheets only.

**Takeaway.** The material is ready to hand out. Example: on `img_001.png` (true-kernel CLS, a
33–43 px smear) the frozen OCR read nothing, while the plate is clearly legible to the eye.
Whether that gap is general is exactly what the study would measure. **No human result exists
yet.**

**Paths.**

| Path | Content |
|---|---|
| `human_study/INSTRUCTIONS.md` | Instructions for participants and the coordinator. |
| `human_study/answer_sheet.csv` | The answer sheet: form, order, image, and blank answer columns. |
| `human_study/images/` | The 90 images. |
| `human_study_key/answer_key.csv` | The key: truth, version, method, parameter, frozen OCR read. |
| `experiments/make_human_study.py` | Regenerates the material. |
| `experiments/score_human_study.py` | Scores the returned sheets. |

## Item 5: interactive demo

`python -m demo.app` opens a matplotlib window. It runs offline from the repository and uses the
local Tesseract.

**What you can choose:**
- the plate: synthetic, ccpd_base or captured;
- the blur: motion half-length and angle, and defocus radius;
- the BSNR;
- the restoring kernel: true, estimated, or a disc for captured plates.

**What each method's panel shows:**
- its output;
- PSNR, when a clean plate exists;
- the frozen OCR read, the confidence c, and the outcome label (correct, honest or silent).

**Parameters.** They are the frozen accuracy-best choices of the matching cell. Captured plates use
the in-domain and disc-kernel choices.

**Runs without a window:** `--save` writes a figure (`demo/README.md`). The computation path is
tested; the window was exercised under a non-interactive backend only.

**Takeaway.** This is a presentation aid, not an experiment. It produces no new numbers.

**Example.** Synthetic plate 3, half-length 8, 30°, 30 dB, true kernel:

| Image | Read |
|---|---|
| Unrestored | nothing |
| Unsharp masking | nothing |
| Wiener, CLS, RL | all correct (`UP63PP9350`) |

Captured plate 5 with the R = 4 disc: CLS gives a **silent** wrong read (c = 88).

## Runtime addendum: single-process timing of the new methods

`experiments/time_methods.py` times the methods in **one process**, after one warm-up call each,
while no other benchmark job used the CPU. The inputs are 40 test images per factor, motion groups,
with the true kernel; L0 was timed on 10 images. The table gives the median in ms, with the
interquartile range in brackets.

| Method | Setting | ×1 (96 × 336) | ×2 (48 × 168) |
|---|---|---|---|
| Wiener | K = 0.01 | 2.3 [2.0–2.5] | 0.3 |
| CLS | λ = 0.01 | 4.7 [4.3–5.0] | 0.4 |
| RL | k = 30 | 47 [42–64] | 8.2 |
| RL | k = 100 | 137 [136–139] | 26 |
| TV | k = 10 | 17 [16.5–18.4] | 3.1 |
| TV | k = 30 | 44 [41–47] | 8.6 |
| TV | k = 100 | 112 [111–129] | 28 |
| Kernel estimator: cepstrum | | 96 [38–104] | 36 |
| Kernel estimator: plate border | | 349 [284–492] | 89 |
| Kernel estimator: L0 | | 2,651 [2,501–3,117] | 861 |

**Takeaway.**
- **TV** costs about as much as RL at the same iteration count, and 10–50× more than Wiener / CLS.
- **The border estimator** is about 4× slower than the cepstrum.
- **L0** is about 28× slower than the cepstrum, and 16× slower than one OCR read (about 165 ms).
- Wiener / CLS / RL / TV / cepstrum all run at well under a second per plate; L0 does not.
- These single-process times are lower than the in-benchmark times in the sections above, which
  were measured with 17–20 parallel workers.

Table: `experiments/results/ocr/benchmark_v2/runtime_single_process.csv`.

## Item 1 addendum: TV smoothing control on the captured plates

**Question.** Is the disc-kernel TV gain on the captured plates (+8.5, Item 1) deblurring, or is it
the smoothing that any TV-regularised method gives? Item 3 showed that CLS with a delta kernel
(pure smoothing) already gains +3.7.

**Control.** TV with a **1 × 1 delta kernel** (`psf_mode = "delta"`): the same ADMM, λ grid and
iteration grid as Item 1, so it is pure TV denoising with no deblurring.
- Run on all 300 captured plates: 6,300 records, 0 errors, after a 50-plate pilot.
- The parameter is chosen on the 90 captured tuning plates, as for disc-TV.
- Disc-TV chooses among 5 radii × 21 parameters, delta-TV among 21 parameters.
- Numbers are on the 210 captured test plates; unrestored accuracy is 34.8%.

| Arm | Choice (captured tune) | Accuracy [CI] | vs unrestored | Disc-TV − this (paired) | Silent change vs unrestored |
|---|---|---|---|---|---|
| **Disc-TV** (Item 1) | R = 4, λ = 0.01, k = 10 | 43.3 [39.1, 47.3] | **+8.5 [5.4, 11.8]** | — | +0.5 [−4.8, 6.2] |
| **Delta-TV** (TV denoising) | λ = 0.03, k = 10 | 38.6 [34.0, 43.1] | +3.7 [0.9, 6.6] | **+4.8 [1.8, 7.9]** | 0.0 [−4.8, 4.3] |
| Delta-TV, parameter best on test (optimistic bound) | λ = 0.01, k = 10 | 40.0 [35.3, 44.3] | +5.2 [2.7, 7.5] | +3.3 [0.6, 6.4] | −3.8 [−8.1, 0.5] |
| Delta-CLS (Item 3, border kernel) | λ = 0.3 | 38.6 [34.0, 42.5] | +3.7 [1.7, 5.6] | +4.8 [1.9, 7.9] | +1.4 [−2.9, 5.2] |

- **Delta-TV against delta-CLS:** 0.0 [−2.6, 2.7]. The plate means are equal by coincidence
  (81.0 / 210 each). The two methods differ on 104 of the 210 plates.
- **The delta-CLS kernel** is the border estimate. It is a delta on 209 of the 210 test plates and
  a non-delta kernel on 1.
- **Delta-TV across the grid:** accuracy rises with λ up to λ = 0.01–0.03 (test 38.6–40.0% at
  k = 10) and falls at λ = 0.1 (26–29%). See `captured_tv_delta_by_param.csv`.

**Takeaway.**
- **Disc-TV clearly beats TV denoising** on the captured plates: +4.8 [1.8, 7.9] pts. It still
  wins by +3.3 [0.6, 6.4] when the delta arm is given its best parameter on the test plates.
- So the disc kernel adds something beyond smoothing. But **about 3.7 of the 8.5 pts are matched by
  smoothing alone** (TV or CLS), and the remaining gain still does not identify a radius (claim 7).
- The +8.5 should therefore be reported as **"+4.8 beyond TV denoising"** (claim 14).

**Tables:**
- `experiments/results/ocr/benchmark_v2/tv/analysis/captured_tv_delta.csv`
- `experiments/results/ocr/benchmark_v2/tv/analysis/captured_tv_delta_by_param.csv`

Script: `experiments/analyze_tv_delta.py`. Raw records (`tv/results_tv_real_delta.csv`) are in the
Drive archive.

## Status of the final-phase items (2026-12-01)

| Item | Status | Notes |
|---|---|---|
| 1. TV deconvolution | Done | Full grid and 300 captured plates. |
| 2. L0 text deblurring (Pan et al. 2014) | Done | Working before the 2 PM cut-off, so not parked. Two pilots failed on kernel centring and were fixed before the full run. |
| 3. Plate-border blur estimation | Done | Full grid and captured plates. On the captured plates it cannot work: their border is padding added after capture. |
| 4. Human legibility study | Done (materials only) | Prepared, by design not run. No human numbers exist. |
| 5. Demo | Done | Headless path tested. The interactive window was exercised only under a non-interactive matplotlib backend. |

No item was parked. Raw per-record outputs of the new runs are not in git: `tv/`, `l0/` and
`border/` results CSVs, the L0 kernels and the archived failed pilots. They are in the Drive
archive (`ujwal_results_full.tar.gz`).
