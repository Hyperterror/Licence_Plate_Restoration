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
6. **Any statement about human legibility.** The human study (Item 4) is prepared but has not been
   run. There are no human numbers. The OCR accuracies of the 90 study images describe only those
   images; they are not a new benchmark result.

---

# Final-phase additions (Items 1–5, 2026-12-01)

These sections were added after the freeze. The sections above are unchanged. New methods are new
rows; no frozen record was rerun or changed.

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
