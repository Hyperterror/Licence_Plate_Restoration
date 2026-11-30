# Steps 3, 6 and 7: blind PSF estimation, OCR and scoring (Ujwal)

Final report. Phase 6 below has only the final numbers (rerun of 2026-11-30, 300 captured plates);
`docs/RESULTS_SUMMARY.md` is the compact version for the paper and slides. Earlier steps:
`experiments/results/psf/README.md` (step 3) and `experiments/results/ocr/README.md` (step 6 gate).

---

## Pre-registration: confidence measure for Q3 (written before any OCR on degraded data)

**Status:** fixed on 2026-11-16, committed before any degraded or restored plate was passed to the
OCR. Up to this commit, OCR has only been run on clean plates (the step 6 gate). Nothing below may
change after degraded results are seen. Any deviation will be reported as a deviation.

### The three candidates (no others)

Each one is computed per line read with the frozen OCR (`ocr.config_for(source)`, `read_line`).

| Id | Name | Definition |
|---|---|---|
| (a) | `char_min` | Minimum per-character Tesseract confidence over the **scored** characters: all characters for synthetic plates, the last 6 alphanumerics for CCPD (`OCRResult.confidence`). |
| (b) | `word_min` | Minimum of Tesseract's word confidences (`OCRResult.word_confidence`). Empty read = 0. |
| (c) | `combined` | (a), but set to 0 if (b) = 0 **or** the scored read length ≠ the expected length. |

Expected length is 10 for synthetic plates (`AA00AA0000`) and 6 for CCPD. "Scored read length"
means the length of the string that is scored, after normalisation, the CCPD last-6 rule and the
CCPD O→0 / I→1 format rule. For CCPD it is therefore less than 6 exactly when fewer than 6
alphanumerics were read.

### Selection data

- **Tuning split only** (`experiments/results/splits.csv`, 315 plates).
- Every row of the degraded grid (`degraded.csv`) for those plates: all sources (synthetic,
  ccpd_base, ccpd_blur), both downsample factors and all four BSNRs, giving 315 × 8 = 2520 reads.
- Images are read as degraded, **without restoration** (Phase 5 has no restoration arm).

### Criterion

- **Event:** exact match of the scored prediction with the truth (CCPD: last 6 with the format
  rule).
- **Predicted probability:** confidence / 100.
- **Expected calibration error (ECE):** 10 equal-width bins on [0, 1]; the last bin is closed so
  that 1.0 is included.
  `ECE = Σ_b (n_b / N) · |accuracy_b − mean confidence_b|`.
- ECE is pooled over all 2520 tuning reads. **The lowest ECE wins.** On an exact tie, the earlier
  candidate in the order (a), (b), (c) wins.

### Reported on the test split (Phase 5)

For all three candidates (the choice itself uses tuning only):

- ECE, pooled and per source × factor;
- reliability-diagram data;
- outcome counts (correct / honest / silent) at τ ∈ {50, 70, 85}, with τ = 70 the primary value
  fixed in advance.

The chosen candidate becomes `line_conf` in Phase 6.

### Known limitation, stated in advance

Without restoration most degraded reads will be wrong, so the tuning data is weighted towards
failures. A measure that is well calibrated here may be less so on restored plates, where more
reads succeed. Phase 6 will report the chosen measure's ECE on restored plates as well. It will
**not** re-select.

---

## Fixed rules adopted after the step 6 gate

- **CCPD format rule.** Mainland plates never use the letters I or O after the first character. In
  the CCPD scored string (last 6 alphanumerics), O→0 and I→1 are applied at positions 2–6. The rule
  is applied identically to every method and to the clean baseline. Clean CCPD is reported with and
  without it in `experiments/results/ocr/README.md`.
- **CCPD ceiling.** Clean CCPD accuracy is the ceiling. Each CCPD result in Phase 6 is reported as
  three numbers: absolute accuracy, the clean ceiling, and the fraction of the gap recovered,
  `(method − degraded) / (clean − degraded)`.
- **Confusion analysis.** Each method's confusion matrix is shown next to the clean-plate one, with
  the change, so that Tesseract's own look-alike errors are not attributed to restoration.
- **RL iterations.** k ∈ {1, 3, 5, 10, 20, 30, 50, 100}, each run separately: chaining through
  `initial_estimate` does not reproduce the default `clip_intermediate=False` run (see the OCR
  README). Switch to `snapshots=` if Ashish adds it.

---

## Q3 result: confidence choice (Phase 5, after the pre-registration above)

Script: `experiments/run_confidence_selection.py`. It reads all 8400 degraded images, without
restoration, with the frozen OCR and the format rule. Selection used the 2520 tuning reads only.
There were no deviations from the pre-registration.

### Selection (tuning split, pooled ECE)

| Candidate | Tune ECE | Test ECE |
|---|---|---|
| (a) `char_min` | 0.434 | 0.427 |
| (b) `word_min` | 0.100 | **0.082** |
| (c) `combined` | **0.094** | 0.089 |

**Selected: (c) `combined`** (lowest tuning ECE). It is `line_conf` from Phase 6 on.

**On test, (b) edged (c)** (ECE 0.082 against 0.089). We kept (c), as the pre-registration
requires the choice to be made on tuning data. The two are close and swap order between splits, so
neither is clearly better calibrated overall.

### Test split, per source × factor (ECE)

| Source | Factor | (a) | (b) | (c) | Exact-match rate, no restoration |
|---|---|---|---|---|---|
| synthetic | ×1 | 0.306 | 0.054 | 0.043 | 22.3% |
| synthetic | ×2 | 0.306 | 0.051 | 0.041 | 22.7% |
| ccpd_base | ×1 | 0.603 | 0.151 | 0.160 | 13.9% |
| ccpd_base | ×2 | 0.599 | 0.144 | 0.172 | 13.8% |
| ccpd_blur | ×1 | 0.539 | 0.062 | 0.006 | 0.0% |
| ccpd_blur | ×2 | 0.515 | 0.070 | 0.045 | 2.1% |

### What the three measures do (test split)

- **(a) `char_min` is over-confident and should not be used.** It gives ≥ 70 to 1875 of 3360
  synthetic reads, of which only 40% are exact; on CCPD, only 12%. Tesseract's per-character
  certainty stays high on blurred glyphs that it misreads.
- **(b) `word_min` is accurate when it is high, but almost never high on CCPD.**
  - P(exact | ≥ 70) is 0.95 on synthetic.
  - On CCPD it reaches ≥ 70 on only 30 of 2520 reads, and on only 4.8% of the correct ones (the
    province-glyph problem).
  - Its low ECE comes largely from CCPD reads that are both wrong and scored 0.
- **(c) `combined` works on both sources.**
  - Synthetic: P(exact | ≥ 70) is 0.83, and 98.9% of correct reads get ≥ 70.
  - CCPD: P(exact | ≥ 70) is only 0.37, and 44.6% of correct reads get ≥ 70. CCPD wrong reads of
    the right length are often confident.
- **(c) is effectively binary.** Every value is either 0 or ≥ 80. In practice it says either
  "Tesseract flagged this read" (word confidence 0, or wrong length) or "Tesseract raised no flag".
  A **silent** failure therefore means **a wrong read with no warning from Tesseract**. The 0.8–0.9
  bin is over-confident (accuracy
  0.215 at mean confidence 0.879), the 0.9–1.0 bin has accuracy 0.771 at mean confidence 0.969, and 4.0% of the 4596 reads scored 0 are in fact exact.

### Outcomes on test (`combined`, τ = 70), reported per source

τ = 70 is the primary threshold. The τ ∈ {50, 70, 85} sensitivity table is flat, because
`combined` has no values between 0 and 80, so no threshold in that range moves a single read.

| Source | Factor | Reads | Correct | Honest | Silent |
|---|---|---|---|---|---|
| synthetic | ×1 | 1680 | 375 | 1223 | 82 (4.9%) |
| synthetic | ×2 | 1680 | 382 | 1221 | 77 (4.6%) |
| ccpd_base | ×1 | 1120 | 156 | 857 | 107 (9.6%) |
| ccpd_base | ×2 | 1120 | 155 | 842 | 123 (11.0%) |
| ccpd_blur | ×1 | 140 | 0 | 139 | 1 |
| ccpd_blur | ×2 | 140 | 3 | 132 | 5 |

**How Q3 is reported from here on:**

- Per source, never pooled.
- **CCPD is over-confident even unrestored.** Of its confident reads, only 37% are exact. So for
  CCPD, every method's silent rate is reported as a **change against this unrestored baseline**,
  not as an absolute number.
- The **main Q3 conclusions come from the synthetic plates.**

### Caveat (as pre-registered)

These are unrestored reads, so 82% of them fail. Phase 6 will report the ECE of `combined` on
restored plates without re-selecting.

## Phase 6: restoration benchmark, final results

All numbers in this section come from the single final rerun (2026-11-30). It applies every
correction from the code review, listed at the end of this section. No number from the earlier v1
run is kept. `docs/RESULTS_SUMMARY.md` gives the same headlines in compact form, for writing the
paper and slides.

**Setup**
- **Grid.** 1050 plates × 8 degradations = 8400 degraded images. Every method runs with the true
  kernel and with the estimated kernel over the extended grids:
  - ε, K and λ ∈ {1e-5 … 1}, with 0.3 and 1 added;
  - RL k ∈ {1, 3, 5, 10, 20, 30, 50, 100, 200}, plus k = 300 and 500 on smears ≥ 13 px;
  - unsharp masking as a PSF-free baseline.

  That gives 642,064 grid records with 0 errors (`run_info.json`).
- **Captured plates.** 300 ccpd_blur plates (13,500 records):
  - the original 50, keeping their ids and split;
  - 250 new plates drawn with seed 20261130, loaded with `ccpd_loader`. None failed to load, so none
    were skipped.
  - Split: 90 tuning plates and 210 test plates.
- **Parameter selection.** Parameters are selected on the 315 tuning plates, per group
  (pure_motion, mixed, none, pure_defocus). A group is pooled with its sibling only when it has
  fewer than 10 tuning plates; in practice only none and pure_defocus are pooled. No selection cell
  needed a fallback.
- **Reporting.** Every number is on test plates unless it says otherwise. CIs are 95% bootstrap
  over plates (1000 resamples); differences use a paired bootstrap.
- **Two terms used throughout.** The *true kernel* is the stored degradation PSF. The *estimated
  kernel* comes from the blind estimator. The ×2 true kernel is an approximate oracle (see the
  corrections below).
- **Headline population.** The motion groups (pure_motion and mixed), all four BSNRs and both
  downsample factors. That is 397 synthetic and 267 ccpd_base test plates. Unrestored accuracy on
  the same plates is 27.7% (synthetic) and 32.4% (ccpd_base).
  - Accuracy is character accuracy, in % or in points (pts).
  - Source: `experiments/results/ocr/benchmark_v2/analysis/headlines.csv`.
- **Outputs.** `experiments/results/ocr/benchmark_v2/`. `analysis/results_selected.csv.gz` is
  committed. The raw `results.csv` is in the Drive archive.

### Q1: does the PSNR-best parameter also maximise OCR accuracy?

Yes, to within 2 pts. The table shows the accuracy lost by choosing each parameter on PSNR instead
of on accuracy (true kernel, paired CI).

| Source | Method | Accuracy-best | PSNR-best | Accuracy lost [CI] | Cells where the picks differ | PSNR gained by PSNR tuning |
|---|---|---|---|---|---|---|
| synthetic | inverse | 84.7 | 83.1 | 1.7 [1.2, 2.2] | 12.5% | 0.27 dB |
| synthetic | Wiener | 89.3 | 88.6 | 0.7 [0.1, 1.3] | 12.5% | 0.36 dB |
| synthetic | CLS | 89.9 | 89.5 | 0.4 [−0.0, 0.8] | 11.3% | 0.13 dB |
| synthetic | RL | 62.5 | 61.4 | 1.2 [−0.1, 2.5] | 33.8% | 0.35 dB |
| ccpd_base | inverse | 71.9 | 70.1 | 1.8 [0.7, 2.9] | 37.5% | 1.03 dB |
| ccpd_base | Wiener | 74.0 | 74.3 | −0.3 [−1.3, 0.7] | 33.8% | 0.77 dB |
| ccpd_base | CLS | 72.3 | 71.6 | 0.7 [0.0, 1.4] | 32.5% | 0.27 dB |
| ccpd_base | RL | 77.2 | 77.1 | 0.1 [−0.5, 0.7] | 48.8% | 0.13 dB |

- The loss is significant for inverse, synthetic Wiener and ccpd CLS, but at most 1.8 pts.
- The largest single-cell loss is 8.3 [5.1, 11.5] pts, for estimated-kernel Wiener on synthetic
  mixed blur at ×1 (`psnr_tuning_loss.csv`).
- PSNR is a good proxy for choosing a filter's *strength*. It is not a good proxy for choosing
  *between methods*: RL is the weakest true-kernel method on synthetic plates and the strongest on
  CCPD, which PSNR does not show (see RL against iterations).

### Q2: what does estimating the kernel cost?

The gap is true-kernel accuracy minus estimated-kernel accuracy, in pts with paired CIs. The
primary measure compares the two arms **at matched parameters**, at either arm's own choice:
- at the true-kernel arm's parameter, the gap is an upper bound on the cost;
- at the estimated-kernel arm's parameter, it is a lower bound;
- the separately tuned gap is secondary.

| Source | Method | True kernel, accuracy-best | Estimated kernel, accuracy-best | Gap, separately tuned | Gap at the true-kernel parameter | Gap at the estimated-kernel parameter |
|---|---|---|---|---|---|---|
| synthetic | inverse | 84.7 | 60.7 | 24.0 [21.4, 26.6] | 31.5 [28.6, 34.4] | 17.0 [14.5, 19.6] |
| synthetic | Wiener | 89.3 | 63.2 | 26.1 [23.4, 28.8] | 36.8 [33.8, 39.9] | 15.8 [13.3, 18.4] |
| synthetic | CLS | 89.9 | 61.3 | 28.6 [25.8, 31.6] | 38.3 [35.2, 41.4] | 18.8 [16.1, 21.8] |
| synthetic | RL | 62.5 | 55.3 | 7.2 [4.7, 9.5] | 13.1 [10.3, 15.9] | 2.8 [0.8, 4.7] |
| ccpd_base | inverse | 71.9 | 57.8 | 14.2 [11.7, 16.7] | 18.2 [15.4, 21.2] | 12.5 [10.1, 15.2] |
| ccpd_base | Wiener | 74.0 | 60.7 | 13.3 [10.5, 16.2] | 21.6 [18.7, 24.5] | 10.5 [8.1, 12.8] |
| ccpd_base | CLS | 72.3 | 55.4 | 16.9 [14.1, 19.9] | 23.1 [20.2, 26.2] | 15.2 [12.7, 18.1] |
| ccpd_base | RL | 77.2 | 67.5 | 9.7 [7.8, 11.5] | 16.8 [14.1, 19.5] | 5.8 [4.1, 7.3] |

**×1 (exact true kernel) and ×2 (approximate true kernel), matched gaps:**

| Source | Method | ×1, at the true-kernel parameter | ×1, at the estimated-kernel parameter | ×2, at the true-kernel parameter | ×2, at the estimated-kernel parameter |
|---|---|---|---|---|---|
| synthetic | inverse | 27.1 [23.8, 30.4] | 10.5 [7.6, 13.3] | 35.9 [32.6, 39.5] | 23.6 [20.5, 26.9] |
| synthetic | Wiener | 34.5 [31.0, 37.8] | 11.1 [8.0, 14.1] | 39.2 [35.8, 42.7] | 20.5 [17.6, 23.7] |
| synthetic | CLS | 29.9 [26.4, 33.6] | 12.3 [9.1, 15.5] | 46.6 [42.6, 50.6] | 25.3 [21.9, 29.0] |
| synthetic | RL | 5.7 [2.5, 8.6] | −0.8 [−3.2, 1.2] | 20.6 [17.1, 24.4] | 6.4 [3.7, 9.4] |
| ccpd_base | inverse | 12.3 [9.4, 15.3] | 8.6 [6.1, 11.3] | 24.2 [20.6, 27.9] | 16.4 [13.3, 19.9] |
| ccpd_base | Wiener | 16.2 [13.3, 19.2] | 6.3 [4.0, 8.7] | 27.0 [23.5, 30.5] | 14.7 [11.5, 17.9] |
| ccpd_base | CLS | 16.8 [13.9, 20.2] | 11.2 [8.4, 14.4] | 29.3 [25.7, 33.2] | 19.2 [16.2, 22.6] |
| ccpd_base | RL | 11.6 [8.9, 14.5] | 3.6 [1.9, 5.4] | 22.1 [18.8, 25.5] | 7.9 [5.8, 10.0] |

**By group** (×1, matched at the true-kernel parameter; `e4_oracle_blind_matched.csv`):
- **Mixed blur costs much more than pure motion.**
  - Synthetic mixed: 33–42 pts for the linear filters, 6.5 for RL.
  - Synthetic pure motion: 2–8 pts.
  - ccpd_base: 13–18 pts on mixed against 4–11 on pure motion.
- **On synthetic pure motion at 40 dB, the true kernel is better, not worse.** The gap at the
  true-kernel parameter is:

  | Method | Gap |
  |---|---|
  | Wiener | +6.0 [1.2, 12.0] |
  | CLS | +5.9 [1.2, 11.7] |
  | inverse | +5.7 [1.2, 11.0] |
  | RL | +2.8 [−1.9, 7.7] |

  This settles the retracted v1 claim that the estimated kernel beats the true one.

**none and pure_defocus**, reported separately (×1, accuracy-best). The estimator always returns a
motion kernel, so the estimated-kernel linear filters wreck plates that were already readable:

| Group | Unrestored | Estimated-kernel linear filters | Estimated-kernel RL | True kernel |
|---|---|---|---|---|
| synthetic none (4 plates) | 100% | 45–58% | 100% | 100% |
| synthetic pure_defocus (19 plates) | 85.9% | 47–58% | 87.1% | 97–100% |
| ccpd_base none (3 plates) | 79.2% | 39–61% | 80.6% | 79.2% |
| ccpd_base pure_defocus (10 plates) | 88.8% | 35–53% | 84.6% | 86–89% |

Estimated-kernel RL survives these groups because tuning picks k = 1 in 21 of its 24 cells (k = 3 in 2, k = 10 in 1).

### Q3: does restoration create silent failures?

A silent failure is a wrong read that Tesseract does not flag: confidence (c) ≥ 70. The table gives
the silent rate, and its change against unrestored reads of the same images in pts with a paired CI.
CCPD is over-confident even unrestored, so for CCPD only the change is interpreted.

| Arm | inverse | Wiener | CLS | RL |
|---|---|---|---|---|
| synthetic unrestored | 4.9% | | | |
| synthetic, true kernel | 3.8%, −1.1 [−2.8, 0.7] | 3.2%, −1.7 [−3.3, 0.1] | 2.4%, **−2.5 [−4.2, −0.7]** | 5.4%, +0.4 [−1.4, 2.2] |
| synthetic, estimated kernel | 9.2%, **+4.3 [2.2, 6.4]** | 9.6%, **+4.7 [2.6, 6.8]** | 10.7%, **+5.8 [3.9, 7.8]** | 8.5%, **+3.6 [1.8, 5.4]** |
| ccpd_base unrestored | 10.8% | | | |
| ccpd_base, true kernel | 14.8%, **+4.1 [0.1, 7.9]** | 14.9%, **+4.2 [0.1, 8.4]** | 18.8%, **+8.0 [3.4, 12.7]** | 17.7%, **+6.9 [2.5, 11.3]** |
| ccpd_base, estimated kernel | 17.6%, **+6.8 [2.9, 10.3]** | 22.5%, **+11.8 [7.6, 15.9]** | 20.1%, **+9.4 [5.3, 13.3]** | 21.1%, **+10.3 [6.3, 14.3]** |

Unsharp masking: synthetic 8.4%, **+3.5 [1.9, 5.2]**; ccpd_base 10.9%, +0.1 [−2.2, 2.3].

- **With the true kernel on synthetic plates, restoration does not add silent failures.** CLS
  reduces them; the others are within noise.
- **With the estimated kernel, every method adds 3.6–5.8 pts on synthetic and 6.8–11.8 pts on CCPD.**
  This is the practical case.
- **On CCPD, every arm adds silent failures**, even with the true kernel.
- **Calibration.** ECE of (c), not re-selected, over motion-group cells:

  | Source | Unrestored (Phase 5) | True-kernel linear filters | Estimated-kernel arms | RL |
  |---|---|---|---|---|
  | synthetic | 0.04 | 0.011–0.064 | 0.013–0.134 | 0.066–0.116 |
  | ccpd_base | 0.15–0.17 | | 0.19–0.48 (all restored arms) | |

**Mechanism.** These are hypotheses, consistent with the rates above but not tested separately.
- Restoration turns honest failures (an unreadable smear that Tesseract scores 0) into full-length,
  sharp reads, and some of them have a wrong glyph.
- RL is multiplicative and pushes edges towards a near-binary image, so its mistakes look like clean
  glyphs.
- With an imperfect kernel, the leftover blur is resolved into crisp but wrong strokes.

### Unsharp masking (PSF-free baseline)

| Source | Unsharp accuracy | Unsharp − unrestored | True kernel − unsharp | Estimated kernel − unsharp |
|---|---|---|---|---|
| synthetic | 33.0 [29.5, 36.3] | **+5.3 [3.8, 7.0]** | inverse 51.7 [48.1, 54.9], Wiener 56.3 [53.0, 59.5], CLS 56.9 [53.5, 60.2], RL 29.5 [25.9, 32.8] | inverse 27.7 [22.9, 32.1], Wiener 30.2 [25.7, 34.3], CLS 28.3 [24.0, 32.3], RL 22.3 [19.0, 25.5] |
| ccpd_base | 32.1 [27.9, 36.3] | −0.2 [−1.1, 0.6] | inverse 39.8 [35.9, 43.8], Wiener 41.9 [38.0, 46.0], CLS 40.2 [36.3, 44.0], RL 45.1 [41.2, 49.2] | inverse 25.6 [20.7, 30.4], Wiener 28.6 [23.7, 33.2], CLS 23.3 [18.2, 28.1], RL 35.4 [31.3, 39.3] |

Deconvolution beats PSF-free sharpening by a wide margin on the grid, even with the estimated kernel.
On the captured plates, unsharp masking is neutral (next section).

### Real blur: 300 captured ccpd_blur plates

The captured plates are restored with the estimated kernel only, with no extra degradation.
- Accuracy is the character accuracy of the last 6 characters, with the format rule.
- *Transfer* means a parameter chosen on ccpd_base tuning plates (estimated kernel, ×1, motion
  groups). *In-domain* means one chosen on the 90 ccpd_blur tuning plates.
- For every method, the transfer PSNR-best and accuracy-best picks coincide, except inverse
  (ε = 0.3 and 0.1) and unsharp.
- Source: `real_blur.csv`, `real_blur_choices.csv`.

**Test plates (210)**

| Method | Parameter | Accuracy [CI] | Change vs unrestored [CI] | Silent rate |
|---|---|---|---|---|
| **unrestored** | — | **34.8 [30.6, 38.8]** | — | 12.4% |
| inverse | ε = 0.1 (transfer) | 3.6 [2.6, 4.7] | −31.3 [−35.2, −27.0] | 3.3% |
| inverse | ε = 1 (in-domain) | 21.9 [18.2, 25.8] | −12.9 [−16.6, −9.2] | 5.7% |
| Wiener | K = 0.01 (transfer) | 9.0 [7.0, 11.3] | −25.8 [−29.8, −21.5] | 5.7% |
| Wiener | K = 0.3 (in-domain) | 25.1 [21.0, 29.2] | −9.8 [−13.3, −6.2] | 7.6% |
| CLS | λ = 0.1 (transfer) | 11.7 [9.3, 14.1] | −23.2 [−27.5, −18.8] | 6.2% |
| CLS | λ = 1 (in-domain) | 22.6 [18.7, 26.4] | −12.2 [−16.4, −8.2] | 6.7% |
| RL | k = 100 (transfer) | 8.6 [6.7, 10.8] | −26.3 [−30.4, −22.4] | 5.2% |
| RL | k = 1 (in-domain) | 36.7 [32.7, 40.9] | +1.8 [−0.4, 4.1] | 10.5% |
| unsharp | transfer accuracy-best | 34.0 [30.2, 37.8] | −0.9 [−3.0, 1.3] | 9.5% |
| unsharp | in-domain | 35.4 [31.6, 39.4] | +0.6 [−1.3, 2.9] | 11.0% |

All 300 plates, unrestored 35.4 [32.0, 38.7]:
- every transfer pick loses 24–32 pts;
- in-domain RL k = 1 gives +1.4 [−0.4, 3.5].

**Transfer loss** (in-domain minus transfer, test, paired):

| Method | Transfer loss |
|---|---|
| RL | 28.1 [23.8, 32.2] |
| inverse | 18.3 [14.5, 22.1] |
| Wiener | 16.0 [12.1, 19.8] |
| CLS | 11.0 [7.9, 14.4] |

**Reading**
- **Transfer from the synthetic grid to real blur fails.** Every motion-kernel deconvolution tuned on
  ccpd_base makes the captured plates worse, by 23–31 pts.
- **Tuning on the captured plates themselves does not rescue the linear filters.** They still lose
  10–13 pts.
- **No method significantly beats doing nothing.** The best is RL with one iteration, almost no
  deconvolution: +1.8 [−0.4, 4.1].
- The in-domain picks sit at the most heavily regularised end of each grid (ε = 1, λ = 1, RL k = 1).
  The linear-motion kernel the estimator returns does not describe captured CCPD blur.
- Silent rates *fall* for the deconvolution picks (3–8%, except RL k = 1 at 10.5%), but only because the restored reads collapse into flagged garbage.

**Disk-kernel check** (`real_disk/disk_check.csv`, `disk_tune_by_radius.csv`). Is the captured blur
closer to defocus? Each plate was restored with a disc PSF of radius R ∈ {1, 1.5, 2, 3, 4} by Wiener,
CLS and RL over the same grids. (R, parameter) was chosen per method on the 90 tuning plates, by
highest mean accuracy, and reported on the 210 test plates:

| Method | R | Parameter | Tuning accuracy | Test accuracy [CI] | Change vs unrestored (34.8) [CI] | Silent rate |
|---|---|---|---|---|---|---|
| Wiener | 4 | K = 0.3 | 40.7 | 38.6 [34.5, 42.8] | **+3.7 [1.3, 6.3]** | 14.3% |
| CLS | 4 | λ = 1 | 39.8 | 41.0 [37.0, 44.8] | **+6.1 [3.4, 8.7]** | 13.8% |
| RL | 3 | k = 1 | 36.3 | 36.8 [33.1, 40.8] | +2.0 [−0.4, 4.2] | 15.2% |

Tuning accuracy by radius, at each method's best parameter for that radius:

| R | Wiener | CLS | RL |
|---|---|---|---|
| 1 | 37.6 | 38.9 | 35.7 |
| 1.5 | 35.2 | 38.1 | 35.4 |
| 2 | 38.0 | 36.7 | 35.7 |
| 3 | 37.8 | 38.0 | 36.3 |
| 4 | 40.7 | 39.8 | 36.3 |

- **A disc kernel gives a small, significant gain** with CLS (+6.1) and Wiener (+3.7). The
  motion-kernel estimate gives losses of 10–31 pts.
- **Caveat: this is mild deblurring, and the radius is not identified.**
  - The chosen settings are again the most heavily regularised ones (λ = 1, K = 0.3, k = 1).
  - Tuning accuracy varies by only 3–5 pts across R = 1–4, with no clear peak; R = 4 is the edge of
    the radius grid.
  - So the result says that heavily regularised isotropic deblurring helps a little. It does
    **not** say the plates are defocused by a particular radius.
- The silent rate rises slightly with the disc kernel (13.8–15.2% against 12.4% unrestored).

### E5: sensitivity to a wrong kernel (×1, pure motion, test)

At each method's selected parameter, each kernel parameter is perturbed one at a time. The table
gives the change in accuracy against the correct kernel, in pts (`e5/e5_tradeoff.csv`).

| Source | Method | Parameter from | Correct kernel | Half-length ±1 | ±2 | Angle ±5° |
|---|---|---|---|---|---|---|
| synthetic | Wiener | true-kernel arm | 96.5 | −47.9 | −77.7 | −53.1 |
| synthetic | Wiener | estimated-kernel arm | 99.8 | −48.0 | −76.5 | −55.9 |
| synthetic | CLS | true-kernel arm | 99.5 | −77.2 | −89.4 | −65.8 |
| synthetic | CLS | estimated-kernel arm | 99.0 | −73.1 | −82.8 | −64.5 |
| synthetic | RL | true-kernel arm | 88.9 | −41.0 | −57.8 | −44.7 |
| synthetic | RL | estimated-kernel arm | 89.2 | −38.9 | −57.8 | −43.4 |
| ccpd_base | Wiener | true-kernel arm | 81.6 | −15.8 | −39.4 | −15.3 |
| ccpd_base | Wiener | estimated-kernel arm | 81.8 | −23.2 | −41.4 | −18.6 |
| ccpd_base | CLS | true-kernel arm | 80.1 | −31.0 | −55.4 | −20.4 |
| ccpd_base | CLS | estimated-kernel arm | 80.1 | −28.7 | −52.3 | −19.6 |
| ccpd_base | RL | true-kernel arm | 79.7 | −8.4 | −28.7 | −12.3 |
| ccpd_base | RL | estimated-kernel arm | 79.9 | −9.5 | −29.3 | −12.8 |

**Wiener at fixed K** (`e5/e5_fixed_k_tradeoff.csv`, `e5_fixed_k_curves.csv`). The two arms above
mostly pick the same parameter, so they cannot show the regularisation trade-off. Fixing K does:

| Source | K | Correct kernel [CI] | Half-length ±1 [CI] | ±2 | ±5 | Angle ±5° | Angle ±15° |
|---|---|---|---|---|---|---|---|
| synthetic | 1e-4 | 72.8 [68.8, 76.4] | −48.7 [−56.7, −40.2] | −64.0 | −63.9 | −43.0 | −61.0 |
| synthetic | 1e-3 | **99.9** [99.8, 100] | −56.6 [−73.4, −37.8] | −76.1 | −89.8 | −57.4 | −81.1 |
| synthetic | 1e-2 | 85.2 [78.2, 91.2] | −24.6 [−37.0, −13.5] | −64.9 | −71.7 | −30.6 | −59.7 |
| synthetic | 1e-1 | 42.3 [33.8, 50.6] | **−1.0 [−6.2, 4.7]** | −11.9 | −23.5 | −2.6 | −12.7 |
| ccpd_base | 1e-4 | 63.8 [53.0, 73.7] | −35.9 [−51.0, −20.7] | −49.5 | −48.4 | −25.3 | −36.9 |
| ccpd_base | 1e-3 | 78.5 [68.7, 86.8] | −18.3 [−26.2, −10.7] | −54.9 | −64.3 | −21.3 | −42.7 |
| ccpd_base | 1e-2 | **81.9** [75.5, 87.7] | −9.0 [−14.9, −4.2] | −30.0 | −63.2 | −13.8 | −44.1 |
| ccpd_base | 1e-1 | 52.7 [40.5, 64.1] | **−1.6 [−5.3, 1.3]** | −6.4 | −21.7 | −5.1 | −13.0 |

(The ±1 CI is the widest of the + and − sides.)

- **Robustness is bought with peak accuracy.** The K that is best with the correct kernel loses
  the most when the kernel is wrong by one pixel. K = 0.1 is almost insensitive to a ±1 px error but
  reaches only 42–53% with the correct kernel.
- **How often the estimator is inside the tolerance** (`e5_tolerance.csv`). The tolerance is the
  largest error that costs less than 5 pts.
  - Synthetic: half-length is exact on 92% of images. The angle tolerance is below the smallest
    perturbation tried, and the median angle error is 0.27°.
  - ccpd_base: the length is within tolerance on 73% of images and the angle (±2°) on 76%.

### E9: accuracy by smear and noise (×1, motion groups, test)

Accuracy (%) by smear band and BSNR. Each cell is the mean over the test plates in that
cell; `e9_heatmap.csv` has no CIs and gives the plate count per cell. The arms shown are the best
method for each arm: true-kernel Wiener and estimated-kernel CLS on synthetic, RL for both arms on
ccpd_base.

| Source, arm | BSNR | 3–5 px | 7–11 | 13–21 | 23–31 | 33–43 |
|---|---|---|---|---|---|---|
| synthetic, unrestored | 20 dB | 82 | 55 | 28 | 7 | 2 |
| synthetic, unrestored | 40 dB | 95 | 89 | 27 | 7 | 2 |
| synthetic, true-kernel Wiener | 20 dB | 100 | 90 | 78 | 70 | 58 |
| synthetic, true-kernel Wiener | 40 dB | 100 | 100 | 100 | 100 | 96 |
| synthetic, estimated-kernel CLS | 20 dB | 64 | 85 | 71 | 59 | 46 |
| synthetic, estimated-kernel CLS | 40 dB | 68 | 90 | 76 | 75 | 67 |
| ccpd_base, unrestored | 20 dB | 89 | 85 | 43 | 8 | 6 |
| ccpd_base, unrestored | 40 dB | 89 | 87 | 44 | 11 | 6 |
| ccpd_base, true-kernel RL | 20 dB | 89 | 89 | 81 | 80 | 62 |
| ccpd_base, true-kernel RL | 40 dB | 91 | 92 | 86 | 86 | 61 |
| ccpd_base, estimated-kernel RL | 20 dB | 90 | 80 | 73 | 70 | 51 |
| ccpd_base, estimated-kernel RL | 40 dB | 89 | 74 | 84 | 75 | 60 |

- **Restoration's gain grows with the smear.**
  - On 3–11 px smears there is little to gain.
  - On 33–43 px smears, synthetic plates rise from 2% unrestored to 58–96% with the true kernel and
    to 46–67% with the estimated one.
- **Noise matters most for the true-kernel linear filters**: 58% at 20 dB against 96% at 40 dB, on
  the longest smears.
- **On synthetic 3–5 px smears, estimated-kernel CLS is worse than doing nothing** (64–68% against
  82–95%). The estimate is too long, so CLS deconvolves blur that is not there.

### E11: confidence-gated restoration

The gate restores only when the estimator's stripe confidence t ≥ threshold; otherwise the plate is
left unrestored (variant A). The threshold is chosen on tuning plates per source, factor and method
(`e11_thresholds.csv`). The table covers all groups, estimated kernel, at the accuracy-best parameter, on test plates
(420 synthetic and 280 ccpd_base).

| Source | Factor | Method | Ungated | Gated | Gated − ungated [CI] | Share restored | Silent change, gated vs ungated |
|---|---|---|---|---|---|---|---|
| synthetic | ×1 | inverse | 60.3 | 61.9 | +1.6 [0.6, 2.7] | 84% | −0.2 |
| synthetic | ×1 | Wiener | 65.3 | 64.8 | −0.5 [−1.5, 0.6] | 87% | −1.0 [−1.7, −0.2] |
| synthetic | ×1 | CLS | 66.6 | 65.9 | −0.7 [−1.7, 0.5] | 89% | −0.3 |
| synthetic | ×1 | RL | 58.3 | 58.5 | +0.1 [−0.2, 0.4] | 99% | +0.1 |
| synthetic | ×2 | inverse | 59.5 | 63.4 | +3.8 [2.2, 5.6] | 79% | −1.3 [−2.5, −0.1] |
| synthetic | ×2 | Wiener | 60.1 | 62.7 | +2.7 [1.1, 4.4] | 80% | −1.5 [−2.9, −0.4] |
| synthetic | ×2 | CLS | 53.9 | 56.6 | +2.7 [0.8, 4.6] | 80% | −1.1 [−2.1, −0.2] |
| synthetic | ×2 | RL | 55.8 | 56.1 | +0.3 [0.0, 0.7] | 96% | +0.1 |
| ccpd_base | ×1 | inverse | 62.8 | 65.1 | +2.2 [0.5, 4.1] | 77% | +0.2 |
| ccpd_base | ×1 | Wiener | 65.4 | 66.6 | +1.2 [0.2, 2.4] | 90% | −0.3 |
| ccpd_base | ×1 | CLS | 59.1 | 61.9 | +2.9 [0.8, 5.0] | 77% | −0.1 |
| ccpd_base | ×1 | RL | 71.2 | 71.2 | 0.0 [−0.6, 0.7] | 90% | −0.2 |
| ccpd_base | ×2 | inverse | 51.3 | 55.0 | +3.8 [2.0, 5.7] | 84% | +2.0 [0.3, 3.9] |
| ccpd_base | ×2 | Wiener | 54.4 | 58.1 | +3.7 [2.1, 5.5] | 84% | +0.4 |
| ccpd_base | ×2 | CLS | 49.8 | 53.8 | +3.9 [2.3, 6.0] | 84% | −0.5 |
| ccpd_base | ×2 | RL | 65.3 | 65.6 | +0.2 [−0.3, 0.9] | 91% | +0.6 |

**On the 300 captured plates**, the ccpd_base threshold transfers (t = 1.86 for inverse and CLS,
1.68 for Wiener and RL). On the 210 test plates:

| Method | Gated | Gated − unrestored [CI] | Share restored | Silent, gated |
|---|---|---|---|---|
| inverse | 10.2 | −24.6 [−28.9, −20.7] | 76% | 5.2% |
| Wiener | 11.6 | −23.3 [−27.3, −19.1] | 89% | 6.2% |
| CLS | 16.8 | −18.0 [−22.1, −14.4] | 76% | 8.6% |
| RL | 11.0 | −23.9 [−28.0, −20.1] | 89% | 6.2% |

- **On the grid, the gate is a small, safe gain.** It adds 0–4 pts, mostly at ×2 and for the linear
  filters, and never increases silent failures significantly except for ccpd ×2 inverse (+2.0).
- **On the captured plates, it does not stop the damage.** The estimator is confident on 76–89% of
  them, so most still get restored with the wrong kernel. The stripe confidence does not detect
  that the motion model is wrong.

### E12: self-tuning by OCR confidence (no clean reference)

For each image and method, the parameter with the highest (c) is picked. Ties go to the higher word
confidence, then to the lower regularisation. The rule is compared with accuracy-best (chosen on
tuning plates), unrestored, and a per-plate oracle (the best parameter per image). All groups,
test plates.

| Source | Factor | Kernel | Method | Self-tuned | Accuracy-best | Self − accuracy-best [CI] | Per-plate oracle | Silent: self / accuracy-best | Same pick as accuracy-best |
|---|---|---|---|---|---|---|---|---|---|
| synthetic | ×1 | estimated | inverse | 74.0 | 60.3 | +13.7 [11.6, 15.6] | 78.8 | 10.3% / 7.3% | 37% |
| synthetic | ×1 | estimated | Wiener | 80.4 | 65.3 | +15.2 [13.2, 17.3] | 85.6 | 13.1% / 7.7% | 27% |
| synthetic | ×1 | estimated | CLS | 83.3 | 66.6 | +16.7 [14.1, 19.3] | 86.8 | 12.7% / 7.7% | 22% |
| synthetic | ×1 | estimated | RL | 79.4 | 58.3 | +21.1 [18.8, 23.4] | 85.4 | 17.3% / 7.3% | 27% |
| synthetic | ×1 | true | inverse | 87.3 | 82.7 | +4.6 [3.5, 5.7] | 90.1 | 5.3% / 2.3% | 54% |
| synthetic | ×1 | true | Wiener | 94.0 | 88.6 | +5.4 [4.4, 6.6] | 96.0 | 4.0% / 2.1% | 42% |
| synthetic | ×1 | true | CLS | 95.8 | 87.7 | +8.1 [6.4, 10.0] | 97.2 | 7.0% / 1.3% | 31% |
| synthetic | ×1 | true | RL | 75.8 | 58.7 | +17.1 [14.8, 19.8] | 82.8 | 15.6% / 4.8% | 21% |
| synthetic | ×2 | estimated | inverse | 65.3 | 59.5 | +5.8 [4.1, 7.8] | 72.0 | 17.4% / 11.1% | 41% |
| synthetic | ×2 | estimated | Wiener | 70.8 | 60.1 | +10.8 [9.1, 12.8] | 78.1 | 20.0% / 12.1% | 31% |
| synthetic | ×2 | estimated | CLS | 69.3 | 53.9 | +15.4 [12.9, 17.8] | 78.2 | 20.4% / 13.0% | 20% |
| synthetic | ×2 | estimated | RL | 71.8 | 55.8 | +16.0 [13.9, 18.0] | 78.8 | 21.2% / 9.3% | 27% |
| synthetic | ×2 | true | inverse | 90.0 | 88.5 | +1.5 [0.6, 2.5] | 92.8 | 8.0% / 4.9% | 61% |
| synthetic | ×2 | true | Wiener | 94.1 | 91.1 | +3.0 [2.1, 4.0] | 96.2 | 6.4% / 4.0% | 46% |
| synthetic | ×2 | true | CLS | 95.4 | 93.2 | +2.1 [1.4, 3.1] | 96.9 | 6.0% / 3.3% | 42% |
| synthetic | ×2 | true | RL | 76.8 | 70.3 | +6.5 [4.9, 8.4] | 82.6 | 12.7% / 5.8% | 27% |
| ccpd_base | ×1 | estimated | inverse | 35.5 | 62.8 | −27.3 [−30.6, −23.9] | 71.1 | 38.0% / 16.2% | 19% |
| ccpd_base | ×1 | estimated | Wiener | 42.1 | 65.4 | −23.3 [−26.4, −20.2] | 73.8 | 47.0% / 20.8% | 17% |
| ccpd_base | ×1 | estimated | CLS | 43.7 | 59.1 | −15.3 [−17.9, −12.7] | 69.1 | 41.2% / 18.0% | 14% |
| ccpd_base | ×1 | estimated | RL | 58.1 | 71.2 | −13.2 [−15.9, −10.4] | 82.5 | 49.9% / 18.1% | 11% |
| ccpd_base | ×1 | true | inverse | 39.0 | 74.6 | −35.6 [−39.2, −31.5] | 80.0 | 34.4% / 12.1% | 15% |
| ccpd_base | ×1 | true | Wiener | 52.7 | 75.9 | −23.2 [−26.2, −19.8] | 83.6 | 43.8% / 13.3% | 13% |
| ccpd_base | ×1 | true | CLS | 58.4 | 73.2 | −14.8 [−17.6, −12.2] | 82.9 | 45.0% / 17.3% | 11% |
| ccpd_base | ×1 | true | RL | 64.1 | 78.1 | −14.0 [−16.8, −11.0] | 86.1 | 47.6% / 16.2% | 14% |
| ccpd_base | ×2 | estimated | inverse | 27.8 | 51.3 | −23.5 [−26.3, −20.4] | 59.5 | 38.0% / 18.1% | 18% |
| ccpd_base | ×2 | estimated | Wiener | 33.8 | 54.4 | −20.6 [−23.4, −17.7] | 62.9 | 49.0% / 23.4% | 20% |
| ccpd_base | ×2 | estimated | CLS | 34.6 | 49.8 | −15.2 [−17.9, −12.6] | 59.5 | 45.2% / 21.0% | 19% |
| ccpd_base | ×2 | estimated | RL | 51.6 | 65.3 | −13.7 [−16.6, −10.6] | 77.6 | 55.1% / 22.2% | 12% |
| ccpd_base | ×2 | true | inverse | 39.9 | 70.6 | −30.7 [−34.4, −27.0] | 77.4 | 36.0% / 16.2% | 16% |
| ccpd_base | ×2 | true | Wiener | 50.8 | 73.1 | −22.3 [−25.4, −19.0] | 81.0 | 47.7% / 15.5% | 14% |
| ccpd_base | ×2 | true | CLS | 55.3 | 72.8 | −17.5 [−20.1, −14.7] | 80.9 | 48.6% / 18.5% | 14% |
| ccpd_base | ×2 | true | RL | 63.4 | 77.1 | −13.6 [−16.3, −11.0] | 84.7 | 47.8% / 17.6% | 13% |

**On the 210 captured test plates** (unrestored 34.8; `e12_self_tuning_real.csv`):

| Method | Self-tuned | Self − unrestored [CI] | Per-plate oracle | Silent, self-tuned | Same pick as the in-domain choice |
|---|---|---|---|---|---|
| inverse | 8.0 | −26.8 [−31.0, −22.5] | 26.1 | 16.2% | 14% |
| Wiener | 13.1 | −21.7 [−26.0, −17.5] | 35.9 | 25.7% | 11% |
| CLS | 9.3 | −25.6 [−30.1, −21.3] | 28.8 | 27.6% | 10% |
| RL | 18.6 | −16.3 [−20.0, −12.0] | 46.0 | 38.6% | 9% |

- **On synthetic plates, self-tuning beats tuned parameters**, by +1.5 to +21.1 pts. Tesseract's
  confidence is informative there, and a per-image choice adapts to each plate. It costs 2–12 pts of
  extra silent failures.
- **On CCPD it fails badly.** It loses 13–36 pts against accuracy-best, and the silent rate rises
  from about 12–23% to 34–55%. Tesseract is confidently wrong on CCPD, so picking the most
  confident read picks a confident wrong read.
- **On the captured plates it loses to doing nothing for every method**, by 16–27 pts.

### Runtime

Median restore time per image at the selected parameter, on CPU (`e12_runtime.csv`). Grid images are
96 × 336 at ×1 and 48 × 168 at ×2.

| Method | ×1 median (p90) | ×2 median (p90) |
|---|---|---|
| inverse | 4.0 ms (7.6) | 1.0 ms (1.8) |
| Wiener | 3.3 ms (5.6) | 1.0 ms (1.8) |
| CLS | 4.2 ms (7.1) | 1.1 ms (2.2) |
| RL | 268 ms (1204) | 81 ms (268) |
| unsharp (all values) | 3.5 ms | 0.8 ms |
| Tesseract OCR (one line read) | 160–169 ms | 145–162 ms |

RL time is linear in k. At ×1:

| k | 1 | 10 | 50 | 100 | 200 | 500 |
|---|---|---|---|---|---|---|
| Time | 4.8 ms | 30.6 ms | 138 ms | 273 ms | 540 ms | 1128 ms |

That is about 2.3–2.7 ms per iteration.

**Caveats**
- Timings were taken inside the benchmark, with 20 worker processes sharing the CPU. Absolute
  values are therefore inflated against a single-process run. Ratios between methods are comparable.
- The blind PSF estimator was not timed.
- OCR dominates the pipeline for every method except RL with k ≥ 50.

### RL against iterations (×1, motion groups, test)

Accuracy (%) by smear band (`rl_vs_iterations.csv`, `figures/rl_vs_iterations_synthetic_x1.png`):

| Source, true kernel | k | 3–5 px | 7–11 | 13–21 | 23–31 | 33–43 |
|---|---|---|---|---|---|---|
| synthetic | 1 | 92.3 | 83.3 | 29.3 | 6.4 | 2.7 |
| synthetic | 30 | 89.6 | 84.8 | 65.5 | 30.1 | 8.7 |
| synthetic | 100 | 92.3 | 81.4 | 63.2 | 43.1 | 22.7 |
| synthetic | 200 | 93.6 | 77.2 | 59.2 | 48.7 | 21.6 |
| synthetic | 500 | — | — | 60.1 | 46.6 | 33.2 |
| ccpd_base | 1 | 89.7 | 87.8 | 42.1 | 10.7 | 6.4 |
| ccpd_base | 30 | 89.7 | 90.6 | 72.4 | 58.4 | 32.9 |
| ccpd_base | 100 | 89.1 | 90.5 | 81.5 | 76.2 | 58.6 |
| ccpd_base | 200 | 88.3 | 91.3 | 84.0 | 80.6 | 62.8 |
| ccpd_base | 500 | — | — | 85.0 | 84.8 | 61.1 |

- **On long kernels RL needs many iterations.** On ccpd_base 23–31 px it is still rising at k = 500.
- **On synthetic plates it plateaus** near 60% on 13–21 px from k = 30 on. True-kernel Wiener reaches
  100% at 40 dB on the same band (E9).
- **With the estimated kernel, short smears degrade as k grows.** Synthetic 3–5 px falls from 90% at
  k = 1 to 34% at k = 200: the estimate is too long, so RL keeps deconvolving blur that is not there.

### Line mode against character mode (×1)

Character mode reads each plate as binarise → segment → one `--psm 10` read per glyph, at the
accuracy-best parameter (`line_vs_char.csv`). "Wrong segment count" means the segmenter did not find
exactly 10 glyphs, so it applies to synthetic plates only.

| synthetic ×1 | Line | Character mode | Wrong segment count |
|---|---|---|---|
| clean | 100 (gate) | 96.9 | 15.5% |
| unrestored | 31.2 | 19.0 | 85.7% |
| true-kernel Wiener / CLS | 88.6 / 87.7 | 75.1 / 80.8 | 44.2% / 41.9% |
| true-kernel inverse / RL | 82.7 / 58.7 | 68.9 / 58.0 | 50.2% / 60.7% |
| estimated kernel (four methods) | 58.3–66.6 | 42.5–47.4 | 75–77% |
| unsharp | 33.0 | 35.3 | 69.5% |

| ccpd_base ×1 | Line | Character mode |
|---|---|---|
| clean | 90.9 (gate) | 74.0 |
| unrestored | 34.9 | 19.1 |
| true kernel (four methods) | 73.2–78.1 | 43.9–54.5 |
| estimated kernel (four methods) | 59.1–71.2 | 31.2–42.2 |

- Character mode is lower than line mode in every deconvolution arm. The segmenter is the bottleneck:
  41–77% of restored synthetic plates do not split into 10 glyphs.
- The method ranking is the same in both modes, so the line-mode differences are not segmentation
  artefacts. Line mode stays primary.

### Grid edges (`grid_edges.csv`)

The table gives the share of accuracy-best cells that sit at the edge of a grid:

| Arm | Synthetic | ccpd_base |
|---|---|---|
| true-kernel inverse, ε = 1 (top) | 60% | 57% |
| estimated-kernel inverse, at the top | 43% | 23% |
| estimated-kernel Wiener, K = 1 | 17% | 18% |
| estimated-kernel CLS, λ = 1 | 5% | 17% |
| true-kernel RL, top of its grid (k = 200, or 500 on smears ≥ 13 px) | 17% | 30% |
| estimated-kernel RL, k = 1 (bottom) | 32% | 31% |

Results for true-kernel inverse are therefore lower bounds: its optimum lies at or beyond ε = 1.
The extended grids moved most other arms off their edges.

### Secondary: ccpd_blur grid rows ("real plus extra synthetic" stress test)

The grid's ccpd_blur rows add synthetic blur and noise on top of plates that are already blurred,
so they are a stress test, not a real-data result:
- unrestored reads score 12% at ×1 (test, all groups);
- the best estimated-kernel method, RL, reaches 21%.

## Corrections applied in the final run (from `docs/code_review_team.md`)

### Surprise 3 retracted: "the estimated kernel beats the true kernel" was a selection artefact

- **The v1 claim.** On synthetic pure motion at 40 dB, the estimated kernel beat the true kernel by
  up to 10 pts.
- **The cause.** Each arm was scored at its own accuracy-best parameter, tuned on a pool dominated
  by mixed blur and then reported on pure motion.
- **The fix.** With per-group selection and matched-parameter comparison, the true kernel is better
  on that cell: +5.7 to +6.0 pts for the linear filters, at the true-kernel parameter (Q2).
- **Methodology.**
  - Compare arms at matched parameters.
  - Select parameters on the same population you report on.
- **Changes made:**
  - E4 at matched parameters is primary (`e4_oracle_blind_matched.csv`, `e4_oracle_blind_curve.csv`).
  - Selection is per group (`selection_groups.csv`). The tuning plates per group are:

    | Source | pure_motion | mixed | none | pure_defocus |
    |---|---|---|---|---|
    | synthetic | 28 | 148 | 1 | 3 |
    | ccpd_base | 27 | 91 | 1 | 1 |

  - A pooled selection compares only values present on every image of the pool.

### ×2 true kernels: centred, and an "approximate oracle"

- **The bug.** `effective_psf` gave half of the ×2 kernels an even size. Centring them introduced
  negative lobes, and 1.9–5.2% of ×2 true-kernel RL runs collapsed (review H1).
- **The fix.** PR #2 (merged) makes the ×2 kernels odd, centred and non-negative, and adds an RL
  positivity guard.
- **Rerun.** The ×2 kernels in `degraded.npz` were regenerated and verified:
  - 4164 of 4200 kernels changed; the other 36 are no-blur deltas;
  - every kernel is odd, non-negative and sums to 1;
  - the images are byte-identical.
- **Remaining limitation.** A single ×2 kernel cannot model decimated blur exactly (a 2–4σ model
  floor, review M2). Every ×2 true-kernel result is therefore labelled "approximate oracle", and Q2
  is reported separately at ×1 (exact) and ×2 (approximate).

### Finite-frame boundary effect (both arms alike)

- The degradation blurs a reflect-padded plate, but every filter inverts a circular convolution.
- The circular model is exact only for kernels ≤ 17 px (the 8 px margin). 73% of ×1 grid rows have
  wider kernels, up to 53 px.
- The effect applies equally to both PSF arms, so it does not bias Q2.
- It penalises very small regularisation on wide kernels. RL is unaffected.

### Minor review findings (no action)

- **Character mode.** It fails on restored plates because of the segmenter's shape filters.
- **Edge taper.** `taper_edges` is correct but darkens the border. No Phase 6 run uses it.
- **`blur_fft` with even kernels.** It landed half a pixel off. The H1 fix removes even ×2 kernels.
