# Steps 3, 6 and 7: blind PSF estimation, OCR and scoring (Ujwal)

Working report. The final write-up comes in Phase 7. Results so far are in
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

## Phase 6: restoration benchmark (full grid)

**Setup**
- 1050 plates × 8 degradations = 8400 degraded images.
- Every method runs with the oracle and with the blind PSF over Ashish's grids, plus RL k = 200, plus the 50 captured real-blur plates.
- 418 400 records, 0 errors.
- Parameters are selected on the 315 tuning plates. Every number below is on the 735 test plates unless it says otherwise.
- CIs are 95% bootstrap over plates (1000 resamples). Differences use a paired bootstrap.
- **No selection cell needed a fallback** (all 1088 are level 0). The `fallback_max` column in every table is therefore 0.
- Outputs: `experiments/results/ocr/benchmark/analysis/`. The full `results.csv` is not committed (it is in the gzip next to the bundle). `results_selected.csv` (PSNR-best, accuracy-best and deployable rows, plus the real-blur picks; 197 450 rows, 96 MB) is kept untracked as `results_selected.csv.gz` (13 MB) in the Drive archive, and will be committed once, force-added, when the results are final.

Headlines are pooled over the motion groups (pure_motion and mixed), all BSNRs and both factors. The plate is the unit: 397 synthetic and 267 ccpd_base test plates. Accuracy is character accuracy in percentage points (pts). Source: `headlines.csv`.

### Q1: does the PSNR-best parameter also maximise OCR accuracy?

Almost. Accuracy lost by tuning on PSNR instead of accuracy (oracle PSF, paired CI):

| | inverse | Wiener | CLS | RL |
|---|---|---|---|---|
| synthetic | 1.5 [0.8, 2.2] | 1.2 [0.7, 1.8] | 0.0 [−0.4, 0.4] | 1.4 [0.2, 2.8] |
| ccpd_base | −0.2 [−0.3, 0.0] | 0.1 [−0.8, 1.0] | 0.2 [−0.1, 0.4] | 0.0 [−0.3, 0.3] |

- The two criteria pick different parameters in 12–38% of cells.
- When they differ, the PSNR-tuned choice gains only 0.1–0.4 dB.
- **The loss is statistically real on synthetic plates but at most 1.5 pts.** On CCPD it is zero.
- The largest per-cell loss is 6–7 pts: blind Wiener, CLS and RL on synthetic mixed blur (`psnr_tuning_loss.csv`).

So PSNR is a good proxy for choosing the *strength* of a filter. It is not a good proxy for choosing *between methods*: see the RL surprise below.

### Q2: what does blind estimation cost compared with the true kernel?

Oracle minus blind accuracy (accuracy-best on both sides, paired CI):

| | inverse | Wiener | CLS | RL |
|---|---|---|---|---|
| synthetic | 29.6 [26.6, 32.5] | 26.9 [24.2, 29.7] | 29.5 [26.5, 32.5] | 4.3 [1.8, 6.5] |
| ccpd_base | 19.4 [16.5, 22.5] | 12.0 [9.6, 14.4] | 17.4 [14.5, 20.4] | 9.2 [7.4, 11.1] |

- Blind estimation costs 12–30 pts for the linear filters.
- RL's gap is small partly because RL is robust to a wrong kernel and partly because its oracle score is low on synthetic plates (see below).
- **By group (`e4_oracle_blind_gap.csv`):**
  - Mixed blur costs much more than pure motion. Synthetic Wiener loses 27–33 pts on mixed, but only −6 to +7 pts on pure motion.
  - ~~On synthetic pure motion at 40 dB, the blind PSF is *better* than the oracle for inverse, Wiener and RL: gaps of −0.6, −6.4 and −10.1 pts.~~ **Retracted**: a selection artefact, not a property of the kernels. See "Corrections after the code review" below.
- **none and pure_defocus, reported separately as agreed.** The estimator always returns a motion kernel, so the blind linear filters wreck plates that were already readable (×1):
  - synthetic none: 100% unrestored versus 2–59% blind;
  - ccpd_base pure_defocus: 89% versus 6–53%.
  - Blind RL survives (synthetic none 100%, ccpd pure_defocus 85%) only because tuning picks k = 1, almost no deconvolution, in 30 of these 32 cells.

### Q3: does restoration create silent failures?

Change in silent rate (wrong read, no warning from Tesseract), against unrestored reads of the same images, in pts with a paired CI. Main conclusions come from synthetic. CCPD is read only as a change.

| | unrestored | inverse | Wiener | CLS | RL |
|---|---|---|---|---|---|
| synthetic, oracle | 4.9% | −1.8 [−3.4, −0.2] | −1.6 [−3.3, 0.3] | −2.2 [−3.9, −0.4] | **+2.2 [0.3, 4.2]** |
| synthetic, blind | 4.9% | −0.3 [−2.2, 1.5] | **+3.5 [1.5, 5.5]** | **+2.7 [0.8, 4.7]** | **+3.5 [1.8, 5.4]** |
| ccpd_base, oracle | 10.8% | +3.5 [−0.6, 7.6] | +5.1 [1.0, 9.1] | +7.0 [2.4, 11.6] | **+8.4 [3.6, 13.3]** |
| ccpd_base, blind | 10.8% | +5.2 [1.5, 9.1] | +10.8 [6.6, 15.1] | +8.3 [4.5, 12.1] | +10.4 [6.4, 14.6] |

- With the true kernel on synthetic plates, the **linear filters reduce silent failures**.
- **RL increases them** in every arm.
- With a blind kernel, everything except inverse increases them.
- On CCPD, every arm increases them.

**What a silent failure looks like** (`silent_anatomy.csv`):
- 89–100% of silent reads are *pure substitutions*: the right length, no insertions or deletions, 1–2 wrong glyphs, mean confidence 91–95.
- Restoration turns *honest* failures (an unreadable smear that Tesseract scores 0) into full-length, mostly correct reads.
- The share of *wrong* reads that are silent rises:
  - synthetic: 6% unrestored → 13–22%;
  - ccpd_base: 12% → 20–31%, highest for RL (31% oracle, 30% blind).

**Calibration.** ECE of (c), not re-selected:
- synthetic: 0.044 unrestored → 0.035–0.048 with the oracle linear filters, 0.08–0.09 for RL and for the blind linear filters;
- ccpd_base: 0.15 → 0.29–0.43.

### Interpretation

**Why inverse with ε does surprisingly well**
- `restoration.inverse_filter` floors |H(u,v)| at ε (keeping the phase), so no frequency is amplified by more than 1/ε.
- At ε ≤ 1e-6 the cap is meaningless. The noise at H's near-zeros explodes and accuracy is 0–7%: the expected collapse (E1 figure).
- At ε = 0.1 the gain is capped at 10×. That makes it a *truncated inverse filter*: it inverts where H is strong and clamps near H's zeros instead of blowing up. The ε threshold therefore acts as regularisation. It does the job of Wiener's K and CLS's λ, with a hard knee instead of a smooth one.
- For OCR, the frequencies H keeps strong (stroke spacing, edges across the motion) are what a reader needs, so the hard knee costs little. Oracle inverse ends 0.9 pts (CCPD) and 6.8 pts (synthetic) behind oracle Wiener.
- **Caveat:** the accuracy-best ε is the largest grid value (0.1) in 77–98% of cells (`grid_edges.csv`), and the E1 curves are still rising there. The grid is truncated, so inverse's optimum lies beyond it.

**Why RL increases silent failures, most on CCPD**
- RL is multiplicative and positivity-preserving. Each iteration pushes edges toward a high-contrast, near-binary image, whether or not the strokes it is sharpening are right.
- With an imperfect kernel, the residual blur is resolved into *crisp but wrong* strokes: a bar that closes 0 into D, or turns 8 into B or 5 into S.
- Tesseract's LSTM sees a clean, high-contrast glyph and reports high confidence. The linear filters' mistakes stay soft (ringing, low contrast), and Tesseract more often flags those (honest).
- CCPD makes this worse. Captured plates contain what the forward model does not (sensor blur, JPEG, font variation), so even the "oracle" kernel is not the whole blur.
- The data matches: silent reads are full-length one- or two-glyph substitutions at confidence ≈ 91. On CCPD the share of wrong reads that are silent is highest for RL (31% against 12% unrestored).
- The linear filters show the same effect, but smaller.

### RL against iterations (k = 200 added)

Test accuracy (%), motion groups, ×1, by smear band (`rl_vs_iterations.csv`, `figures/rl_vs_iterations_synthetic_x1.png`):

| synthetic, oracle | 3–5 | 7–11 | 13–21 | 23–31 | 33–43 |
|---|---|---|---|---|---|
| k = 1 | 92.3 | 83.3 | 29.3 | 6.4 | 2.7 |
| k = 30 | 89.6 | 84.8 | **65.5** | 30.1 | 8.7 |
| k = 100 | 92.3 | 81.4 | 63.2 | 43.1 | **22.7** |
| k = 200 | **93.6** | 77.2 | 59.2 | **48.7** | 21.6 |

| ccpd_base, oracle | 3–5 | 7–11 | 13–21 | 23–31 | 33–43 |
|---|---|---|---|---|---|
| k = 1 | 89.7 | 87.8 | 42.1 | 10.7 | 6.4 |
| k = 30 | 89.7 | 90.6 | 72.4 | 58.4 | 32.9 |
| k = 100 | 89.1 | 90.5 | 81.5 | 76.2 | 58.6 |
| k = 200 | 88.3 | 91.3 | **84.0** | **80.6** | **62.8** |

**The answer is both.** RL needs more iterations on large kernels, *and* on synthetic plates it is weak.
- **Needs more iterations:** on 23–43 px kernels accuracy is still rising at k = 200, and k = 200 is the accuracy-best choice in 43–48% of oracle cells.
- **Weak on synthetic:** pooled over pure motion, oracle RL reaches 70% against 98% for oracle Wiener. In the 13–21 px band its accuracy peaks at k = 30 and then falls, while PSNR keeps rising.
- **On CCPD** oracle RL keeps improving through k = 200 and is the best oracle method overall (76.6% against 72–73%).
- **With the blind PSF**, short smears degrade steadily as k grows (synthetic 3–5 px: 90% at k = 1 → 34% at k = 200). The estimated kernel is too long, so RL keeps deconvolving blur that is not there.

### Real blur: captured ccpd_blur plates (blind only, no extra degradation)

These are the 50 original `blur_imgs`. Accuracy is the character accuracy of the last 6 characters with the format rule. Changes are against the same plates unrestored (paired CI). Source: `real_blur.csv`, `real_blur_choices.csv`.

- **Transfer** means the parameter selected on ccpd_base tuning plates (blind PSF, ×1, motion groups).
- **In-domain** means the parameter selected on the 15 ccpd_blur tuning plates.

| Subset | Method | Parameter (selected on) | Accuracy % [CI] | Change vs unrestored [CI] |
|---|---|---|---|---|
| all 50 | **unrestored** | — | **41.3 [33.0, 49.7]** | — |
| all 50 | inverse | ε = 0.1 (transfer) | 4.0 [2.0, 6.3] | −37.3 [−46.0, −28.7] |
| all 50 | inverse | ε = 1e-3 (in-domain) | 5.7 [3.7, 8.0] | −35.7 [−44.0, −27.0] |
| all 50 | Wiener | K = 0.01 (transfer) | 9.3 [5.3, 14.0] | −32.0 [−41.3, −22.7] |
| all 50 | Wiener | K = 0.1 (in-domain) | 22.7 [15.0, 30.3] | −18.7 [−28.0, −9.3] |
| all 50 | CLS | λ = 0.1 (both) | 14.3 [8.7, 20.0] | −27.0 [−36.7, −17.3] |
| all 50 | RL | k = 100 (transfer) | 9.7 [5.3, 14.7] | −31.7 [−41.0, −21.0] |
| all 50 | RL | k = 1 (in-domain) | **47.0 [38.7, 55.3]** | **+5.7 [0.7, 10.7]** |
| test 35 | **unrestored** | — | **41.4 [31.9, 51.4]** | — |
| test 35 | inverse | transfer / in-domain | 4.3 / 4.8 | −37.1 / −36.7 |
| test 35 | Wiener | transfer / in-domain | 7.6 / 21.9 | −33.8 / −19.5 [−30.5, −10.0] |
| test 35 | CLS | both | 11.9 [7.1, 17.1] | −29.5 [−41.0, −19.0] |
| test 35 | RL | transfer / in-domain | 8.6 / **47.1 [37.1, 57.1]** | −32.9 / **+5.7 [1.0, 11.0]** |

**Transfer loss** (in-domain minus transfer, test 35, paired):
- RL: 38.6 [27.1, 50.0];
- Wiener: 14.3 [4.8, 23.8];
- inverse: 0.5 [−2.9, 4.3];
- CLS: 0 (the same pick).

The PSNR-best and accuracy-best transfer picks coincide for every method.

**Reading**
- **Synthetic → real transfer fails.** Every parameter chosen on ccpd_base makes the captured plates worse, by 30–37 pts.
- Even with in-domain selection, only RL k = 1 (one nearly neutral iteration) beats doing nothing, by +5.7 pts.
- The in-domain picks sit at the "least restoration" edge of their grids (Wiener K = 0.1, CLS λ = 0.1, RL k = 1).
- So captured CCPD blur is not described well by the linear-motion kernel the estimator returns.
- Silent rates *fall* on these plates (for example 4% against 12% unrestored), but only because the restored reads collapse into honest garbage.
- The "all 50" in-domain rows include the 15 plates used for selection. The test-35 rows are the clean comparison, and they agree.

### Line mode against character mode (segmentation errors separated)

Character mode reads each plate as binarise → segment → one `--psm 10` read per glyph. It was run on the same test images as line mode, at the accuracy-best parameter (`line_vs_char.csv`, ×1). "Wrong segment count" means the segmenter did not find exactly 10 glyphs (synthetic only).

| synthetic ×1 | line acc | char-mode acc | wrong segment count |
|---|---|---|---|
| clean | 100 (gate) | 96.9 | 15.5% |
| unrestored | 31.2 | 19.0 | 85.7% |
| oracle Wiener / CLS | 89.0 / 87.6 | 75.2 / 81.4 | 44.5% / 41.1% |
| oracle inverse / RL | 81.7 / 55.7 | 68.9 / 51.5 | 48.7% / 63.9% |
| blind (all four) | 52.5–63.5 | 43.5–51.0 | 74–78% |

| ccpd_base ×1 | line acc | char-mode acc |
|---|---|---|
| clean | 90.9 (gate) | 74.0 |
| unrestored | 34.9 | 19.1 |
| oracle (four methods) | 73.6–77.9 | 43.6–54.9 |
| blind (four methods) | 57.4–71.1 | 29.2–42.4 |

On the 50 captured plates, character mode reads 1–7% for every arm.

**Reading**
- Character mode is lower than line mode in every arm.
- The segmenter is the bottleneck. On restored synthetic plates 41–78% of images do not split into 10 glyphs (15% even on clean plates), against 74–78% for the blind arms.
- So the errors that separate the methods in the line results are not segmentation artefacts. Line mode, which needs no segmentation, is the right primary metric.
- Method rankings are the same in both modes, except that in character mode oracle CLS overtakes Wiener on synthetic.

### Secondary: ccpd_blur grid rows, the "real + extra synthetic" stress test

The grid's ccpd_blur rows add synthetic motion, defocus and noise *on top of* captured, already-blurred plates. They are a stress test, not a real-data result:
- unrestored reads score 7% (mixed) and 30% (pure motion) at ×1;
- the best blind method (RL) reaches 18% and 32%.

### Surprises

1. **RL is the weakest oracle method on synthetic plates (55% pooled) but the strongest on CCPD (77%).** PSNR does not reveal this: RL's PSNR keeps rising with k while synthetic accuracy falls past k ≈ 30.
2. ~~**On synthetic pure motion at high BSNR, the blind PSF beats the oracle**, by up to 10 pts for RL at 40 dB.~~ **Retracted** (selection artefact; see "Corrections after the code review").
3. **Grid edges bind** (`grid_edges.csv`):
   - accuracy-best inverse ε = 0.1 in 77–98% of cells;
   - blind Wiener and CLS at 0.1 in 44–57% of cells;
   - RL k = 200 in 43–48% of oracle cells.
   - So the optima for inverse, the blind arms and RL on long kernels lie outside the grids. Results for those arms are lower bounds.
4. **Ashish's deployable inverse (ε = 1e-12) gives 1–2% accuracy**: it is the collapsed end of the sweep. The deployable Wiener and CLS settings are 2–7 pts below accuracy-best.
5. **Restoration hurts calibration on CCPD** (ECE 0.15 → 0.29–0.43), even while it recovers 68–80% of the gap to the clean ceiling with the oracle PSF.

## Corrections after the code review (`docs/code_review_team.md`)

The numbers above are from the v1 run. They will be replaced by the single final rerun, which applies the corrections below. Each item states what changes and why.

### Surprise 3 retracted: "blind beats oracle" was a selection artefact

**The claim.** On synthetic pure motion at 40 dB (×1), the estimated (blind) kernel beat the true (oracle) kernel by up to 10 pts.

**At matched parameters the claim disappears** (83 test plates):
- Wiener at the same K = 1e-4: 100% with the true kernel against 94.1% with the estimated one.
- At every K from 1e-5 to 1e-1, the true kernel is never worse.
- RL at the same k: the two kernels are within 6 pts at every k, and the true kernel has equal or higher PSNR.
- The estimated half-length equals the true one (median ratio 1.00), so the two arms *should* tie.
- No sub-pixel shift is involved: the median shift of restored images is ≤ 0.01 px.

**Where the gap came from.**
- Each arm used its own accuracy-best parameter, selected on tuning plates pooled over pure motion *and* mixed blur.
- Mixed blur dominated those pools: 148 against 28 plates for the Wiener cell, 40 against 4 for the RL 13–21 px cell.
- Mixed blur prefers different settings: K = 1e-5, and RL peaking at k = 50, while pure motion keeps improving to k = 100–200.
- E4 was then reported *per group*. So each arm was scored on pure-motion plates at a parameter tuned mostly for mixed blur, and which arm "won" depended on which grid value each pool happened to pick:

| RL, 13–21 px | k | Accuracy |
|---|---|---|
| true kernel | 50 | 68% |
| estimated kernel | 100 | 97% |

**Methodology point.**
- Comparing two arms at their *separately tuned* parameters measures the tuning as much as the arms. When the tuning population differs from the reporting population, the comparison can even reverse sign.
- Two rules follow. Compare arms at **matched parameters**. And select parameters on the **same population** you report on.

**Changes for the final run**
1. **E4 at matched parameters is primary** (`e4_oracle_blind_matched.csv`). Both arms are scored at the true-kernel arm's choice, which is an upper bound on the cost of blind estimation, and at the estimated-kernel arm's choice, which is a lower bound. `e4_oracle_blind_curve.csv` gives the gap at every grid value. The separately tuned comparison is kept as secondary (`e4_oracle_blind_gap_selected.csv`).
2. **Selection is per group** (pure_motion / mixed / none / pure_defocus).
   - A group is pooled with its sibling (pure_motion + mixed, or none + pure_defocus) only when it has fewer than 10 tuning plates in its source. The pooling is recorded (`selgroup`, `group_pooled`, `selection_groups.csv`).
   - Tuning plates per group: synthetic pure_motion 28, mixed 148, none 1, pure_defocus 3; ccpd_base 27 / 91 / 1 / 1.
   - So only none and pure_defocus are pooled.
3. A pooled selection compares only values present on every image of the pool, and never picks a value the target cell has no records for. This matters because RL k = 300/500 runs on long smears only.

Re-analysing the **v1 data** with changes 1–2 (old kernels, for illustration only) already removes the reversal. Matched gaps on synthetic pure motion at 40 dB:

| Method | Gap at the true kernel's choice |
|---|---|
| Wiener | +6.0 [1.2, 12.0] |
| CLS | +5.9 [1.2, 11.7] |
| inverse | +5.7 [1.2, 11.0] |
| RL | +3.5 [0.0, 8.0] |

### ×2 true-kernel results are an "approximate oracle"

`effective_psf` (step 2) gave half of the ×2 kernels an even size. That caused two problems:
- **RL collapse.** Centring an even kernel needs a half-pixel phase ramp, and the ramp gives the operator negative lobes. RL's positivity assumption breaks and 1.9–5.2% of ×2 true-kernel RL runs collapsed to an all-black image (review H1).
- **Approximate kernel.** Even apart from the parity problem, a single ×2 kernel cannot reproduce decimated blur exactly (decimation is not shift-invariant). The model error is 2.5σ median and up to 8.9σ at 40 dB, and a 3×3 defocus disc became a 1×1 delta (review M2).

The fix adopted by the team:
- an odd, centred, non-negative kernel, `docs/proposed_fix_effective_psf.md`, waiting for Ishit;
- an RL positivity guard for Ashish.

This removes the collapse (0 of 2920 ×2 RL records on the pilot), but a 2–4σ model floor remains. **Every ×2 true-kernel result is therefore labelled "approximate oracle"** (`oracle_kind` column). Q2 is reported separately at ×1 (exact) and ×2 (approximate).

Stage 8's own ×2 kernels (7×7 → 3×3, 51×51 → 25×25) are odd and centred, so H1 does not affect them.

### Finite-frame boundary effect (both arms alike)

**The effect.**
- The degradation blurs a reflect-padded plate (`blur_fft`), but every filter inverts a *circular* convolution.
- The two agree only while the kernel's radius fits inside the plate's 8 px uniform margin, which means kernels up to 17 px.
- 73% of ×1 grid rows (3048 of 4200) have wider kernels, up to 53 px.
- This is the realistic situation for a camera: the frame cuts the scene, and the content beyond it is unknown.
- It applies **equally to both PSF arms** (same images, same filters), so it does not bias Q2.

**What it does.**
- It penalises very small regularisation on wide kernels. Noise-free Wiener median PSNR, against data that follows the circular model:

| K | Wide-kernel data | Circular-model data |
|---|---|---|
| 1e-6 | 15.2 dB | 27.5 dB |
| 1e-4 | 20.3 dB | 23.9 dB |

- RL is unaffected.
- Two cheap fixes made things worse: reflect-padding before restoring, and MATLAB-style edgetaper. The images are kept as they are.
- Note for Ashish: the "circular model is exact on this dataset" claim in `docs/restoration_foundation.md` holds only for kernels ≤ 17 px.

### Minor review findings (no action)

- **Character-mode segmentation.** Character mode fails on restored plates because of the segmenter's shape filters, not because of clipping.
  - Exactly 10 glyphs are found on 90% of clean plates, 60% after true-kernel Wiener and 23% after RL.
  - Ringing breaks strokes into fragments under 50 px; RL merges neighbouring glyphs.
  - Line mode stays primary.
- **Edge taper.** `taper_edges` is correct (the interior is unchanged and nothing shifts) but darkens the border. No Phase 6 run uses it.
- **`blur_fft` with even kernels.** Blurring with an even ×2 kernel through `blur_fft` lands half a pixel off. Restoration is unaffected, and the H1 fix removes even ×2 kernels.

### Final rerun: what changes

| Change | Detail |
|---|---|
| New ×2 kernels | every ×2 true-kernel record, all methods |
| Extended grids | ε, K and λ add 0.3 and 1.0; RL adds k = 300 and 500 on smears ≥ 13 px and on the captured plates. In v1, accuracy-best ε sat at the grid top in 77–98% of cells, and RL k = 200 in 43–48% of true-kernel cells. |
| Selection | per group, as above |
| Real blur | the bigger captured set, when the CCPD data is available |
| Reuse | every unchanged record: 318,400 of the v1 records |
