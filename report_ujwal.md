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
