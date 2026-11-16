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
