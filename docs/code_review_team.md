# Correctness review: degradation, restoration, binarizer, Stage 8 metrics

Reviewer: Ujwal. Scope is limited to what could change the Phase 6 results. No teammate file was edited.

**How the evidence was produced**
- Every number below comes from `python -m experiments.code_review_checks <check>`, which writes CSVs to `experiments/results/code_review/`, or from `tests/test_restoration_reference.py` (scikit-image, tests only).
- The "candidate fixes" are evaluated inside `experiments/code_review_checks.py` only.

**Notation**
- σ is the noise standard deviation the grid uses at the stated BSNR.
- PSNR is the interior PSNR (margin 12 at ×1, 6 at ×2).

## Summary

| # | Severity | Area (owner) | Finding |
|---|---|---|---|
| H1 | **high** | `restoration.richardson_lucy_filter` + even ×2 kernels (Ashish / Ishit) | RL collapses to an all-zero image on even-sized kernels |
| M1 | medium | `degradation.blur_fft` vs the circular filters (Ishit / Ashish) | ×1 boundary mismatch for kernels wider than 17 px (73% of ×1 rows) |
| M2 | medium | `degradation.effective_psf` (Ishit) | the ×2 "oracle" kernel is an approximation: 2–9σ model error; R = 1 defocus becomes a 1×1 delta |
| M3 | medium | my analysis (`analyze_ocr_benchmark.py`) | surprise 3 ("blind beats oracle") is a selection artefact, not a defect |
| L1 | low | `binarizer.segment_characters` (Ishit) | why character mode fails on restored plates (not clipping) |
| L2 | low | `restoration.taper_edges` (Ashish) | the taper is correct but darkens the border; it is unused in our runs |
| L3 | low | `degradation.blur_fft` with even kernels (Ishit) | half-pixel shift when an even kernel is used for *blurring* |

**Checks that passed** (details in the last section):
- stored PSF = `effective_psf`;
- images regenerate bit-for-bit;
- BSNR calibration;
- even-kernel centring in the linear filters;
- Wiener, CLS and RL against scikit-image;
- RL adjoint (flipped kernel);
- PSNR/SSIM margins and clipping are identical in Stage 8 and in my scoring.

---

## H1 (high): Richardson–Lucy collapses on even-sized kernels

**What happens**
- Half of the ×2 grid rows (2120 of 4200) store an even-sized kernel. `effective_psf` returns `floor(N/2)`, so for example 29 → 14 and 5 → 2.
- `psf_frequency_response(centre="auto")` correctly applies a half-pixel phase ramp, because `psf_centre_offset` is (−0.500, −0.500) ± 0.002 on every even kernel checked.
- A half-pixel shift of a sampled kernel is a sinc interpolation, and the resulting operator has **negative lobes**. Wiener and CLS are linear, so this costs them nothing (see the oracle check).
- RL, however, assumes `h * f ≥ 0` for `f ≥ 0`.

**Evidence**
- Kernel: `synthetic_0534_fbee541c40`, ×2, defocus R = 2, stored kernel 2×2 = all 0.25.
- Data: noise-free data generated with the *same circular model* the filter inverts.
- Iteration trace:
  - the predicted image goes negative at iteration 2 (min −0.014) and reaches −0.066 by iteration 8;
  - `max(pred, 1e-12)` then makes `g / pred ≈ 1e12`;
  - the estimate explodes to 1e75 and becomes **exactly 0 everywhere by iteration 17**.
- The same image with `centre="pixel"` restores to mean 0.70 (the reference mean is 0.73).
- Noise-free oracle check: RL at k = 200 reaches 0.89 dB PSNR on this case, against 13–30 dB elsewhere.
- In the benchmark, the share of true-kernel RL runs with PSNR < 5 dB (an all-black output) is:

| ×2, true kernel | k = 1 | 10 | 30 | 100 | 200 |
|---|---|---|---|---|---|
| even kernels | 1.9% | 4.5% | 4.9% | 5.1% | 5.2% |
| odd kernels (and ×1) | 0 | 0 | 0 | 0 | 0 |

- The 252 estimated-kernel RL runs with PSNR < 5 dB are a *different* effect. They use odd, centred kernels, and the image darkens gradually: mean 0.65 → 0.55 → 0.48 at k = 5 / 20 / 50. That is ordinary divergence with a wrong kernel, not this bug.

**Impact**
- Every ×2 RL number with the true kernel is biased down: Q1, Q2 and Q3 for RL at ×2, and the RL-against-k table at ×2.
- The ×1 results and the other three methods are unaffected.

**Suggested fix**
- Preferred: give RL (ideally every method) an odd, exactly centred, non-negative ×2 kernel. One candidate is `effective_psf_centred`: the low-resolution impulse response of `D(h * ·)` to one low-resolution pixel.
  - Evaluated on 50 ×2 rows (`effpsf.csv`), it removes the collapse: worst RL PSNR at k = 50 goes from 0.99 dB to 13.0 dB, and no output is all-zero.
  - It needs no phase ramp.
  - Only the stored `_psf` arrays change; the degraded images do not. So this is a cheap regeneration of `degraded.npz` kernels only.
- Minimum alternative: inside `richardson_lucy_filter`, refuse `centre="auto"` with a non-zero offset, or clamp the operator to non-negative.

---

## M1 (medium): reflect-padded degradation vs circular restoration (×1, wide kernels)

**What happens**
- `blur_fft` reflect-pads, then convolves. All filters invert a *circular* convolution.
- The restoration docstrings justify this with "every plate carries a uniform 8 px margin, so the circular model is exact (wrap step 0.0000)". That holds only while the kernel radius fits inside the margin, which means kernels up to 17 px.
- The grid draws half-lengths up to 21, plus defocus up to 5, so kernels reach 53 px. **3048 of the 4200 ×1 rows (73%) have kernels wider than 17 px.**

**Evidence**
- Interior model error is ~0 (≤ 5e-6) on every ×1 row, but the full-frame error reaches 0.008 at the plate edges (`forward.csv`).
- Deconvolution spreads that edge error across the plate. Noise-free Wiener PSNR, median over the sampled ×1 rows (`oracle.csv`), circular-model control vs the grid's own data:

| Kernel | K = 1e-8 | K = 1e-6 | K = 1e-4 |
|---|---|---|---|
| ≤ 17 px | 64.2 / 64.2 | 51.0 / 51.0 | 38.0 / 38.0 |
| > 17 px | 42.3 / **7.5** | 27.5 / **15.2** | 23.9 / **20.3** |

  - CLS behaves the same way (39.3 → 8.2 dB at λ = 1e-8).
  - RL is unaffected (16.5 / 16.5 dB).

**Impact**
- The true and estimated kernels see the same data and the same filters, so this does not bias Q2 by itself.
- It does penalise small K and λ on wide kernels, which:
  - feeds the grid-edge choices;
  - partly drives the 40 dB, 33–43 px cell where the selected true-kernel K = 1e-5 reads 72.7% (M3);
  - makes the true kernel at small regularisation an optimistic-model "oracle" that the data does not satisfy.

**Fixes tried and rejected (both evaluated, both worse)**
- Reflect-pad the degraded image before restoring (`surprise3.csv`): true-kernel Wiener, K = 1e-4, at 40 dB drops from 100% to 35% accuracy.
- MATLAB-style blur-based edgetaper (`edgetaper.csv`): median PSNR on noisy wide-kernel rows goes 17.3 → 17.7 dB at K = 1e-3, but 15.6 → 14.9 dB at K = 1e-4. Mixed results, no fix.

**Suggested fix (needs a team decision; it changes the images)**
- Generate the grid from clean plates padded with their own margin colour to at least the largest kernel radius (26 px), blur, then crop. A flat margin wider than the radius makes reflect padding and circular wrap identical.
- Or generate with circular convolution, which matches the restoration model exactly but is less realistic at the frame.
- Either way, the `docs/restoration_foundation.md` claim should say "exact for kernels ≤ 17 px".

---

## M2 (medium): the ×2 "oracle" kernel is only approximate

**What happens**
- `effective_psf` builds the ×2 kernel as `downsample(blur_fft(h, box))`. That does three things:
  - it reflect-pads the kernel itself inside `blur_fft`;
  - it crops to `floor(N/2)`;
  - for small kernels it discards most of the blur.
- In particular, **defocus R = 1 (3×3) becomes a 1×1 delta at ×2**, so the oracle "restores" with no blur model at all. That is 60 grid rows.

**Evidence** (`forward.csv`, 25 ×2 rows; `effpsf.csv`, 50 ×2 rows)
- Circular-model error of `h_eff ⊛ D(f)` against the real `D(h ⊛ f)`:
  - median 0.0027 (odd kernels) and 0.0061 (even kernels);
  - **2.5σ median and 8.9σ worst case at 40 dB**;
  - on the R = 1 rows with a 1×1 kernel: 0.030–0.034, against noise σ = 0.011–0.034.
- Noise-free Wiener at K = 1e-8, ×2: median 9.8 dB (odd) on the grid's own data, against 66 dB when the data follows the circular model.
- Order check, `blur(downsample(f), h_eff)` against `downsample(blur(f, h))`:
  - odd kernels: RMSE 0.0027, shift 0.000 px;
  - even kernels: RMSE 0.040, shift (−0.56, −0.28) px. That shift is L3 (`blur_fft` does not centre even kernels). The restoration's `centre="auto"` has no such shift: 0.0007 px.

**Impact**
- At ×2 the true kernel is *not* a ceiling. Q2's oracle − blind gap at ×2 is understated, and the ×2 rows of the R = 1 pure-defocus group are not restored at all.
- Part of this is inherent: decimation is not shift-invariant, so no single kernel reproduces `D(h ⊛ f)`. The candidate kernel from H1 removes the 1×1 collapse and lowers the worst case from 8.9σ to 5.8σ, but leaves a 2–4σ floor. Wiener at K = 1e-4 improves by +1.9 dB median, better on 33 of 50 rows.

**Suggested fix**
- Adopt the H1 kernel; it is the same change.
- Label ×2 results "approximate oracle" in the report.

---

## M3 (medium, my code): surprise 3 is a selection artefact

The claim was: "on synthetic pure motion at 40 dB the blind PSF beats the oracle, by up to 10 pts for RL." **It does not survive at matched parameters**, and no defect from checks 1 or 2 is needed to explain it.

**Evidence** (`surprise3.csv` and `results.csv`; synthetic, pure motion, 40 dB, ×1, 83 test plates)

| | True kernel | Estimated kernel |
|---|---|---|
| Wiener, **same** K = 1e-4 | **100.0%** (22.5 dB) | 94.1% (20.2 dB) |
| Wiener, same K at every grid value 1e-5 … 1e-1 | 88.9 / 100 / 100 / 84.6 / 45.8% | 80.2 / 94.1 / 94.0 / 81.2 / 43.0% |
| Wiener, selected K | 91.4% | 97.8% |
| RL 13–21 px, k = 50 / 100 / 200 | 68.0 / 98.5 / 99.0% | 68.5 / 97.0 / 99.5% |
| RL 13–21 px, selected k | **68.0%** (k = 50) | **97.0%** (k = 100) |

- With the same K, the true kernel is never worse than the estimated one.
- With the same k, RL's two kernels are within 6 pts of each other, and the true kernel has equal or higher PSNR.
- The estimated half-length equals the true one (median ratio 1.00), so they *should* tie.
- Restored images are not shifted: median shift ≤ 0.01 px in every arm.

**Why the selected parameters differ**
- Selection pools pure motion with mixed blur per cell:
  - 148 mixed against 28 pure-motion tuning plates for the Wiener cell;
  - 40 against 4 for the RL 13–21 px cell.
- Mixed blur prefers different settings: Wiener K = 1e-5; RL peaks at k = 50 (79%), while pure motion keeps rising to 100% at k = 100–200.
- The E4 table then reports per group, so each mode is scored at a parameter tuned for a different population. Which mode "wins" depends on which grid value each happened to pick.

**Suggested fix**
- Report E4 (oracle − blind by group) at **matched** parameters, or select per group with a fallback for small groups.
- Retract surprise 3 in `report_ujwal.md`.

---

## L1 (low): why character mode fails on restored plates

**Clipping is not the cause.**
- Raw true-kernel Wiener output (K = 1e-3, 30 dB) has 28% of pixels outside [0, 1] (min −0.27, max 1.33).
- `_restore` clips once, and `binarize._quantise` clips again, so Otsu only ever sees [0, 1] (`binarize.csv`, 60 synthetic ×1 test plates).

**The shape filters are the cause.** Per plate, in the same configuration `read_by_characters` uses:

| Arm | Exactly 10 segments | Fragments < 50 px area | Merged glyphs (h/w < 1) |
|---|---|---|---|
| clean | 90% | 0.00 | 0.12 |
| unrestored | 18% | 0.82 | 1.50 |
| true-kernel Wiener, K = 1e-3 | 60% | 1.20 | 0.68 |
| true-kernel RL, k = 30 | 23% | 0.18 | **1.57** |

- Wiener ringing breaks strokes into sub-50 px fragments.
- RL thickens strokes and bridges neighbouring glyphs into one wide component, which the aspect test (h/w ≥ 1) rejects.
- Even clean plates fail 10% of the time, because wide glyphs (M, W) can fall below aspect 1.

**Suggested fix (only if character mode matters)**
- Scale `min_area` with factor² (it is in absolute pixels).
- Split wide components using a column projection profile instead of rejecting them.
- Otherwise keep line mode as the primary metric, as we do.

## L2 (low): edge taper is correct but unused

`taper_edges` (`taper.csv`, 3 plates, tukey and linear):
- interior change is exactly 0;
- shift < 1e-15 px;
- the border goes to 0 (border-row mean 0.502 → 0), so the image mean drops 0.72 → 0.65.

This is as documented. Every filter defaults to `profile="none"`, and no Phase 6 run used a taper, so it has no effect on results.

## L3 (low): `blur_fft` shifts even kernels by half a pixel

`blur_fft` rolls by `K // 2`. Blurring with a stored even ×2 kernel therefore lands (−0.56, −0.28) px off (M2 order check). The restoration path is unaffected (`centre="auto"`). Anyone re-blurring with stored ×2 kernels (for example a residual check) should use `psf_frequency_response(centre="auto")`, or the H1 odd kernels.

---

## Checks that passed

| Check | Result | Source |
|---|---|---|
| Stored ×1/×2 PSF = `effective_psf(combine(motion, defocus), f)` | max \|diff\| = 0 on 50 rows (all groups, both factors) | `forward.csv` |
| Stored image regenerated from the logged seed | max \|diff\| = 0 on 50 rows; residual RMS / σ = 0.9996–1.0000 | `forward.csv` |
| BSNR calibration | measured − target within −0.0017 … +0.0037 dB on 20 random rows (all 4 levels) | `bsnr.csv` |
| Even-kernel centring in Wiener/CLS | offset (−0.500, −0.500) ± 0.002; restored shift 0.015 px (`auto`) vs 0.70 px (`pixel`) | `oracle.csv` |
| Algorithms are correct on consistent data | noise-free circular data, odd kernels: Wiener K = 1e-8 median 56–66 dB, CLS 50–58 dB. Even ×2 kernels: 31 dB, because a 2-px box has an exact zero at Nyquist. Shift ≤ 0.01 px throughout | `oracle.csv` |
| Shift estimator calibration | true 0 / 0.25 / 0.5 / 1 px → measured 0.00 / 0.22 / 0.49 / 1.00 | `shift_calibration.csv` |
| Wiener (constant K) vs `skimage.restoration.wiener(reg=[[1]])` | max \|diff\| 9.8e-7 (K = 1e-4), 1.8e-7 (K = 1e-2) | test |
| CLS vs `skimage.restoration.wiener` (Laplacian) | max \|diff\| 1.7e-7, 5.0e-8 | test |
| RL vs `skimage.restoration.richardson_lucy` (same start) | max \|diff\| 4e-8 / 9e-8 / 1.8e-7 at k = 1 / 10 / 50 | test |
| RL adjoint is the flipped kernel (correlation) | one iteration equals `f·Hᵀ(g/Hf)` to 1e-6; differs from `f·H(g/Hf)` by > 1e-2 | test |
| Interior SSIM vs `skimage.metrics.structural_similarity` | \|diff\| 2.2e-16 | test |
| PSNR/SSIM margins and clipping, Stage 8 vs my scoring | same functions (`compute_interior_psnr/ssim`); margin 12 at ×1 and 6 at ×2 in both; reference `downsample(clean, f)` in both; both clip the estimate to [0, 1] before scoring | code read |

---

## What must be fixed before extending the grids and rerunning

1. **H1: required.** Give RL odd, centred ×2 kernels (the H1/M2 candidate, or an equivalent fix in `effective_psf`). Only the stored `_psf` arrays change, not the images. Owners: Ishit (`effective_psf`) and Ashish (RL guard).
2. **M3: required, my code.** Compare oracle and blind at matched parameters, or select per group; retract surprise 3.
3. **M2: comes with fix 1.** Label ×2 oracle results as approximate.
4. **M1: team decision before the rerun, because it changes the degraded images.** Either a wide flat margin (≥ 26 px) or circular degradation; or keep the data and document it. It does not block the planned extension, which moves towards *larger* ε / K / λ and more RL iterations, where its effect is smallest.
5. L1–L3: no action needed for the rerun.
