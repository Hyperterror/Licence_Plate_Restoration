# Plan: L0 text deblurring (Item 2)

Method: Pan, Hu, Su & Yang, "Deblurring Text Images via L0-Regularized Intensity and Gradient
Prior", CVPR 2014. Implemented **from the paper's equations only**. No published code (including
the authors' MATLAB release) is downloaded, read or adapted. NumPy only, so the AST guards in
`tests/test_integration.py` apply unchanged.

## 1. Model and prior

Blur model: `y = k ⊗ x + n` (circular convolution, as in the rest of the package).

Text prior (paper, eq. 2): `P(x) = σ‖x‖₀ + ‖∇x‖₀`
- `‖x‖₀` counts non-zero pixels.
- `‖∇x‖₀` counts pixels with a non-zero gradient `(∂h x, ∂v x)`.
- A clean text image is mostly flat background with few distinct intensities, so both counts
  are small.

**Polarity convention (our choice, stated as such).** The intensity term assumes the background
is 0, so we work on `z = s·(x − b)`:
- `b` is the background level: the most frequent intensity, from 64 equal bins built with
  `np.bincount`. The median was tried first, but it is pulled towards the text on blurred plates
  (0.75 instead of 1.0 on a synthetic plate), which broke the intensity prior;
- `s = ±1` is chosen so that the text is positive.

The map is affine and the kernel sums to 1, so `k ⊗ z = s·(k ⊗ x − b)`. Kernel estimation on `z`
is therefore exactly kernel estimation on `x`.

## 2. Latent image step (paper, eqs. 5–10): half-quadratic splitting

The step solves

`min_x ‖k ⊗ x − y‖² + λ P(x)`

Auxiliary variables are `u` (for `x`) and `g = (g_h, g_v)` (for `∇x`):

`min ‖k⊗x − y‖² + β‖x − u‖² + μ‖∇x − g‖² + λ(σ‖u‖₀ + ‖g‖₀)`

- **u-step** (per pixel): `u = x` if `x² ≥ λσ/β`, else `0`.
- **g-step** (per pixel): `g = ∇x` if `g_h² + g_v² ≥ λ/μ`, else `0`.
- **x-step** (closed form by FFT):
  `x = F⁻¹[(conj(K)·Y + β·U + μ·(conj(D_h)·G_h + conj(D_v)·G_v)) / (|K|² + β + μ(|D_h|² + |D_v|²))]`
- **Continuation**: `β` starts at `2λσ` and doubles up to `β_max`. For each `β`, `μ` starts at
  `2λ` and doubles up to `μ_max`.
  - We use `β_max = 2³` and `μ_max = 1e3`. On one plate, `μ_max = 1e5` gave the same kernel
    quality (0.63 against 0.62) and ran 35% slower.

## 3. Kernel step (paper, eq. 11): gradient-domain least squares

`min_k ‖∇x ⊗ k − ∇y‖² + γ‖k‖²`

Closed form:

`K = Σ_d conj(F(∂_d x))·F(∂_d y) / (Σ_d |F(∂_d x)|² + γ)`

Then, in this order:
1. Crop to the kernel support.
2. Set negative values to 0.
3. Zero entries below a fraction of the maximum (we use 0.15).
4. Normalise to sum 1.
5. Re-centre on its centre of mass, so that `psf_builder.psf_is_valid` holds (odd size, centred,
   non-negative, sums to 1).

## 4. Coarse-to-fine

- Image pyramid with scale ratio `1/√2`, built with our own bilinear resampling.
- The kernel size at level `l` is the full size scaled by the same ratio, rounded to an odd size
  of at least 3.
- At each level, alternate the latent and kernel steps (3 iterations), then upsample the kernel to
  the next level (bilinear), re-normalise and re-centre.
- `λ` decays per iteration: `λ ← max(λ/1.1, 1e-4)`.
- The coarsest kernel starts as a 3×3 delta.

The maximum kernel size is a parameter. Default: 47 px at ×1 (the grid's longest smear is 43 px)
and 25 px at ×2.

## 4b. Parameters as tuned (before the pilot)

| Parameter | Value | How it was chosen |
|---|---|---|
| `λ` (start) | 4e-3 | Not tuned. |
| `σ` | 1 | Not tuned. |
| `γ` (kernel step) | 50 | Sweep over {2, 50, 500} × threshold {0.05, 0.15} on three noise-free re-blurred plates. |
| Kernel threshold | 0.15 | Same sweep as `γ`. |
| Iterations per level | 3 | Speed. At the first setting (γ = 2, threshold 0.05), one plate gave similarity 0.63 / 0.62 / 0.62 for (5 iterations, `μ_max` 1e5) / (5, 1e3) / (3, 1e3), in 18.7 / 13.9 / 6.8 s. |

- **Disclosure.** Of the three sweep plates, `synthetic_0007` and `ccpd_base_0005` are tuning
  plates, but `synthetic_0003` is a **test** plate. It was used re-blurred and noise-free, not as a
  grid image.
- The chosen values were then checked on noisy grid **tuning** rows (×1, BSNR ≥ 30 dB) as kernel
  similarity to the true kernel:

| Blur | L0 | Cepstrum estimate |
|---|---|---|
| Pure motion (8 images) | 0.83 | 0.94 |
| Mixed (10 images) | 0.97 | 0.53 |

## 5. Final non-blind step

The estimated kernel replaces the cepstrum estimate as a third PSF source, "L0 blind". The
restoration then uses our existing non-blind methods with the frozen selection protocol: Wiener,
CLS and RL, with the Phase 6 grids. TV (Item 1) lives on a separate branch, so it is not used
here. The paper's own final step is not reproduced.

## 6. Fit with the code base

- New module `license_plate_restoration/l0_text_deblur.py`.
  - Public API: `estimate_kernel_l0(image, kernel_size, ...) -> L0Result(psf, latent, info)`.
  - Deterministic: there is no randomness. A `seed` argument is accepted for the interface, and a
    test checks that results are reproducible.
- Experiment runner `experiments/run_l0_benchmark.py`:
  - writes `benchmark_v2/l0/` only;
  - uses `psf_mode = "l0"`;
  - caches kernels per image (`l0/kernels.npz`), then restores and OCRs.
- Kernel error metric, applied to both the cepstrum and the L0 estimate: the maximum normalised
  cross-correlation between the estimated and true kernel over integer shifts (1 = identical up
  to a shift). For the cepstrum estimate we also have the length and angle errors.

## 7. Runtime

- The cost is dominated by the latent step.
  - At full resolution (96×336), one x-step is three FFT pairs.
  - About `log2(β_max/2λσ) × log2(μ_max/2λ)` ≈ 4 × 14 ≈ 56 x-steps per latent step.
- 3 iterations at each of 7–9 levels (kernel size 47) gives several hundred FFT solves per
  image.
- **Measured:** about 7 s per ×1 image. That is with γ = 50, 3 iterations and `μ_max = 1e3`,
  while about 24 other benchmark processes shared the 24 cores, so single-process time is lower.
- **Full grid:** 8,400 kernel estimates plus 300 captured plates come to roughly 60k CPU-seconds.
  That is about an hour on 20 workers, plus OCR for 27 parameter values per image.
- **If the full grid is too slow:**
  - kernel estimation and evaluation run on a stratified subset of the motion test and tuning
    rows (stated size, stratified by source × group × band × BSNR), plus all 300 captured plates;
  - the non-blind methods are restricted to those needed for the comparison.

## 8. Risks

1. **Plates are not documents.** Licence plates have few, large glyphs and a frame. The intensity
   prior was designed for black-on-white documents. The polarity normalisation is our addition and
   may be wrong for low-contrast captured plates.
2. **Short smears and no blur.** The method may return a delta-like kernel (good) or a spurious
   one. We will report kernel error by band, including the `none` group.
3. **Parameter sensitivity** (`λ`, `σ`, `γ`, kernel size). These are tuned on tuning plates only.
4. **Time.** A cut-off applies at Dec 1, 2 PM. If the kernel does not beat the cepstrum estimate
   reliably on the synthetic pilot, the item is parked, documented and left unmerged.
5. **Real blur that is not a straight line** is the main test. The captured plates have no true
   kernel, so the only evidence there is OCR accuracy against unrestored and against the motion
   estimate.
