# Proposed fixes: `effective_psf` (Ishit) and an RL positivity guard (Ashish)

This follows `docs/code_review_team.md` (H1, M2). The team decided to adopt the odd, centred, non-negative ×2 kernel.

- Nothing here has been applied to `license_plate_restoration/`.
- Both diffs were applied in a throwaway worktree (base commit `d8c5e7c`) and the full test suite was run there. The results are below.
- Until the fix lands, the Phase 6 rerun code computes the same kernel in `experiments/kernels.py` (`effective_psf_centred`, identical code).

**What the new kernel is**
- The ×2 kernel becomes the response of `D(h * ·)` to one low-resolution pixel. A 2×2 block of unit mass, aligned with the decimation cells, is blurred with `h` at full resolution and block-averaged.
- The block and the cells share one grid, so the kernel is:
  - **odd** (`2·ceil(r/2) + 1` per axis);
  - **centred** on its middle sample (`psf_centre_offset` = (0, 0), so no half-pixel ramp is needed);
  - **non-negative**;
  - normalised to sum to 1.
- Checked for all 22 × 6 (half-length × defocus) combinations in the grid. It is identical, to 7e-9, to the candidate evaluated in the review.

**Measured effect** (from the review, 50 ×2 grid rows, `experiments/results/code_review/effpsf.csv`)
- RL no longer collapses: the worst PSNR at k = 50 goes from 0.99 dB to 13.0 dB, and no output is all zero.
- The 1×1-delta case (defocus R = 1) disappears; it becomes a 3×3 kernel.
- Worst-case model error falls from 8.9σ to 5.8σ at 40 dB.
- Wiener at K = 1e-4 improves by +1.9 dB (median), and is better on 33 of 50 rows.

**Regeneration cost**
- Only the `<key>_psf` arrays at factor 2 change.
- The degraded images are untouched, and they regenerate bit-for-bit from the logged seeds. So `run_degradation_grid` can simply be re-run: same seed, same images, new ×2 kernels.
- After regeneration, `experiments.kernels.check_stored_matches` should return 0.

---

## 1. For Ishit: `license_plate_restoration/degradation.py::effective_psf`

### The diff

Apply with `git apply` from the repository root.

```diff
diff --git a/license_plate_restoration/degradation.py b/license_plate_restoration/degradation.py
index 7d8a7a9..c4c8f1f 100644
--- a/license_plate_restoration/degradation.py
+++ b/license_plate_restoration/degradation.py
@@ -251,11 +251,12 @@ def measure_bsnr(clean: np.ndarray, noisy: np.ndarray) -> float:
 def effective_psf(psf: np.ndarray, factor: int) -> np.ndarray:
     """Return the blur kernel as seen by an image decimated by ``factor``.
 
-    Block-mean decimation is itself a filter (a ``factor x factor`` box followed
-    by picking every ``factor``-th sample).  Filtering with ``psf`` and then
-    decimating is equivalent to filtering with ``psf * box`` and decimating, so
-    the kernel that belongs to the *low-resolution* image is
-    ``decimate(psf * box)``.  It is renormalised to sum to 1.
+    Block-mean decimation ``D`` is a ``factor x factor`` box followed by keeping
+    one sample per block.  The low-resolution kernel is the response of
+    ``D(h * .)`` to one low-resolution pixel: a ``factor x factor`` block of
+    unit mass, aligned with the decimation cells, is blurred with ``psf`` at
+    full resolution and block-averaged.  Because the block and the cells share
+    one grid, the response is centred on a low-resolution sample.
 
     Deconvolution of a decimated image must use this kernel, not the
     full-resolution one, otherwise the blur is modelled twice as wide as it is.
@@ -270,24 +271,49 @@ def effective_psf(psf: np.ndarray, factor: int) -> np.ndarray:
     Returns
     -------
     np.ndarray
-        ``float32`` kernel summing to 1.  Its centre is aligned to the nearest
-        low-resolution pixel (a half-pixel quantisation is possible).
+        ``float32`` kernel summing to 1, **odd-sized**
+        (``2 * ceil(r / factor) + 1`` per axis for a kernel of radius ``r``),
+        **centred** on its middle sample and **non-negative** (FFT round-off
+        below 0 is clipped).  No half-pixel re-centring is ever needed, which
+        keeps Richardson-Lucy's positivity assumption intact (review H1).
+
+    Notes
+    -----
+    The previous version returned ``downsample(blur_fft(psf, box))``: it
+    reflect-padded the kernel, cropped it to ``floor(N / 2)`` (even for half of
+    the grid's kernels, a 1x1 delta for a 3x3 defocus disc) and needed a
+    half-pixel phase ramp downstream.  See ``docs/code_review_team.md``
+    (H1, M2) for the measurements.
     """
-    psf = np.asarray(psf, dtype=np.float32)
+    kernel = np.asarray(psf, dtype=np.float64)
     factor = int(factor)
     if factor < 1:
         raise ValueError(f"factor must be >= 1, got {factor}")
-    if factor == 1 or psf.size == 1:
+    if factor == 1 or kernel.size == 1:
         # No decimation, or a 1x1 delta PSF: decimating a delta is a delta.
-        return psf.copy()
+        return kernel.astype(np.float32).copy()
 
-    box = np.full((factor, factor), 1.0 / (factor * factor), dtype=np.float32)
-    smoothed = blur_fft(psf, box)              # h * box, same shape
-    reduced = downsample(smoothed, factor)     # pick every factor-th sample
-    total = float(reduced.sum())
-    if total <= 0:
+    kh, kw = kernel.shape
+    ry, rx = kh // 2, kw // 2
+    hy, hx = -(-ry // factor), -(-rx // factor)            # ceil(r / factor)
+    ny, nx = 2 * hy + 1, 2 * hx + 1                         # low-res size, odd
+    canvas = np.zeros((ny * factor, nx * factor))
+    canvas[hy * factor:(hy + 1) * factor, hx * factor:(hx + 1) * factor] = 1.0
+
+    # Circular convolution on a canvas that already holds the whole support
+    # (hy * factor >= ry, hx * factor >= rx, so nothing wraps), kernel centre
+    # at the origin.
+    padded = np.zeros_like(canvas)
+    padded[:kh, :kw] = kernel
+    padded = np.roll(padded, (-ry, -rx), axis=(0, 1))
+    blurred = np.real(np.fft.ifft2(np.fft.fft2(canvas) * np.fft.fft2(padded)))
+
+    low = blurred.reshape(ny, factor, nx, factor).mean(axis=(1, 3))
+    low = np.maximum(low, 0.0)
+    total = float(low.sum())
+    if total <= 0.0:
         return np.array([[1.0]], dtype=np.float32)
-    return (reduced / total).astype(np.float32)
+    return (low / total).astype(np.float32)
 
 
 # --------------------------------------------------------------------------- #
```

### Tests this change breaks, and why

All of these pin the old `floor(N/2)` or even-kernel behaviour, which is exactly what the fix removes:

| Test | Asserts (old behaviour) | Suggested update |
|---|---|---|
| `test_degradation_grid.py::test_effective_psf_factor2_shrinks_and_normalises` | 13×13 → 6×6 | 13×13 → 7×7; odd; sum 1; `psf_centre_offset == (0, 0)` |
| `test_degradation_grid.py::test_grid_images_and_psfs_are_consistent` | stored ×2 size ≈ N/2 within 1 | size == `2*ceil((N//2)/2)+1` |
| `test_restoration.py::test_response_accepts_stored_factor_two_kernels` | an 18×18 stored kernel | build the even kernel by hand (the function still has to accept one) |
| `test_restoration_audit.py::test_psf_centre_offset_follows_the_kernel_parity` (×6) | even ×2 kernels, offset −0.5 | build even kernels by hand; add "×2 kernels are odd with offset 0" |
| `test_restoration_audit.py::test_auto_centre_removes_the_stored_kernel_displacement` (×3) | `auto` fixes the even stored kernel | keep, with a hand-built even kernel (Wiener and inverse still need `auto` for such input) |
| `test_restoration_audit.py::test_centre_correction_is_phase_only` | `auto` ≠ `pixel` on a stored ×2 kernel | use a hand-built even kernel |
| `test_inverse_filter.py` / `test_wiener_filter.py::test_even_stored_kernel_keeps_the_decimated_plate_aligned` | the stored kernel is even | hand-built even kernel, or assert alignment on the new odd kernel |
| `test_richardson_lucy.py::test_even_sized_psf_restores_without_half_pixel_shift` | the stored kernel is even, `auto` works in RL | with the guard below RL must refuse it; assert the new odd kernel restores without drift |
| `test_stage8_benchmark.py::test_make_benchmark_psf` | 7×7 at ×2 is 3×3 | 5×5 (see the Stage 8 note) |

Everything else passes: 528 passed, 6 skipped. The `data/degraded`-dependent tests skip in a fresh worktree.

### Stage 8 note (Ashish)

**H1 does not affect Stage 8.** Its ×2 kernels are odd and centred, so no ramp is applied and RL does not collapse:
- 7×7 → 3×3, offset (0, 0);
- 51×51 → 25×25, offset (0, 0).

**The new `effective_psf` would still change those kernels** to 5×5 and 27×27. Measured on 10 synthetic plates, noise-free, ×2:

| Stage 8 kernel | Model error / σ(30 dB) | Wiener K = 1e-3 | RL k = 20 |
|---|---|---|---|
| 7×7, old 3×3 | 1.25 | 29.4 dB | 29.5 dB |
| 7×7, new 5×5 | 1.01 | 33.7 dB | 27.3 dB |
| 51×51, old 25×25 | 0.37 | 16.83 dB | 12.06 dB |
| 51×51, new 27×27 | 0.37 | 16.84 dB | 12.05 dB |

So the published Stage 8 ×2 small-kernel numbers would move if Stage 8 is re-run with the new function. The large-kernel numbers would not. Either re-run those configs, or keep the old function as `effective_psf_legacy` for Stage 8 reproducibility. That is Ashish's call.

---

## 2. For Ashish: positivity guard in `richardson_lucy_filter`

**Why it is needed even after the fix**
- RL needs `h * f ≥ 0` for every `f ≥ 0`. The operator it actually applies is the kernel *after* centring.
- With `centre="auto"`, any kernel whose centre of mass is off its middle sample gets a sub-pixel phase ramp. That makes it a shifted sinc with negative lobes:
  - even kernels: −0.5 px;
  - asymmetric hand-made kernels: for example (−0.4, +0.8) px.
- The predicted image then goes negative, the `eps` floor makes `g / pred` about 1e12, and the estimate collapses to 0 (review H1).
- The guard refuses such an operator up front, with a message that names the cause and the two remedies.
- Round-off on a valid kernel is about 1e-17 × peak. Measured violating cases are −0.09 to −0.12 × peak.

### The diff (`license_plate_restoration/restoration.py`)

```diff
diff --git a/license_plate_restoration/restoration.py b/license_plate_restoration/restoration.py
index 72b0b56..76c29dc 100644
--- a/license_plate_restoration/restoration.py
+++ b/license_plate_restoration/restoration.py
@@ -113,6 +113,15 @@ PSF_SUM_TOL = 1e-5
 # magnitude larger than this floor.
 PSF_NEGATIVE_TOL = 1e-6
 
+# Richardson-Lucy needs a non-negative forward operator (h * f >= 0 for f >= 0).
+# The operator RL actually applies is the kernel *after* centring; a half-pixel
+# phase ramp (``centre="auto"`` on an even-sized kernel) turns it into a
+# shifted sinc with negative lobes.  Lobes below -RL_OPERATOR_NEGATIVE_TOL x
+# peak are refused: they make the predicted image negative and the iteration
+# collapse to an all-zero image (docs/code_review_team.md, H1).  Round-off on a
+# valid kernel is ~1e-17 x peak.
+RL_OPERATOR_NEGATIVE_TOL = 1e-6
+
 # Slack allowed on the [0, 1] image contract, so a float32 round-trip does not
 # trip the range check.
 IMAGE_RANGE_TOL = 1e-4
@@ -1886,6 +1895,17 @@ def richardson_lucy_filter(image, psf, iterations: int = 30, *,
 
     response = psf_frequency_response(psf, degraded.shape, tol=tol,
                                       require_odd=require_odd, centre=centre)
+    # Positivity guard: the spatial operator actually applied must be >= 0.
+    operator = np.real(np.fft.ifft2(response))
+    peak = float(operator.max())
+    if float(operator.min()) < -RL_OPERATOR_NEGATIVE_TOL * peak:
+        raise ValueError(
+            "richardson_lucy_filter needs a non-negative blur operator, but the "
+            f"centred kernel has negative lobes (min {float(operator.min()):.3g}, "
+            f"peak {peak:.3g}).  This happens when centre='auto' re-centres an "
+            "even-sized kernel by half a pixel.  Pass an odd, centred kernel "
+            "(degradation.effective_psf after the H1 fix) or centre='pixel'."
+        )
     adj_response = np.conj(response)
 
     # Sensitivity normalisation: s = H^T 1.
```

### Tests affected by the guard

| Test | Why it fails | Suggested update |
|---|---|---|
| `test_richardson_lucy.py::test_asymmetric_kernel_preserves_conjugate_phase` | asymmetric kernel under `auto` → guard raises | pass `centre="pixel"` (the conjugate-phase property is unchanged) |
| `test_richardson_lucy.py::test_even_sized_psf_restores_without_half_pixel_shift` | see above | assert `ValueError` for the even kernel under `auto` |
| `tests/test_restoration_reference.py::test_richardson_lucy_uses_the_flipped_kernel` (mine) | asymmetric kernel under `auto` | already changed to `centre="pixel"` on my branch, so it passes with or without the guard |

**Alternative, if a hard refusal is too strict**
- Check at run time instead, raising only when the predicted image actually goes below `-eps`.
- This accepts mild cases that happen not to collapse, but it still leaves RL running on a non-physical operator.
- I recommend the static check.
