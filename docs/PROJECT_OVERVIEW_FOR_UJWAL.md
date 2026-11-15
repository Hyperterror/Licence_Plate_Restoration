# Project Overview for Ujwal (steps 3, 6, 7)

**Project:** CS7.404 Digital Image Processing, Monsoon 2026. *Classical Restoration of Blurred License Plate Images*
**Written:** 2026-11-15, on branch `ujwal/psf-ocr-scoring` (from `main` @ `a743221`)
**Machine:** Windows 11, Python 3.12.10, 24 logical cores, NumPy 2.2.6, OpenCV 4.12.0.88

Every number in this document was measured on this machine in this session, or read from a file in the repo (the file is named). Nothing is estimated unless it is marked **estimate**.

---

## 0. Setup status (Phase 0)

| Check | Result |
|---|---|
| Clone + branch `ujwal/psf-ocr-scoring` | done |
| `.venv` + `requirements.txt` + `pytesseract 0.3.13` | done (`.venv/` added to `.git/info/exclude`, not to `.gitignore`) |
| **Tesseract binary** | **not installed**. Blocks Phase 4 only. Install: `winget install --id UB-Mannheim.TesseractOCR` (or the UB-Mannheim installer from GitHub), then make sure `C:\Program Files\Tesseract-OCR` is on `PATH` |
| `pytest` on a fresh clone | **458 passed, 4 failed, 6 skipped**. All 4 failures are in `tests/test_stage8_benchmark.py` and come from `scipy` / `scikit-image` missing from `requirements.txt` (issue I-5) |
| `pytest` after `pip install scipy scikit-image` | **462 passed, 6 skipped** (all 6 skips: `CCPD2019/ccpd_base is not available`) |
| Font-fallback failures | **Do not occur here**: `C:\Windows\Fonts\arialbd.ttf` exists, so the renderer uses the same font as Ishit. I can't confirm the Linux/Mac cause from this machine; the two tests you named both pass |
| Degraded grid | regenerated in about 7 min: `degraded.npz` 494,281,773 bytes (≈471 MiB), `degraded.csv` **8400 rows**, 1050 plates, unique keys, exactly 1050 rows per (`bsnr_db`, `downsample_factor`) cell |

---

## 1. The problem and the main question

### 1.1 The forward model

```
g = D( h * f ) + n
```

| Symbol | Meaning | Where it lives |
|---|---|---|
| `f` | the sharp plate | `plates.npz` (step 1) |
| `h` | the PSF (blur kernel): a motion line, a defocus disc, or both convolved | `psf_builder.py` (step 2) |
| `*` | 2-D convolution, done by FFT with reflect padding | `degradation.blur_fft` |
| `D` | block-mean downsampling by 1 or 2 | `degradation.downsample` |
| `n` | Gaussian noise at a target BSNR (`10·log10(var(h*f)/σ²)`) | `degradation.add_noise` |

Restoration tries to undo `h` (and live with `n`). Every restoration filter has a knob: Wiener `K`, CLS `λ`, Richardson–Lucy iterations `k`. Turning the knob trades **noise amplification** (too little regularisation) against **over-smoothing** (too much).

### 1.2 The thesis: fidelity ≠ legibility

PSNR and SSIM ask: *is the restored image close to the original, pixel by pixel?* A plate reader asks: *can the characters be told apart?* The two can disagree. A strongly regularised result is smooth, so its squared error is small (high PSNR), but it can also wash out the thin gap that separates `8` from `B`. A lightly regularised result has visible ringing and noise (lower PSNR), but its edges might be crisper. So the parameter that maximises PSNR need not be the one that maximises OCR accuracy. Measuring that gap is the project.

* **Q1 (primary):** for each filter and severity, is `argmax_param PSNR == argmax_param OCR accuracy`? If not, how much accuracy do we lose by tuning on PSNR?
* **Q2:** what does *blind* PSF estimation (my step 3) cost compared with the *oracle* (true, stored) PSF?
* **Q3:** does restoration create **silent failures** (wrong read, confidence ≥ τ) rather than **honest failures** (wrong read, confidence < τ)? A silent failure is the dangerous one, because a downstream system would trust it.

Without OCR (steps 6 and 7) none of these three questions can be answered. That is why my part is the bottleneck.

---

## 2. The 8-step pipeline and ownership

| # | Step | Owner | Status | Module(s) |
|---|---|---|---|---|
| 1 | Clean plates (synthetic Indian + CCPD crops) | Ishit | done | `renderer.py`, `ccpd_loader.py`, `dataset_writer.py` |
| 2 | Degradation (PSF, blur, decimate, noise, grid) | Ishit | done | `psf_builder.py`, `degradation.py` |
| **3** | **Blind PSF estimation (spectrum + cepstrum)** | **Ujwal** | **missing** | `psf_estimation.py` (new) |
| 4 | Restoration (inverse, Wiener, CLS, RL) | Ashish | done | `restoration.py` |
| 5 | Binarization + segmentation | Ishit | done | `binarizer.py` |
| **6** | **OCR (Tesseract, line + per-character)** | **Ujwal** | **missing** | `ocr.py` (new) |
| **7** | **Scoring (CER, outcome, calibration; reuse PSNR/SSIM)** | **Ujwal** | **missing** | `scoring.py` (new) |
| 8 | Experiments | Ashish | restoration-only benchmark done; OCR-based experiments blocked on 6/7 | `experiments/` |

Hand-offs that concern me (from `Work_Division.pdf`):

* **In:** degraded image and true PSF (Ishit), restored image (Ashish), binary plate and crops (Ishit).
* **Out:** estimated PSF → Ashish (step 4); one result row per run (text, confidence, scores, outcome) → Ashish (step 8).

---

## 3. What exists now

### 3.1 Public functions I will call

| Module | Function | Notes |
|---|---|---|
| `psf_builder` | `make_motion_psf(length, angle)` | **half-length**, integer; kernel `(2L+1)²`; returns `[[1]]` for `L=0` |
| | `make_defocus_psf(radius)`, `combine_psfs(m, d)`, `psf_is_valid(psf)` | `psf_is_valid` requires **odd** size |
| `degradation` | `blur_fft`, `downsample`, `add_noise`, `effective_psf(psf, factor)` | |
| `restoration` | `inverse_filter(g, h, eps)`, `wiener_filter(g, h, K)`, `cls_filter(g, h, regularization)`, `richardson_lucy_filter(g, h, iterations, initial_estimate=…)`, `wiener_k_from_bsnr(bsnr)` | all take `centre="auto"`, so even-sized factor-2 kernels are fine; Wiener/CLS ≈ 7 ms, RL(100) ≈ 340 ms on a 96×336 plate (measured) |
| `binarizer` | `binarize(img) → uint8 {0,255}, 0 = ink`, `segment_characters(binary) → crops`, `character_boxes(binary) → (x,y,w,h)` | polarity is automatic |
| `experiments/stage8_utils` | `compute_interior_psnr(est, ref, margin=12)`, `compute_interior_ssim(est, ref, margin=12)`, `compute_all_metrics` (clips to [0,1] first) | SSIM ≈ 13 ms per plate (measured) |

### 3.2 Data

| File | Content |
|---|---|
| `data/plates.npz` | `synthetic_imgs (600, 96, 336)`, `synthetic_text (600,)` like `CH 63 NG 3078`; `base_imgs (400, 92, 256)`, `base_text (400,)`; `blur_imgs (50, 92, 256)`, `blur_text (50,)`. All `float32` in [0,1] |
| `data/degraded/degraded.npz` | `<key>_img` and `<key>_psf` for 8400 keys. Factor 1: `(96, 336)` / `(92, 256)`; factor 2: **`(48, 168)`** / **`(46, 128)`** |
| `data/degraded/degraded.csv` | `plate_id, blur_length, angle, defocus_radius, bsnr_db, downsample_factor, seed, key, true_text`. No `source` column: derive it from the `plate_id` prefix |

Ground truth, checked here: all 600 synthetic texts are 13 chars (10 alphanumerics + 3 spaces); all 400 `ccpd_base` and 50 `ccpd_blur` texts are **exactly 6 alphanumeric chars**, with no spaces and the Chinese province character already removed.

**Blur groups (per plate, measured from the CSV):**

| Group | Rule | All | synthetic | ccpd_base | ccpd_blur |
|---|---|---|---|---|---|
| pure motion | `L>0, R=0` | **185** | 111 | 66 | 8 |
| mixed | `L>0, R>0` | 822 | 462 | 319 | 41 |
| pure defocus | `L=0, R>0` | **34** | 22 | 11 | 1 |
| no blur | `L=0, R=0` | 9 | 5 | 4 | 0 |

Each plate has 8 rows (4 BSNR × 2 factors), so pure-motion synthetic gives 888 rows to validate step 3 on.

### 3.3 Ashish's benchmark: key results

Source: `docs/stage8_final_experimental_report.md`, `experiments/results/stage8/`. It uses **two fixed kernels** (small `L=3, θ=8°`, 7×7; large `L=21, R=4, θ=8°`, 51×51) on **synthetic plates 0–19**, regenerated on the fly. **It never touches `degraded.npz`**, so the 8,400-image grid has not been restored by anyone yet.

| Finding | Number (deployable params, N=20) |
|---|---|
| Inverse filter collapses under any noise | ≈3.1 dB PSNR in C02/C03 |
| CLS best under Gaussian noise | small blur: 26.21 dB @30 dB, 22.89 dB @20 dB |
| Large ill-conditioned blur is hard for everyone | C08 (51×51, 30 dB): CLS 16.45, Wiener 15.41, RL 11.75 dB |
| RL wins under Poisson low flux | C04: RL 23.42 vs CLS 21.14 dB |
| Parameter grids (oracle sweep) | `K, λ ∈ {1e-5, 1e-4, 1e-3, 1e-2, 1e-1}`, RL `k ∈ {1, 5, 10, 15, 20, 30, 50, 100}` |
| Readability | only a *proxy*: number of segmented crops, because OCR did not exist |

These are the grids I will reuse for E1.

---

## 4. The frozen contract

* Images: grayscale `float32` in [0,1], 0 = black. Convert to 8-bit only right before OCR.
* PSFs sum to 1 and are centred. They are odd-sized at full resolution only: **factor-2 stored PSFs are even-sized for about half the grid**, so `psf_is_valid` returns False on them by design.
* Angles: degrees CCW from +x; rows grow downward, so the direction vector is `(cos θ, −sin θ)`.
* Plate shapes: `(96, 336)` synthetic, `(92, 256)` CCPD, including an 8 px grey (128/255) margin.
* `binarize` returns `uint8`, **0 = ink**, 255 = paper; polarity is `"auto"`. Never pass `"dark"` for CCPD.
* Stored PSFs are resolution-matched: **never rebuild them from the CSV**.
* **`make_motion_psf(length, …)` takes a half-length**: `length=15` → 31×31 kernel → 31 px smear. Grid `blur_length` 0–21 means a smear of 0–43 px.
* `add_noise` calibrates amplitude after clipping.
* Library rules (AST-enforced in `tests/test_integration.py`): no scipy/skimage/sklearn/torch/tf/keras imports and no `np.histogram/convolve/correlate/percentile` inside `license_plate_restoration/`. `cv2` is limited to I/O, perspective warp, `getRotationMatrix2D`+`warpAffine` (+`INTER_LINEAR`), `ROTATE_*`, `connectedComponentsWithStats`. **Consequence for me: no `cv2.resize` and no `cv2.copyMakeBorder`.** OCR upscaling and padding must be NumPy (`np.repeat`/own bilinear, `np.pad`).

---

## 5. What is missing

1. **Step 3:** no blind estimator exists. Ashish's "oracle vs blind" comparison has never been run (Q2 unanswerable).
2. **Step 6:** no OCR. Ashish substituted the "segmented crop count" as a readability proxy (Q1 unanswerable).
3. **Step 7:** no edit distance, CER, outcome classifier or calibration (Q3 unanswerable). PSNR/SSIM exist in `experiments/stage8_utils.py` and I will reuse them.
4. **No experiment on the real grid.** Phase 6 will be the first restoration run on `degraded.npz`.

---

## 6. Issues found (flagged, not fixed)

### Ones you already knew. Status:

| # | Issue | Status / evidence |
|---|---|---|
| I-1 | Ashish's report calls our plates "Chinese GA 36-2007 blue plates" | **Confirmed**, in §B.4 and §I.4 of `stage8_final_experimental_report.md`, which also claim "440×140, 7 characters". The plates are synthetic Indian, 10 alphanumerics, 96×336 |
| I-2 | "Blur length" is ambiguous (half-length) | **Confirmed and wider than expected.** Ashish's "L=21 px" and the 51×51 kernel = `2·21+1 + 2·4`: a 43 px smear plus a disc. Also `Work_Division.pdf` "motion blur 15 px" (actually 31 px). Proposal: plots say `smear = 2L+1 px` |
| I-3 | Results depend on the installed font | Not reproducible here: Windows has `arialbd.ttf`, so this machine matches Ishit's. Every reported number should name the font |
| I-4 | 8 px (Ishit) vs 12 px (Ashish) scoring margin | Confirmed. `stage8_utils` defaults to `margin=12` (6 at factor 2), and its SSIM is tested against skimage with those margins |

### New ones

| # | Issue | Evidence | Who |
|---|---|---|---|
| I-5 | `requirements.txt` lacks `scipy` and `scikit-image`, which `tests/test_stage8_benchmark.py` and `stage8_utils.py` need | Fresh clone: 4 failures. Worse, `compute_paired_ttest_detailed` **silently returns `None` p-values/CIs** without scipy instead of failing | Ashish (suggest a `requirements-dev.txt`) |
| I-6 | **Table G.1 of Ashish's report does not match his own raw JSON** | Recomputed from `results/stage8/raw/raw_C0*.json` (mean ± sample std, N=20), see the table below | Ashish |
| I-7 | Protocol says 10 seeds; report and raw data use 20. Report says Python 3.14 / NumPy 2.3.4, but `requirements.txt` pins NumPy 2.2.6 | doc text vs `raw_*.json` | Ashish (doc only) |
| I-8 | The prompt's (and Ishit's §10) groups 194 / 43 / 9 overlap: 194 = 185 + the 9 unblurred, 43 = 34 + the same 9 | §3.2 table | everyone (labels only) |
| I-9 | `ccpd_blur` plates are in the grid, but their "true" PSF is only the *synthetic* part of their blur (the real camera blur is unknown) and there is no clean reference. Oracle-vs-blind, PSNR and SSIM are meaningless for them | `run_degradation_grid` loops over all 3 sources | me: exclude them from E1/E4 numbers, OCR-only gallery |
| I-10 | CCPD images still show the Chinese province glyph and a `·` separator (`皖A·58M83`); ground truth is `A58M83`. With an `A–Z0–9` whitelist, Tesseract will read the province glyph as some Latin letter | `preview_ccpd_base.png` | me: mask the leftmost glyph in OCR (decide in Phase 4 with numbers) |
| I-11 | The synthetic plate's 2 px black frame sits within a few px of the glyphs, and some glyphs touch it (e.g. `PY 37 SY 6504`). It also joins the grey margin into one ring. Both will confuse line-mode Tesseract | `preview_synthetic.png`; Ishit: only 47/60 plates segment to exactly 10 | me: blank border-touching components before line OCR |
| I-12 | Ishit's report says factor-2 synthetic plates are `(46, 168)`; they are `(48, 168)` (CCPD `(46, 128)`) | measured | Ishit (typo) |
| I-13 | `richardson_lucy_filter` has no snapshot output, though `Work_Division.pdf` step 4.3 asks for "snapshots at several iterations from a single run". An RL sweep then costs 1+5+…+100 = 231 iterations per image instead of 100 | signature | Ashish. I'll test whether chaining via `initial_estimate` is exactly equivalent and use it only if it is |
| I-14 | `compute_interior_ssim` uses `np.convolve`, so moving it into the package (as `Work_Division.pdf` step 7.1 implies) would fail the AST guard unless rewritten | `stage8_utils.py:108` | your call. My recommendation: leave it in `experiments/` and import it |
| I-15 | The blind estimator in the brief models **motion only**. On the 822 mixed plates the estimated PSF is mis-specified even if length and angle are perfect, so part of the Q2 gap there comes from the model, not from estimation error | design | your call (D-4) |

**I-6 detail.** Reported values are from Table G.1; recomputed values come from Ashish's raw JSON in this repo.

| Cell | Column | Report | Raw JSON |
|---|---|---|---|
| C01 | degraded | 7.8 ± 1.2 | 6.7 ± 2.2 |
| C02 | Wiener | 8.2 ± 1.1 | 9.9 ± 0.3 |
| C02 | CLS | 9.6 ± 0.7 | 9.8 ± 0.5 |
| C03 | Wiener | 6.8 ± 1.8 | 9.8 ± 0.6 |
| C08 | CLS | 4.8 ± 1.6 | 8.0 ± 1.8 |
| C08 | RL | 1.8 ± 1.1 | 0.0 ± 0.0 |
| E3 | degraded / CLS | 1.2 ± 0.8 / 2.3 ± 1.2, "7 expected" | 1.2 ± 1.9 / 2.3 ± 2.7, 6 expected |

So the narrative "CLS prevents glyph merging" (vs Wiener) isn't supported by the data in C01–C03, where Wiener matches or beats CLS. The E3 means match but the spreads don't. This is worth raising with Ashish before anyone quotes Table G.1.

---

## 7. Primer: the maths behind my three steps

### Step 3: blind PSF estimation

* **Why stripes.** A horizontal motion blur of `N` px is a box of length `N`. Its Fourier transform is a sinc, `|H(u)| = |sin(πNu)/(N sin(πu))|`, which is zero at `u = k/N`. In 2-D the box is thin across the motion, so `H` is constant across it: the zeros form **lines perpendicular to the blur direction**, spaced `1/N` apart. `log|G| = log|F| + log|H|`, and the stripes survive because `F` (text) is broadband.
* **Angle.** Rotate the log-spectrum by θ and sum along one axis. When the summing direction lines up with the stripes, the dark lines add coherently and the projection oscillates strongly (high variance). At any other angle they blur out. So `θ̂ = argmax variance`, then convert stripe orientation to blur direction (they differ by 90°, and rows grow downward).
* **Length.** `log|H|` is (nearly) periodic in frequency with period `1/N`. A Fourier transform of something periodic with period `1/N` peaks at "quefrency" `N`. The **cepstrum** `IFFT(log|G|)` therefore has a pronounced **negative** dip at distance `N` from the origin along the blur direction. Search for the minimum in `[3, l_max]`.
* **What can go wrong.** (a) Noise fills in the spectral zeros (low BSNR → shallower stripes). (b) The plate is only 96 px tall (48 at factor 2), so near-vertical blurs have few frequency samples; the zero-padding to a square helps interpolate but adds no information. (c) A defocus disc adds its own ring of zeros (Bessel `J1`), which can hijack both the projection and the cepstrum dip (I-15). (d) Strong periodic structure in the plate itself (regular character pitch ~31 px, the frame) produces its own cepstral peaks. (e) Short blurs (`2L+1 ≤ 5`) have their first zero near Nyquist, so they're hard to see.

### Step 6: OCR

Tesseract's LSTM engine (`--oem 1`) expects dark text on a light background, with x-height around 20–40 px and a quiet zone. `--psm 7` treats the image as one text line, and `--psm 10` as one character. Confidence comes from `image_to_data`, per word, 0–100. It's a *calibrated-ish* score, which is exactly what Q3 tests.

### Step 7: scoring

* **Levenshtein:** DP table `D[i][j] = min(D[i-1][j]+1, D[i][j-1]+1, D[i-1][j-1]+[a_i≠b_j])`. The backtrace from `D[m][n]` yields aligned pairs (substitutions give the confusion matrix).
* **CER** = distance / len(truth). It can exceed 1 (many insertions), so I'll report CER raw and accuracy as `max(0, 1 − CER)`.
* **ECE:** bin predictions by confidence and compute `Σ_b (n_b/N)·|acc_b − conf_b|`. 0 means confidence means what it says.

---

## 8. Plan for Phases 3–6

### Phase 3: `license_plate_restoration/psf_estimation.py`

```python
def hann2d(shape) -> np.ndarray
def preprocess(img, pad_to: int | None = None) -> np.ndarray      # mean-sub, Hann, zero-pad to square pow2
def log_spectrum(img, pad_to=None) -> np.ndarray                  # fftshift(log1p|FFT|)
def estimate_angle(log_spec, angles=np.arange(180)) -> tuple[float, np.ndarray]   # blur direction, scores
def cepstrum(img, pad_to=None) -> np.ndarray                      # fftshift(real(ifft2(log1p|FFT|)))
def estimate_length(cep, angle, l_min=3, l_max=45) -> tuple[int, float, np.ndarray]   # smear px, dip depth, profile
@dataclass class PSFEstimate: psf, smear_length, half_length, angle, confidence, angle_scores, length_profile
def estimate_motion_psf(img, *, l_max=45, pad_to=None) -> PSFEstimate
```
* Tests (`tests/test_psf_estimation.py`): convention pin against `make_motion_psf` (horizontal, 45°, 90°, 135°); noise-free recovery within 1 half-length unit and 3° for several (L, θ); `psf_is_valid(est.psf)`; angle-error wrap; AST guards still pass.
* `experiments/run_psf_estimation_eval.py` → `experiments/results/psf/psf_eval.csv` + figures (median error vs BSNR per angle bin; success rate per group, by factor).
* Order: build on the 185 pure-motion plates first, then the other groups.

### Phase 4: `license_plate_restoration/ocr.py`

```python
def tesseract_available() -> bool
def normalize_text(s: str) -> str                                  # uppercase alnum only
def scoring_text(true_text: str) -> str                            # same, for ground truth
def upscale(img_u8, factor: int) -> np.ndarray                     # NumPy, no cv2.resize
def prepare_plate(binary, *, source, target_char_h=36, border=16) -> np.ndarray   # strip frame/ring, CCPD province glyph, upscale, pad
def ocr_line(binary, *, source) -> tuple[str, float]               # psm 7, whitelist, min word conf
def ocr_characters(crops, *, factor) -> tuple[list[str], list[float]]   # psm 10, pad 4–8, ×2–3 at factor 2
@dataclass class OCRResult: line_text, line_conf, char_texts, char_confs, char_text
def read_plate(restored, *, source, downsample_factor) -> OCRResult
```
* Gate script `experiments/run_ocr_gate.py`: 600 clean synthetic + 400 clean CCPD base. Must reach **≥ 95 % char accuracy on clean synthetic**. If not, sweep upscale, border, gray vs binary, opening/closing and report the table.
* Tests skip if `tesseract_available()` is False.

### Phase 5: `license_plate_restoration/scoring.py`

```python
def levenshtein(ref, hyp) -> int
def align(ref, hyp) -> tuple[int, list[tuple[str | None, str | None]]]
def cer(ref, hyp) -> float ;  def char_accuracy(ref, hyp) -> float ;  def exact_match(ref, hyp) -> bool
def classify_outcome(ref, hyp, conf, tau=70.0) -> str              # "correct" | "honest" | "silent"
OUTCOME_TAUS = (50.0, 70.0, 85.0)
def confusion_counts(pairs_iter) -> dict[tuple[str, str], int]
def reliability_bins(confs, correct, n_bins=10) -> list[dict]
def expected_calibration_error(confs, correct, n_bins=10) -> float
```
PSNR/SSIM: import `compute_interior_psnr/ssim` from `experiments/stage8_utils.py` in the runner (not in the package).

### Phase 6: `experiments/run_ocr_benchmark.py`

`--limit N` picks N plate_ids (stratified synthetic / ccpd_base; ccpd_blur excluded from quantitative cells, I-9). Per degraded row: PSF mode ∈ {oracle, blind} × {none, inverse ε=1e-12, Wiener 5 K, CLS 5 λ, RL 8 k}. `multiprocessing.Pool`. Restored images are cached per `(key, psf_mode, method, param)` as `.npy` under a git-ignored cache dir; results are appended to CSV incrementally, so a rerun skips finished rows. Order: E0 → E1 → E4 → E6, showing you numbers after each.

**Cost, estimate only, to be measured:** 100 plates × 8 conditions × 2 PSF modes × 20 settings ≈ 32,000 restored images, each needing 1 line + about 10 character Tesseract calls. If Tesseract is ~50 ms per call, that's several CPU-hours, which is fine on 24 cores but not instant. I'll time E0 first and reduce (e.g. char-mode only at the PSNR-best and accuracy-best params) if needed, telling you before I do.

---

## 9. Decisions I need from you before Phase 3

| # | Question | My recommendation |
|---|---|---|
| D-1 | Install Tesseract: `winget install --id UB-Mannheim.TesseractOCR` | You run it (or tell me to). Needed by Phase 4 |
| D-2 | Scoring margin for PSNR/SSIM | **12 px full / 6 px factor-2** (Ashish's, already cross-checked against skimage), so step 7 and step 8 numbers agree. Ishit's argument (exclude the grey margin) is satisfied by 12 too |
| D-3 | "Within 1 px" for length: on the half-length `L` or on the smear? | Score the **half-length** (`|ΔL| ≤ 1` ⇔ smear within 2 px), because `make_motion_psf` only takes integer `L`. Also report the raw smear error. At factor 2, compare with `L/2` |
| D-4 | Mixed motion + defocus (822 plates) | Do the brief's motion-only estimator first and report mixed separately. Defocus-radius estimation (the cepstrum ring) is a stretch goal, if time allows |
| D-5 | Anything from §6 you want raised with Ashish/Ishit now (I-5, I-6, I-13 are the important ones) | Raise I-6 soon, before the report is assembled |
