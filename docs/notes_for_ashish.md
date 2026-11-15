# Notes on the Stage 8 report (from Ujwal)

Hi Ashish, while reading `docs/stage8_final_experimental_report.md` to plug steps 3, 6 and 7 into your benchmark, I checked a few things against the files in the repo (`main` @ `a743221`). Four points are below. Every number here was recomputed from your committed results; the commands are included so you can rerun them. Happy to be told I've misread something.

---

## 1. Table G.1 (segmentation yield) vs the raw JSON

I recomputed `segmented_crops` per cell and method from `experiments/results/stage8/raw/raw_C0*.json` (core cells, `*_deployable` entries, N = 20 trials each) and from `experiments/results/stage8/aggregated/extensions_results.json` (E3, N = 10). Values are mean ± sample std (ddof = 1). Population std (ddof = 0) differs by at most 0.1 and doesn't change any comparison.

| Cell | Source | Degraded | Inverse | Wiener | CLS | RL |
|---|---|---|---|---|---|---|
| C01 | Table G.1 | 7.8 ± 1.2 | 10.0 ± 0.0 | 10.0 ± 0.0 | 10.0 ± 0.0 | 9.8 ± 0.4 |
| C01 | raw JSON | **6.7 ± 2.2** | **9.9 ± 0.3** | **9.9 ± 0.3** | **9.9 ± 0.3** | 9.8 ± 0.4 |
| C02 | Table G.1 | 6.4 ± 1.5 | 0.0 ± 0.0 | 8.2 ± 1.1 | 9.6 ± 0.7 | 9.4 ± 0.8 |
| C02 | raw JSON | **6.5 ± 2.2** | 0.0 ± 0.0 | **9.9 ± 0.3** | **9.8 ± 0.5** | **9.7 ± 0.6** |
| C03 | Table G.1 | 4.2 ± 2.1 | 0.0 ± 0.0 | 6.8 ± 1.8 | 8.6 ± 1.2 | 8.2 ± 1.4 |
| C03 | raw JSON | **6.2 ± 2.0** | 0.0 ± 0.0 | **9.8 ± 0.6** | **9.8 ± 0.5** | **9.4 ± 0.8** |
| C08 | Table G.1 | 0.8 ± 0.9 | 0.0 ± 0.0 | 3.4 ± 1.5 | 4.8 ± 1.6 | 1.8 ± 1.1 |
| C08 | raw JSON | **0.0 ± 0.0** | 0.0 ± 0.0 | **4.3 ± 1.7** | **8.0 ± 1.8** | **0.0 ± 0.0** |
| E3 | Table G.1 | 1.2 ± 0.8 | excluded | 1.8 ± 1.1 | 2.3 ± 1.2 | 1.3 ± 0.9 |
| E3 | raw JSON | 1.2 ± **1.9** | — | 1.8 ± **2.0** | 2.3 ± **2.7** | 1.3 ± **1.9** |

Also:

* G.1 lists 7.0 expected characters for E3. The records store `expected_chars = 6`, which matches `blur_text` (6 characters, province glyph excluded).
* Consequences for the text: in C01–C03 the raw data shows Wiener level with CLS (9.9 vs 9.8, 9.8 vs 9.8). So "CLS achieves 96 % glyph recovery" (C02) and "CLS prevents glyph merging" (C03) as distinctions from Wiener aren't supported. In C08 the CLS advantage is real and larger than reported (8.0 vs 4.3).

Recompute:

```python
import json, numpy as np
for c in ["C01", "C02", "C03", "C08"]:
    t = json.load(open(f"experiments/results/stage8/raw/raw_{c}.json"))
    for m in ["inverse_deployable", "wiener_deployable", "cls_deployable", "richardson_lucy_deployable"]:
        v = [x["restorations"][m]["readability"]["segmented_crops"] for x in t]
        print(c, m, f"{np.mean(v):.1f} ± {np.std(v, ddof=1):.1f}")
    v = [x["degraded"]["readability"]["segmented_crops"] for x in t]
    print(c, "degraded", f"{np.mean(v):.1f} ± {np.std(v, ddof=1):.1f}")
```

## 2. p-values silently become `None` without SciPy

`scipy` and `scikit-image` aren't in `requirements.txt`. On a fresh clone (`pip install -r requirements.txt`, Python 3.12, Windows), `pytest` gives **4 failures** in `tests/test_stage8_benchmark.py`, all because of the missing imports.

The test failures are visible. The more serious part is the fallback in `experiments/stage8_utils.py` (`compute_paired_ttest_detailed`, around line 551): on `ImportError` it returns `p_val = None` and `ci_95 = None` and carries on. With SciPy hidden:

```
compute_paired_ttest_detailed([1.0, 2.0, 3.5, 4.0], [0.5, 1.0, 2.0, 2.5], "a", "b")
-> {'t_stat': 4.700096710803842, 'p_val': None, 'ci_95': None}
```

and the Holm-adjusted field is dropped downstream (`test_compute_pairwise_algorithm_comparisons_and_serialization` fails on the missing `p_val_adjusted_holm`). A rerun of the benchmark in an environment without SciPy would therefore produce result JSON with no inferential statistics, and no error.

Suggestions (your call):
* I've added `requirements-dev.txt` (`scipy`, `scikit-image`, `pytesseract`) on my branch for test/experiment-only dependencies.
* Make the fallback raise, or at least `warnings.warn(...)`, rather than returning `None`.

## 3. "Chinese GA 36-2007 blue plates" wording

`stage8_final_experimental_report.md` §B.4 and §I.4 describe the 20 benchmark plates as "the canonical Chinese standard blue passenger plate layout (GA 36-2007 standard, aspect ratio 440 × 140, 7 alphanumeric characters…)". The plates come from `plates.npz["synthetic_imgs"]`, which are synthetic **Indian** plates from `renderer.py`: format `AA 00 AA 0000` (10 alphanumerics), black on white, 96 × 336 including the 8 px margin, Arial Bold. Figure 1's own caption names one of them (`CH 63 NG 3078`). The CCPD plates (real Chinese) appear only in extensions E1/E3.

## 4. "L = 21 px" is a 43 px smear

`make_motion_psf(length, angle)` takes a **half-length**: the kernel is `(2L+1) × (2L+1)` (docstring, and `report_ishit.md` §5/§7.4). So:

| Text says | Actual |
|---|---|
| "mild motion L = 3 px" (7 × 7) | 7 px smear |
| "severe motion L = 21 px" + R = 4 (51 × 51) | **43 px** smear (43 × 43 motion kernel) convolved with a radius-4 (9 × 9) disc → 51 × 51 |
| Protocol §4.2: "Pure Motion: L = 21 px … (23 × 23 kernel)" | `make_motion_psf(21, 8.0)` is **43 × 43** |

The kernel sizes in the tables are right; only the "px" labels and the E2 kernel size need changing. Ishit suggests labelling axes "smear length 2L+1 px", and I'm doing the same in steps 3/6/7.

---

Two smaller things, in case they're useful: the protocol says 10 seeds while the report and raw data use 20; and the report's environment line says Python 3.14 / NumPy 2.3.4, while `requirements.txt` pins NumPy 2.2.6.
