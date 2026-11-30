# Licence Plate Restoration (CS7.404 DIP project)

Classical restoration of blurred, noisy licence plates: forward model
`g = D(h * f) + n`, blind PSF estimation, inverse / Wiener / CLS /
Richardson–Lucy deconvolution, binarization, OCR and scoring.

## Setup

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt       # Windows; .venv/bin/pip elsewhere
.venv/Scripts/pip install -r requirements-dev.txt   # tests and experiments
```

- `requirements.txt` holds what the `license_plate_restoration` package needs: NumPy, OpenCV, Pillow, matplotlib, pandas and pytest.
- `requirements-dev.txt` adds `scipy`, `scikit-image` and `pytesseract`, which only `tests/` and `experiments/` use:
  - SciPy supplies the paired t-tests and Holm correction in `experiments/stage8_utils.py`, which raise an error without it;
  - scikit-image is the reference implementation the tests cross-check against;
  - pytesseract drives OCR. The Tesseract binary (v4 or later) must be installed separately.
- `tests/test_integration.py` forbids importing any of these inside `license_plate_restoration/`.

## Layout

| Path | Contents |
|---|---|
| `license_plate_restoration/` | renderer, CCPD loader, PSF builder, degradation, restoration, binarizer |
| `build_ccpd.py` | builds the CCPD plate crops (step 1) |
| `experiments/` | Stage 8 benchmark (`run_stage8_benchmark.py`) and analysis scripts |
| `docs/` | protocols, audits and reports |
| `tests/` | `pytest` suite |

## Common commands

```bash
python -m pytest -q                                   # full test suite
python -m license_plate_restoration.degradation --grid  # regenerate data/degraded/degraded.npz
python -m experiments.run_stage8_benchmark            # Stage 8 benchmark
python -m experiments.rerun_stage8_x2_cells           # rerun only cells C13-C16 (factor 2)
python -m experiments.stage8_table_g1                 # Table G.1 from the raw records
```

`make_motion_psf(L, angle)` takes a **half-length** `L`: the kernel is `(2L+1) × (2L+1)`, so `L = 21` is a 43 px smear.
