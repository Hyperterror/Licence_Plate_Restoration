"""Item 4: materials for a human legibility study (prepare only; not run).

Plate choice (fixed rule, no judgement):

* grid: test plates, x1, motion groups (pure_motion + mixed), 30 dB; for each
  smear band (5) x source (synthetic, ccpd_base) the 2 plates with the smallest
  SHA-256 of their plate id -> 20 plates;
* captured ccpd_blur: the 10 test plates with the smallest SHA-256 -> 10 plates.

Versions (3 per plate, 90 images), restored exactly as in the frozen Phase 6
benchmark at the frozen accuracy-best parameter of that image
(``analysis/results_selected.csv.gz``):

* grid: ``unrestored``; ``true_kernel`` = the method with the best true-kernel
  accuracy for that source (``analysis/headlines.csv``); ``estimated_kernel`` =
  the best estimated-kernel method;
* captured: ``unrestored``; ``real_plate`` = the best captured-plate restoration
  (disc kernel, ``real_disk/disk_check.csv``, highest test accuracy);
  ``estimated_kernel`` = the best motion-estimate method tuned on the captured
  plates (``analysis/real_blur.csv``, in-domain).

Counterbalancing: three forms A / B / C.  Each participant does one form and
sees every plate once, in one version (a Latin square over plates), so no one
reads the same plate twice.  Order within a form is random (fixed seed).

Outputs:

* ``human_study/images/<id>.png`` -- anonymised ids, no plate text or source in
  the file name; 2x pixel-replicated for viewing.
* ``human_study/answer_sheet.csv`` -- form, order, image, empty answer columns.
* ``human_study/INSTRUCTIONS.md``.
* ``human_study_key/answer_key.csv`` -- the key (truth, source, version,
  method, parameter, the frozen OCR read of the same image); kept apart from
  the participants' materials.

    python -m experiments.make_human_study
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import run_ocr_benchmark as B
from experiments.kernels import oracle_psf
from experiments.real_plates import real_images
from experiments.splits import load_splits
from license_plate_restoration.psf_builder import make_defocus_psf
from license_plate_restoration.psf_estimation import estimate_motion_psf
from license_plate_restoration.scoring import normalize_text

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "experiments" / "results" / "ocr" / "benchmark_v2"
STUDY = ROOT / "human_study"
KEY_DIR = ROOT / "human_study_key"
SEED = 20261201
PER_CELL, N_CAPTURED, BSNR = 2, 10, 30.0
BANDS = ([0, 2, 5, 10, 15, 21], ["3-5", "7-11", "13-21", "23-31", "33-43"])
FORMS = ("A", "B", "C")


def _h(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def pick_plates() -> pd.DataFrame:
    log = pd.read_csv(B.DEGRADED / "degraded.csv").merge(load_splits(), on="plate_id")
    log = log[(log.split == "test") & (log.downsample_factor == 1) & (log.bsnr_db == BSNR)
              & (log.blur_length > 0) & log.source.isin(["synthetic", "ccpd_base"])].copy()
    log["band"] = pd.cut(log.blur_length.astype(int), BANDS[0], labels=BANDS[1]).astype(str)
    log["h"] = log.plate_id.map(_h)
    grid = (log.sort_values("h").groupby(["band", "source"]).head(PER_CELL)
            .sort_values(["band", "source", "h"]))
    real = B.real_blur_rows(load_splits())
    real = real[real.split == "test"].assign(h=lambda d: d.plate_id.map(_h), band="captured")
    real = real.sort_values("h").head(N_CAPTURED)
    return pd.concat([grid, real], ignore_index=True)


def best_methods() -> dict:
    h = pd.read_csv(V2 / "analysis" / "headlines.csv").dropna(subset=["oracle_acc_best"])
    out = {}
    for source, d in h.groupby("source"):
        out[(source, "true_kernel")] = d.loc[d.oracle_acc_best.idxmax(), "method"]
        out[(source, "estimated_kernel")] = d.loc[d.blind_acc_best.idxmax(), "method"]
    disk = pd.read_csv(V2 / "real_disk" / "disk_check.csv")
    d = disk.loc[disk.acc.idxmax()]
    out[("captured", "real_plate")] = (d.method, float(d.radius), float(d.param))
    rb = pd.read_csv(V2 / "analysis" / "real_blur.csv")
    rb = rb[rb.subset.str.startswith("test") & (rb.selection == "in-domain acc-best (ccpd_blur tune)")]
    r = rb.loc[rb.acc.idxmax()]
    out[("captured", "estimated_kernel")] = (r.method, float(r.param))
    return out


def versions(plates: pd.DataFrame) -> pd.DataFrame:
    """One row per (plate, version) with the frozen record of that image."""
    sel = pd.read_csv(V2 / "analysis" / "results_selected.csv.gz", keep_default_na=False,
                      low_memory=False)
    best = best_methods()
    rows = []
    for p in plates.to_dict("records"):
        if p["source"] == "ccpd_blur_real":
            real = sel[(sel.key == p["key"])]
            un = real[real.selection == "unrestored"].iloc[0]
            m, v = best[("captured", "estimated_kernel")]
            est = real[(real.method == m) & (real.selection == "indomain_acc_best")].iloc[0]
            dm, dr, dp = best[("captured", "real_plate")]
            rows += [{**p, "version": "unrestored", "method": "", "psf": "", "param": np.nan,
                      "frozen": un},
                     {**p, "version": "estimated_kernel", "method": m, "psf": "blind",
                      "param": float(est.param_value), "frozen": est},
                     {**p, "version": "real_plate", "method": dm, "psf": f"disk{dr:g}",
                      "param": dp, "frozen": None}]
            continue
        rec = sel[(sel.key == p["key"]) & (sel.selection == "acc_best")]
        rows.append({**p, "version": "unrestored", "method": "", "psf": "", "param": np.nan,
                     "frozen": None})
        for version, mode in (("true_kernel", "oracle"), ("estimated_kernel", "blind")):
            m = best[(p["source"], version)]
            r = rec[(rec.method == m) & (rec.psf_mode == mode)].iloc[0]
            rows.append({**p, "version": version, "method": m, "psf": mode,
                         "param": float(r.param_value), "frozen": r})
    return pd.DataFrame(rows)


def render(v: pd.DataFrame) -> list[np.ndarray]:
    B._init()
    real = real_images()
    out = []
    for r in v.itertuples():
        idx = int(r.plate_id.rsplit("_", 1)[1])
        if r.source == "ccpd_blur_real":
            image = real[idx]
        else:
            image = B._ARCHIVE[f"{r.key}_img"]
        if r.version == "unrestored":
            out.append(np.clip(image, 0, 1))
            continue
        if r.psf == "oracle":
            psf = oracle_psf(r._asdict(), B._ARCHIVE, "stored")
        elif r.psf == "blind":
            psf = estimate_motion_psf(image).psf
        else:
            psf = make_defocus_psf(float(r.psf[4:]))
        out.append(B._restore(r.method, image, psf, float(r.param)))
    return out


INSTRUCTIONS = """# Licence-plate legibility study: instructions

Thank you for taking part. The study takes about 15 minutes.

## What you will do

1. **Get your form.** The coordinator gives you one form letter: A, B or C.
2. **Open the answer sheet.** Open `answer_sheet.csv` in a spreadsheet program. Keep only the rows
   of your form; there are 30.
3. **Look at each image in order.** For each row, open the image named in the `image` column. The
   images are in the `images/` folder.
4. **Type what you read** in `your_reading`.
   - Use capital letters and digits only. Do not type spaces, dots or dashes.
   - Some plates start with a Chinese character. You may skip it; it is not scored.
   - If you cannot read a character, type `?` in its place.
   - If you cannot read anything, leave the cell empty.
5. **Rate your confidence** in `confidence` on a scale of 1 to 5:
   - 1 means a pure guess;
   - 5 means certain.
6. **Rules.**
   - Take as long as you need, but look at each image **once**: do not go back and change earlier
     answers.
   - Do not zoom beyond 200%.
   - Do not use any image editing.
7. **Return the sheet.** Save it as `responses/<your initials>_<form>.csv`, for example
   `responses/AB_A.csv`.

## Notes for the coordinator

- **Forms.** Assign forms in rotation (A, B, C, A, ...) so that each form gets the same number of
  participants.
- **Content of a form.** Each form shows every plate exactly once, in one of three versions:
  unrestored, or one of two restorations. The versions are rotated across forms.
- **The key.** It is in `human_study_key/answer_key.csv`. Do not give it to participants.
- **Scoring.** Score the returned sheets with:

  ```
  python -m experiments.score_human_study
  ```

  The scoring uses the same rules as the OCR benchmark:
  - character accuracy is 1 minus the edit distance divided by the length of the truth;
  - CCPD plates are scored on their last 6 characters, with the same O→0 / I→1 format rule.
- **Images.** They are the exact images the OCR read, enlarged 2× by pixel replication. The grey
  frame around each plate is padding and carries no information.
"""


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plates = pick_plates()
    v = versions(plates)
    images = render(v)
    rng = np.random.default_rng(SEED)
    # Latin square: plate i gets version (i + form) mod 3 in each form
    plate_ids = list(plates.plate_id)
    order = {pid: i for i, pid in enumerate(plate_ids)}
    names = rng.permutation(len(v)) + 1
    v = v.assign(image=[f"img_{n:03d}.png" for n in names])
    version_ix = {"unrestored": 0, "true_kernel": 1, "real_plate": 1, "estimated_kernel": 2}
    v["form"] = [FORMS[(order[p] + version_ix[ver]) % 3] for p, ver in zip(v.plate_id, v.version)]
    (STUDY / "images").mkdir(parents=True, exist_ok=True)
    KEY_DIR.mkdir(parents=True, exist_ok=True)
    for img, name in zip(images, v.image):
        big = np.repeat(np.repeat(np.asarray(img, dtype=np.float64), 2, axis=0), 2, axis=1)
        plt.imsave(STUDY / "images" / name, big, cmap="gray", vmin=0.0, vmax=1.0)

    sheet = []
    for form in FORMS:
        f = v[v.form == form]
        for i, ix in enumerate(rng.permutation(len(f))):
            sheet.append({"form": form, "order": i + 1, "image": f.iloc[ix].image,
                          "your_reading": "", "confidence": ""})
    pd.DataFrame(sheet).to_csv(STUDY / "answer_sheet.csv", index=False)
    (STUDY / "INSTRUCTIONS.md").write_text(INSTRUCTIONS, encoding="utf-8")
    (STUDY / "responses").mkdir(exist_ok=True)
    (STUDY / "responses" / ".gitkeep").write_text("")

    # key: truth + provenance + the frozen OCR read of the same image (recomputed
    # for the disc-kernel captured version, which has no stored record)
    from license_plate_restoration.ocr import config_for, read_line
    from license_plate_restoration.scoring import align, scored_prediction
    key = []
    for r, img in zip(v.itertuples(), images):
        truth = normalize_text(r.true_text)
        src = r.source
        if isinstance(r.frozen, pd.Series):
            fr = r.frozen
            pred, conf, acc, outcome = (fr.pred_line, float(fr.line_conf), float(fr.char_acc),
                                        fr.outcome_line)
            ocr_from = "frozen record"
        else:
            o = B._ocr_fields(img, src, 1, truth)
            pred, conf, acc, outcome = o["pred_line"], o["line_conf"], o["char_acc"], \
                o["outcome_line"]
            ocr_from = "recomputed (frozen OCR)"
        key.append({"image": r.image, "form": r.form, "plate_id": r.plate_id, "key": r.key,
                    "source": src, "band": r.band, "blur_length": r.blur_length,
                    "defocus_radius": r.defocus_radius, "version": r.version,
                    "method": r.method, "psf": r.psf, "param": r.param, "true_text": truth,
                    "ocr_pred": pred, "ocr_conf": conf, "ocr_char_acc": acc,
                    "ocr_outcome": outcome, "ocr_from": ocr_from})
    key = pd.DataFrame(key).sort_values("image")
    key.to_csv(KEY_DIR / "answer_key.csv", index=False)
    # sanity: recompute OCR on a few frozen-record images and compare
    check = key[key.ocr_from == "frozen record"].head(12)
    bad = 0
    for r in check.itertuples():
        img = images[list(v.image).index(r.image)]
        o = B._ocr_fields(img, r.source, 1, r.true_text)
        bad += o["pred_line"] != r.ocr_pred
    print(f"{len(plates)} plates, {len(v)} images, forms {v.form.value_counts().to_dict()}; "
          f"OCR re-check on {len(check)} images: {bad} mismatches")
    print(v.groupby(["band", "version"]).size().unstack().to_string())


if __name__ == "__main__":
    main()
