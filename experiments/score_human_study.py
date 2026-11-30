"""Item 4: score filled human-study answer sheets like the OCR, and compare.

Inputs: ``human_study/responses/*.csv`` (copies of ``answer_sheet.csv`` rows of
one form, filled in) and ``human_study_key/answer_key.csv``.

Scoring is the OCR benchmark's:

* the reading is upper-cased and reduced to ``A-Z``, ``0-9`` and ``?``; a ``?``
  (an unreadable character) never matches, so it counts as a substitution;
* CCPD plates (``ccpd_*`` sources) are scored on the last 6 characters with
  the same O->0 / I->1 rule at positions 2-6 (``scoring.ccpd_format_rule``);
* character accuracy = max(0, 1 - edit distance / len(truth)); exact = equal.

Reports (``human_study_key/results/``):

* ``responses_scored.csv`` -- one row per participant x image;
* ``summary.csv`` -- per group (synthetic / ccpd_base / captured) x version:
  human accuracy and exact rate with 95 % bootstrap CIs over plates, the OCR's
  on the same images, and human minus OCR (paired over plates);
* ``agreement.csv`` -- human vs OCR agreement: share of responses where both
  are right or both wrong, Cohen's kappa on exact match, the correlation of
  per-image human and OCR accuracy, and the human confidence of right / wrong
  readings.

    python -m experiments.score_human_study
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.bootstrap import bootstrap_ci, paired_bootstrap_ci
from license_plate_restoration.scoring import CCPD_SCORED_CHARS, align, ccpd_format_rule

ROOT = Path(__file__).resolve().parents[1]


def human_scored(reading: str, source: str) -> str:
    text = "".join(c for c in str(reading).upper()
                   if ("A" <= c <= "Z") or ("0" <= c <= "9") or c == "?")
    if source.startswith("ccpd"):
        return ccpd_format_rule(text[-CCPD_SCORED_CHARS:])
    return text


def score(responses: pd.DataFrame, key: pd.DataFrame) -> pd.DataFrame:
    d = responses.merge(key, on="image", how="inner", suffixes=("", "_key"))
    if (d.form != d.form_key).any():
        raise ValueError("an image appears on a form other than the key's")
    d["human_pred"] = [human_scored(r if r == r else "", s)
                       for r, s in zip(d.your_reading, d.source)]
    dist = [align(t, p).distance for t, p in zip(d.true_text, d.human_pred)]
    d["human_char_acc"] = [max(0.0, 1.0 - x / len(t)) for x, t in zip(dist, d.true_text)]
    d["human_exact"] = d.human_pred == d.true_text
    d["ocr_exact"] = d.ocr_pred.astype(str) == d.true_text
    d["group"] = np.where(d.source == "ccpd_blur_real", "captured", d.source)
    d["confidence"] = pd.to_numeric(d.confidence, errors="coerce")
    return d


def summary(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (group, version), x in d.groupby(["group", "version"]):
        h = x.groupby("plate_id").human_char_acc.mean()
        o = x.groupby("plate_id").ocr_char_acc.mean()
        he = x.groupby("plate_id").human_exact.mean()
        hm, hlo, hhi = bootstrap_ci(h)
        om, olo, ohi = bootstrap_ci(o)
        em, elo, ehi = bootstrap_ci(he)
        dm, dlo, dhi, n = paired_bootstrap_ci(h, o)
        rows.append({"group": group, "version": version, "plates": n,
                     "responses": len(x), "participants": x.participant.nunique(),
                     "human_acc": hm, "human_lo": hlo, "human_hi": hhi,
                     "human_exact": em, "human_exact_lo": elo, "human_exact_hi": ehi,
                     "ocr_acc": om, "ocr_lo": olo, "ocr_hi": ohi,
                     "human_minus_ocr": dm, "diff_lo": dlo, "diff_hi": dhi})
    return pd.DataFrame(rows)


def cohen_kappa(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    po = float((a == b).mean())
    pe = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def agreement(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, x in [("all", d), *list(d.groupby("group"))]:
        per_img = x.groupby("image").agg(h=("human_char_acc", "mean"), o=("ocr_char_acc", "mean"))
        corr = (float(np.corrcoef(per_img.h, per_img.o)[0, 1])
                if len(per_img) > 2 and per_img.h.std() > 0 and per_img.o.std() > 0 else np.nan)
        rows.append({"group": name, "responses": len(x),
                     "both_right_or_both_wrong": float((x.human_exact == x.ocr_exact).mean()),
                     "human_right_ocr_wrong": float((x.human_exact & ~x.ocr_exact).mean()),
                     "ocr_right_human_wrong": float((~x.human_exact & x.ocr_exact).mean()),
                     "kappa_exact": cohen_kappa(x.human_exact, x.ocr_exact),
                     "corr_per_image_acc": corr,
                     "human_conf_when_right": x[x.human_exact].confidence.mean(),
                     "human_conf_when_wrong": x[~x.human_exact].confidence.mean()})
    return pd.DataFrame(rows)


def load_responses(folder: Path) -> pd.DataFrame:
    frames = []
    for p in sorted(folder.glob("*.csv")):
        r = pd.read_csv(p, dtype={"your_reading": str}, keep_default_na=False)
        frames.append(r.assign(participant=p.stem))
    if not frames:
        raise SystemExit(f"no filled answer sheets in {folder}")
    r = pd.concat(frames, ignore_index=True)
    r["your_reading"] = r.your_reading.replace("", np.nan)
    return r


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--responses", type=Path, default=ROOT / "human_study" / "responses")
    parser.add_argument("--key", type=Path, default=ROOT / "human_study_key" / "answer_key.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "human_study_key" / "results")
    args = parser.parse_args()
    key = pd.read_csv(args.key, keep_default_na=False, dtype={"true_text": str, "ocr_pred": str})
    key["ocr_char_acc"] = pd.to_numeric(key.ocr_char_acc)
    d = score(load_responses(args.responses), key)
    args.out.mkdir(parents=True, exist_ok=True)
    d.drop(columns=["form_key"]).to_csv(args.out / "responses_scored.csv", index=False)
    s, a = summary(d), agreement(d)
    s.to_csv(args.out / "summary.csv", index=False)
    a.to_csv(args.out / "agreement.csv", index=False)
    f = lambda v: f"{v:.3f}"
    print(s.to_string(float_format=f))
    print(a.to_string(float_format=f))


if __name__ == "__main__":
    main()
