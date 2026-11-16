"""Fixed tuning / test split of the plates (shared by every step 3/6/7 experiment).

Every choice made by looking at results (confidence measure, OCR
preprocessing, thresholds) is made on the **tuning** plates only and reported
on the **test** plates.  The split is by ``plate_id`` (all 8 degradations of a
plate land on the same side, so no plate leaks across) and stratified by
source (``synthetic``, ``ccpd_base``, ``ccpd_blur``) so each source keeps its
30 / 70 proportion.

The split is written once to ``experiments/results/splits.csv`` and read
back by later phases; :func:`load_splits` refuses to silently regenerate a
different one.

Usage::

    python -m experiments.splits          # writes splits.csv if missing
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SPLITS_CSV = ROOT / "experiments" / "results" / "splits.csv"
DEGRADED_CSV = ROOT / "license_plate_restoration" / "data" / "degraded" / "degraded.csv"
SPLIT_SEED = 20261116
TUNE_FRACTION = 0.30


def plate_source(plate_id: str) -> str:
    return plate_id.rsplit("_", 1)[0]


def make_splits(plate_ids: list[str], seed: int = SPLIT_SEED,
                tune_fraction: float = TUNE_FRACTION) -> pd.DataFrame:
    """Stratified-by-source random split; deterministic for a given seed."""
    ids = sorted(set(plate_ids))
    rng = np.random.default_rng(seed)
    rows = []
    for source in sorted({plate_source(p) for p in ids}):
        members = [p for p in ids if plate_source(p) == source]
        order = rng.permutation(len(members))
        n_tune = int(round(tune_fraction * len(members)))
        tune = {members[i] for i in order[:n_tune]}
        rows += [{"plate_id": p, "source": source,
                  "split": "tune" if p in tune else "test"} for p in members]
    return pd.DataFrame(rows)


def load_splits(path: Path = SPLITS_CSV) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run `python -m experiments.splits` once")
    return pd.read_csv(path)


def main() -> None:
    log = pd.read_csv(DEGRADED_CSV)
    splits = make_splits(log["plate_id"].tolist())
    if SPLITS_CSV.exists():
        old = pd.read_csv(SPLITS_CSV)
        if not old.equals(splits):
            raise SystemExit(f"{SPLITS_CSV} exists and differs; refusing to overwrite")
        print(f"{SPLITS_CSV.relative_to(ROOT)} already up to date")
    else:
        SPLITS_CSV.parent.mkdir(parents=True, exist_ok=True)
        splits.to_csv(SPLITS_CSV, index=False)
        print(f"wrote {SPLITS_CSV.relative_to(ROOT)}")
    print(splits.groupby(["source", "split"]).size().unstack())


if __name__ == "__main__":
    main()
