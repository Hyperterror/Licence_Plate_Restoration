"""The captured ccpd_blur plates used as real-blur test data.

Default: the 50 plates in ``plates.npz["blur_imgs"]``, split by ``splits.csv``.
Extended set (``build``): those 50 plus plates drawn at random (fixed seed)
from ``CCPD2019/ccpd_blur`` with Ishit's loader (``ccpd_loader``), up to
``n`` in total.  The original 50 keep their ids (``ccpd_blur_0000`` ...
``ccpd_blur_0049``), images and split, so cached records are reused; the new
plates get ids from ``ccpd_blur_0050`` on and a 30 / 70 tuning / test split
from :func:`experiments.splits.make_splits` (same seed and fraction).  Files
that fail to load are skipped and logged with the reason.

Outputs (``experiments/results/real_blur/``):

* ``ccpd_blur_real.npz`` -- ``images`` ``(n, 92, 256)``, ``texts``, ``plate_ids``
  (gitignored; rebuilt from CCPD2019 in a minute);
* ``plates.csv`` -- ``plate_id, filename, true_text, split, original``;
* ``skipped.csv`` -- ``filename, reason`` for every file that failed.

    python -m experiments.real_plates --root CCPD2019 --n 300
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REAL_DIR = ROOT / "experiments" / "results" / "real_blur"
REAL_NPZ = REAL_DIR / "ccpd_blur_real.npz"
REAL_CSV = REAL_DIR / "plates.csv"
PLATES = ROOT / "license_plate_restoration" / "data" / "plates.npz"
PLATES_CSV = ROOT / "license_plate_restoration" / "data" / "plates.csv"
SAMPLE_SEED = 20261130


def extended() -> bool:
    return REAL_NPZ.exists() and REAL_CSV.exists()


def real_images() -> np.ndarray:
    """Images indexed by the number in the plate id."""
    if extended():
        with np.load(REAL_NPZ) as z:
            return z["images"]
    with np.load(PLATES) as z:
        return z["blur_imgs"]


def real_manifest(splits: pd.DataFrame) -> pd.DataFrame:
    """``plate_id, true_text, split`` for every captured plate in use."""
    if extended():
        m = pd.read_csv(REAL_CSV, keep_default_na=False, dtype={"true_text": str})
        return m[["plate_id", "true_text", "split"]]
    with np.load(PLATES) as z:
        texts = z["blur_text"]
    m = pd.DataFrame({"plate_id": [f"ccpd_blur_{i:04d}" for i in range(len(texts))],
                      "true_text": list(texts)})
    return m.merge(splits[["plate_id", "split"]], on="plate_id")


def failure_reason(path: Path) -> str:
    """Why ``load_ccpd_plate`` returned None for this file."""
    import cv2

    from license_plate_restoration.ccpd_loader import parse_ccpd_filename
    if parse_ccpd_filename(str(path)) is None:
        return "file name does not parse (CCPD naming convention)"
    if cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) is None:
        return "image unreadable"
    return "degenerate plate corners (perspective transform failed)"


def draw_new(files: list[Path], exclude: set[str], need: int,
             seed: int = SAMPLE_SEED, loader=None):
    """Random order (fixed seed) over ``files`` minus ``exclude``; load until
    ``need`` succeed.  Returns ``(loaded, skipped)`` lists."""
    if loader is None:
        from license_plate_restoration.ccpd_loader import load_ccpd_plate as loader
    pool = sorted((f for f in files if f.name not in exclude), key=lambda f: f.name)
    order = np.random.default_rng(seed).permutation(len(pool))
    loaded, skipped = [], []
    for i in order:
        if len(loaded) == need:
            break
        path = pool[int(i)]
        out = loader(str(path))
        if out is None:
            skipped.append({"filename": path.name, "reason": failure_reason(path)})
        else:
            loaded.append((path.name, out[0], out[1]))
    return loaded, skipped


def build(root: Path, n: int) -> None:
    from experiments.splits import SPLIT_SEED, TUNE_FRACTION, load_splits, make_splits

    folder = root / "ccpd_blur"
    files = sorted(folder.glob("*.jpg"))
    if not files:
        raise SystemExit(f"no .jpg files in {folder}")
    meta = pd.read_csv(PLATES_CSV, keep_default_na=False)
    orig = meta[meta.source == "ccpd_blur"].reset_index(drop=True)
    with np.load(PLATES) as z:
        orig_imgs, orig_text = z["blur_imgs"], z["blur_text"]
    splits = load_splits()
    orig_split = splits.set_index("plate_id").split

    loaded, skipped = draw_new(files, set(orig.filename), n - len(orig))
    new_ids = [f"ccpd_blur_{len(orig) + i:04d}" for i in range(len(loaded))]
    new_split = make_splits(new_ids, seed=SPLIT_SEED, tune_fraction=TUNE_FRACTION)
    new_split = new_split.set_index("plate_id").split

    rows = [{"plate_id": r.id, "filename": r.filename, "true_text": str(orig_text[i]),
             "split": orig_split[r.id], "original": True} for i, r in enumerate(orig.itertuples())]
    rows += [{"plate_id": pid, "filename": name, "true_text": text,
              "split": new_split[pid], "original": False}
             for pid, (name, _img, text) in zip(new_ids, loaded)]
    images = np.concatenate([orig_imgs, np.stack([img for _, img, _ in loaded])]) \
        if loaded else orig_imgs
    manifest = pd.DataFrame(rows)

    REAL_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(REAL_NPZ, images=images.astype(np.float32),
                        texts=manifest.true_text.to_numpy(str),
                        plate_ids=manifest.plate_id.to_numpy(str))
    manifest.to_csv(REAL_CSV, index=False)
    pd.DataFrame(skipped, columns=["filename", "reason"]).to_csv(REAL_DIR / "skipped.csv",
                                                                index=False)
    print(f"files in folder: {len(files)}; original plates kept: {len(orig)}")
    print(f"new plates loaded: {len(loaded)} (wanted {n - len(orig)}); skipped: {len(skipped)}")
    if skipped:
        print(pd.DataFrame(skipped).reason.value_counts().to_string())
    print(manifest.groupby(["original", "split"]).size().unstack())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=ROOT / "CCPD2019")
    parser.add_argument("--n", type=int, default=300)
    args = parser.parse_args()
    build(args.root if args.root.is_absolute() else ROOT / args.root, args.n)


if __name__ == "__main__":
    main()
