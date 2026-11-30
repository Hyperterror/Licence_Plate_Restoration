"""Extended captured-plate sample (experiments/real_plates.py)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from experiments.real_plates import draw_new, failure_reason


def _files(tmp_path: Path, n: int) -> list[Path]:
    out = []
    for i in range(n):
        p = tmp_path / f"plate_{i:03d}.jpg"
        p.write_bytes(b"")
        out.append(p)
    return out


def _loader(bad: set[str]):
    def load(path: str):
        name = Path(path).name
        return None if name in bad else (np.zeros((2, 2), np.float32), name[:9])
    return load


def test_draw_is_reproducible_excludes_originals_and_skips_failures(tmp_path) -> None:
    files = _files(tmp_path, 40)
    exclude = {"plate_000.jpg", "plate_001.jpg"}
    bad = {f"plate_{i:03d}.jpg" for i in range(2, 40, 3)}
    a, skipped = draw_new(files, exclude, 10, seed=7, loader=_loader(bad))
    b, _ = draw_new(files, exclude, 10, seed=7, loader=_loader(bad))
    names = [x[0] for x in a]
    assert names == [x[0] for x in b] and len(names) == 10
    assert not set(names) & exclude and not set(names) & bad
    assert {s["filename"] for s in skipped} <= bad
    c, _ = draw_new(files, exclude, 10, seed=8, loader=_loader(bad))
    assert [x[0] for x in c] != names


def test_draw_stops_when_the_folder_runs_out(tmp_path) -> None:
    files = _files(tmp_path, 5)
    loaded, skipped = draw_new(files, set(), 10, loader=_loader({"plate_004.jpg"}))
    assert len(loaded) == 4 and len(skipped) == 1


def test_failure_reason_for_a_bad_name(tmp_path) -> None:
    p = tmp_path / "not_a_ccpd_name.jpg"
    p.write_bytes(b"")
    assert "does not parse" in failure_reason(p)
