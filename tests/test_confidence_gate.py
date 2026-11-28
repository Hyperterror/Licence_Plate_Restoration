"""E11 confidence gate: threshold choice and gating (experiments/confidence_gate.py)."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.confidence_gate import choose_threshold, gated


def test_gate_restores_at_or_above_the_threshold() -> None:
    out = gated([0.5, 1.0, 2.0], [1, 1, 1], [0, 0, 0], 1.0)
    assert out.tolist() == [0.0, 1.0, 1.0]


def test_threshold_separates_good_from_bad_restorations() -> None:
    # restoration helps only on confident images (conf >= 3)
    conf = [1.0, 2.0, 3.0, 4.0]
    restored = [0.0, 0.1, 0.9, 1.0]
    fallback = [0.5, 0.5, 0.5, 0.5]
    t, acc = choose_threshold(conf, restored, fallback)
    assert t == 3.0
    assert acc == pytest.approx((0.5 + 0.5 + 0.9 + 1.0) / 4)


def test_always_and_never_restore_are_reachable() -> None:
    assert choose_threshold([1, 2], [1, 1], [0, 0]) == (1.0, 1.0)      # always restore
    t, acc = choose_threshold([1, 2], [0, 0], [1, 1])
    assert t == np.inf and acc == 1.0                                   # never restore


def test_ties_go_to_the_larger_threshold() -> None:
    # restoring changes nothing, so the gate should restore nothing
    t, _ = choose_threshold([1, 2, 3], [0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    assert t == np.inf


def test_nan_confidence_is_never_restored() -> None:
    t, acc = choose_threshold([np.nan, 2.0], [1.0, 1.0], [0.0, 0.0])
    assert t == 2.0 and acc == 0.5
    assert gated([np.nan], [1.0], [0.0], -np.inf).tolist() == [0.0]   # NaN >= t is False


def test_rejects_mismatched_input() -> None:
    with pytest.raises(ValueError):
        choose_threshold([1, 2], [1], [1, 1])
    with pytest.raises(ValueError):
        choose_threshold([], [], [])
