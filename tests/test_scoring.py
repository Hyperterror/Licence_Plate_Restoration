"""Tests for step 7 -- Levenshtein alignment and the text rules."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from license_plate_restoration.scoring import (
    align,
    character_accuracy,
    normalize_text,
    scored_prediction,
)


@pytest.mark.parametrize("a, b, d", [
    ("", "", 0), ("ABC", "ABC", 0), ("ABC", "", 3), ("", "AB", 2),
    ("KITTEN", "SITTING", 3), ("FLAW", "LAWN", 2), ("AB12", "A812", 1),
])
def test_textbook_distances(a: str, b: str, d: int) -> None:
    assert align(a, b).distance == d


def _reference_distance(a: str, b: str) -> int:
    """Independent recursive definition (memoised), for the random cross-check."""
    from functools import lru_cache

    @lru_cache(maxsize=None)
    def rec(i: int, j: int) -> int:
        if i == 0 or j == 0:
            return i + j
        return min(rec(i - 1, j) + 1, rec(i, j - 1) + 1,
                   rec(i - 1, j - 1) + (a[i - 1] != b[j - 1]))
    return rec(len(a), len(b))


def test_random_strings_match_reference_and_backtrace_is_consistent() -> None:
    rng = np.random.default_rng(0)
    alphabet = "AB01"
    for _ in range(300):
        a = "".join(rng.choice(list(alphabet), rng.integers(0, 9)))
        b = "".join(rng.choice(list(alphabet), rng.integers(0, 9)))
        ali = align(a, b)
        assert ali.distance == _reference_distance(a, b)
        # the pairs rebuild both strings and their cost is the distance
        assert "".join(t for t, _ in ali.pairs) == a
        assert "".join(p for _, p in ali.pairs) == b
        assert sum(t != p for t, p in ali.pairs) == ali.distance
        assert ali.substitutions + ali.deletions + ali.insertions == ali.distance
        assert all(t or p for t, p in ali.pairs)        # no empty-empty pair


def test_substitution_preferred_over_delete_insert() -> None:
    ali = align("MH12", "MH17")
    assert ali.pairs == (("M", "M"), ("H", "H"), ("1", "1"), ("2", "7"))
    assert (ali.substitutions, ali.deletions, ali.insertions) == (1, 0, 0)


def test_deletion_and_insertion_pairs() -> None:
    assert align("AB", "A").pairs == (("A", "A"), ("B", ""))
    assert align("A", "AB").pairs == (("A", "A"), ("", "B"))


def test_character_accuracy_is_floored() -> None:
    assert character_accuracy("AB12CD3456", "AB12CD3456") == 1.0
    assert character_accuracy("AB12CD3456", "AB12CD345") == pytest.approx(0.9)
    assert character_accuracy("AB", "XXXXXXXX") == 0.0
    with pytest.raises(ValueError):
        character_accuracy("", "A")


def test_normalize_text() -> None:
    assert normalize_text("ch 63 ng-3078") == "CH63NG3078"
    assert normalize_text("皖A·58M83") == "A58M83"
    assert normalize_text("") == ""


def test_ccpd_last_six_rule() -> None:
    # province glyph read as a spurious Latin char: dropped by the rule
    assert scored_prediction("1 A58M83", "ccpd_base") == "A58M83"
    assert scored_prediction("A58M8", "ccpd_blur") == "A58M8"          # short read kept
    assert scored_prediction("CH 63 NG 3078", "synthetic") == "CH63NG3078"


def test_alignment_exhaustive_small_cases_against_reference() -> None:
    for n, m in itertools.product(range(4), range(4)):
        for a in itertools.product("AB", repeat=n):
            for b in itertools.product("AB", repeat=m):
                sa, sb = "".join(a), "".join(b)
                assert align(sa, sb).distance == _reference_distance(sa, sb)


# --------------------------------------------------------------------------- #
# Phase 5: metrics, format rule, outcome, calibration, confusions, gap
# --------------------------------------------------------------------------- #
from license_plate_restoration.scoring import (  # noqa: E402
    DEFAULT_TAU,
    Alignment,
    ccpd_format_rule,
    cer,
    classify_outcome,
    confidence_candidates,
    confusion_change,
    confusion_counts,
    exact_match,
    expected_calibration_error,
    expected_length,
    gap_recovered,
    levenshtein,
    outcome_counts,
)


@pytest.mark.parametrize("truth, pred, dist, pairs", [
    ("MH12", "MH12", 0, (("M", "M"), ("H", "H"), ("1", "1"), ("2", "2"))),      # identical
    ("MH12", "MHX12", 1, (("M", "M"), ("H", "H"), ("", "X"), ("1", "1"), ("2", "2"))),  # insertion
    ("MH12", "M12", 1, (("M", "M"), ("H", ""), ("1", "1"), ("2", "2"))),         # deletion
    ("MH12", "MB12", 1, (("M", "M"), ("H", "B"), ("1", "1"), ("2", "2"))),       # substitution
    ("MH12", "", 4, (("M", ""), ("H", ""), ("1", ""), ("2", ""))),               # empty read
])
def test_hand_written_edge_cases(truth, pred, dist, pairs) -> None:
    assert levenshtein(truth, pred) == dist
    assert align(truth, pred).pairs == pairs
    assert cer(truth, pred) == pytest.approx(dist / len(truth))


def test_cer_can_exceed_one_but_accuracy_is_floored() -> None:
    assert cer("AB", "XYZW") == 2.0
    assert character_accuracy("AB", "XYZW") == 0.0
    assert exact_match("AB12", "AB12") and not exact_match("AB12", "AB1")


def test_ccpd_format_rule() -> None:
    assert ccpd_format_rule("AO1I3O") == "A01130"          # positions 2-6 only
    assert ccpd_format_rule("OI0") == "O10"                # first char untouched
    assert ccpd_format_rule("") == ""
    assert scored_prediction("GA49O8I", "ccpd_base") == "A49081"
    assert scored_prediction("GA49O8I", "ccpd_base", format_rule=False) == "A49O8I"
    assert scored_prediction("MH O1", "synthetic") == "MHO1"   # synthetic: never applied
    assert expected_length("ccpd_blur") == 6 and expected_length("synthetic") == 10


@pytest.mark.parametrize("conf, tau, expected", [
    (69.999, 70.0, "honest"), (70.0, 70.0, "silent"), (70.001, 70.0, "silent"),
    (49.9, 50.0, "honest"), (50.0, 50.0, "silent"), (84.9, 85.0, "honest"), (85.0, 85.0, "silent"),
    (0.0, 70.0, "honest"), (100.0, 70.0, "silent"),
])
def test_outcome_at_threshold_boundaries(conf: float, tau: float, expected: str) -> None:
    assert classify_outcome("AB12", "AB13", conf, tau) == expected
    assert classify_outcome("AB12", "AB12", conf, tau) == "correct"   # confidence irrelevant


def test_outcome_default_tau_and_counts() -> None:
    assert DEFAULT_TAU == 70.0
    counts = outcome_counts(["A", "B", "C", "D"], ["A", "X", "Y", "D"], [10, 20, 90, 95])
    assert counts == {"correct": 2, "honest": 1, "silent": 1}


def test_ece_toy_example() -> None:
    conf =[25, 25, 25, 25, 95, 95]          # two bins: 0.25 (4 reads) and 0.95 (2 reads)
    hit = [1, 0, 0, 0, 1, 1]                 # bin accuracies 0.25 and 1.0
    cal = expected_calibration_error(conf, hit)
    # |0.25 - 0.25| * 4/6 + |1.0 - 0.95| * 2/6
    assert cal.ece == pytest.approx(0.05 * 2 / 6)
    assert cal.count.tolist() == [0, 0, 4, 0, 0, 0, 0, 0, 0, 2]
    assert cal.accuracy[2] == pytest.approx(0.25) and cal.accuracy[9] == 1.0
    assert cal.mean_confidence[9] == pytest.approx(0.95)
    assert np.isnan(cal.accuracy[0]) and len(cal.bin_edges) == 11


def test_ece_extremes_and_edges() -> None:
    assert expected_calibration_error([100, 100], [1, 1]).ece == 0.0        # 1.0 in last bin
    assert expected_calibration_error([100, 100], [0, 0]).ece == pytest.approx(1.0)
    assert expected_calibration_error([0, 0, 0], [0, 0, 0]).ece == 0.0
    cal = expected_calibration_error([10.0, 19.999, 20.0], [0, 0, 0])
    assert cal.count[1] == 2 and cal.count[2] == 1                          # [0.1, 0.2) / [0.2, 0.3)
    with pytest.raises(ValueError):
        expected_calibration_error([101], [1])
    with pytest.raises(ValueError):
        expected_calibration_error([], [])


def test_ece_matches_a_direct_loop() -> None:
    rng = np.random.default_rng(3)
    conf = rng.uniform(0, 100, 500)
    hit = rng.random(500) < conf / 120
    ece = 0.0
    for b in range(10):
        lo, hi = b / 10, (b + 1) / 10
        sel = (conf / 100 >= lo) & ((conf / 100 < hi) if b < 9 else (conf / 100 <= hi))
        if sel.any():
            ece += sel.sum() / 500 * abs(hit[sel].mean() - (conf[sel] / 100).mean())
    assert expected_calibration_error(conf, hit).ece == pytest.approx(ece)


def test_preregistered_confidence_candidates() -> None:
    c = confidence_candidates(char_min=88.0, word_min=91.0, scored_len=10, expected_len=10)
    assert c == {"char_min": 88.0, "word_min": 91.0, "combined": 88.0}
    assert confidence_candidates(88.0, 0.0, 10, 10)["combined"] == 0.0      # word conf 0
    assert confidence_candidates(88.0, 91.0, 9, 10)["combined"] == 0.0      # wrong length
    assert confidence_candidates(88.0, 91.0, 6, 6)["combined"] == 88.0


def test_confusion_counts_and_change_against_clean() -> None:
    clean = confusion_counts([align("A0", "AO"), align("A0", "A0")])        # 0->O half the time
    method = confusion_counts([align("A0", "AO"), [("A", "4"), ("0", "O")]])
    assert clean[("0", "O")] == 1 and clean[("0", "0")] == 1 and clean[("A", "A")] == 2
    change = confusion_change(method, clean)
    assert change[("0", "O")] == pytest.approx(1.0 - 0.5)                   # rate, not count
    assert change[("A", "4")] == pytest.approx(0.5)
    assert all(t != p for t, p in change)                                   # off-diagonal only
    assert isinstance(align("A", "B"), Alignment)


def test_gap_recovered() -> None:
    assert gap_recovered(0.8, 0.4, 0.9) == pytest.approx(0.8)
    assert gap_recovered(0.9, 0.4, 0.9) == pytest.approx(1.0)
    assert gap_recovered(0.3, 0.4, 0.9) == pytest.approx(-0.2)
    assert np.isnan(gap_recovered(0.5, 0.9, 0.9))
