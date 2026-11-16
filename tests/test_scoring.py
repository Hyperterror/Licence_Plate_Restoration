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
