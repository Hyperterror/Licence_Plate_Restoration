"""Tests for the human-study scorer (no study is run; fake sheets only)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from experiments.score_human_study import agreement, cohen_kappa, human_scored, score, summary


def _key() -> pd.DataFrame:
    return pd.DataFrame({
        "image": ["img_001.png", "img_002.png", "img_003.png"],
        "form": ["A", "A", "B"],
        "plate_id": ["synthetic_0001", "ccpd_base_0002", "ccpd_blur_0003"],
        "source": ["synthetic", "ccpd_base", "ccpd_blur_real"],
        "version": ["unrestored", "true_kernel", "real_plate"],
        "true_text": ["AB12CD3456", "A12345", "B10234"],
        "ocr_pred": ["AB12CD3456", "A1234", ""],
        "ocr_char_acc": [1.0, 5 / 6, 0.0],
    })


def test_human_reading_is_scored_like_the_ocr() -> None:
    assert human_scored("ab 12-cd 3456", "synthetic") == "AB12CD3456"
    # CCPD: last 6, O->0 / I->1 after the first character, province glyph dropped
    assert human_scored("皖AI2345", "ccpd_base") == "A12345"
    assert human_scored("BIO234", "ccpd_blur_real") == "B10234"
    # an unreadable character stays and can never match
    assert human_scored("AB?2CD3456", "synthetic") == "AB?2CD3456"


def test_score_summary_and_agreement() -> None:
    resp = pd.DataFrame({
        "form": ["A", "A", "B", "A", "A"],
        "order": [1, 2, 1, 1, 2],
        "image": ["img_001.png", "img_002.png", "img_003.png", "img_001.png", "img_002.png"],
        "your_reading": ["AB12CD3456", "A1?345", "BIO234", "AB12CD345", np.nan],
        "confidence": [5, 3, 4, 4, 1],
        "participant": ["p1", "p1", "p2", "p3", "p3"],
    })
    d = score(resp, _key())
    acc = dict(zip(zip(d.participant, d.image), d.human_char_acc))
    assert acc[("p1", "img_001.png")] == 1.0
    assert acc[("p1", "img_002.png")] == pytest.approx(5 / 6)     # one '?'
    assert acc[("p2", "img_003.png")] == 1.0                      # format rule applied
    assert acc[("p3", "img_001.png")] == pytest.approx(0.9)       # one deletion
    assert acc[("p3", "img_002.png")] == 0.0                      # blank
    s = summary(d)
    assert set(s.group) == {"synthetic", "ccpd_base", "captured"}
    syn = s[s.group == "synthetic"].iloc[0]
    assert syn.human_acc == pytest.approx(0.95)
    assert syn.ocr_acc == 1.0
    a = agreement(d)
    allrow = a[a.group == "all"].iloc[0]
    # exact: human [T, F, T, F, F]; OCR [T, F, F, T, F] -> agree on 1, 2, 5
    assert allrow.both_right_or_both_wrong == pytest.approx(3 / 5)
    assert allrow.human_right_ocr_wrong == pytest.approx(1 / 5)


def test_form_mismatch_is_rejected() -> None:
    resp = pd.DataFrame({"form": ["B"], "order": [1], "image": ["img_001.png"],
                         "your_reading": ["X"], "confidence": [1], "participant": ["p"]})
    with pytest.raises(ValueError):
        score(resp, _key())


def test_cohen_kappa() -> None:
    assert cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == pytest.approx(1.0)
    assert cohen_kappa([1, 1, 0, 0], [1, 0, 1, 0]) == pytest.approx(0.0)
