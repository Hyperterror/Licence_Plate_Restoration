"""E12 self-tuning rule (experiments/self_tuning.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.self_tuning import per_plate_oracle, pick_by_confidence, regularisation


def _rec(method, values, conf, word, acc=None, key="k1"):
    n = len(values)
    return pd.DataFrame({"key": [key] * n, "method": [method] * n, "psf_mode": ["blind"] * n,
                         "param_value": values, "line_conf": conf, "word_min": word,
                         "char_acc": acc if acc is not None else [0.0] * n})


def test_highest_confidence_wins() -> None:
    d = _rec("wiener", [1e-3, 1e-2, 1e-1], [0, 91, 85], [10, 50, 90])
    assert pick_by_confidence(d).param_value.item() == 1e-2


def test_ties_go_to_word_confidence_then_lower_regularisation() -> None:
    d = _rec("cls", [1e-3, 1e-2, 1e-1], [0, 0, 0], [40, 60, 60])
    assert pick_by_confidence(d).param_value.item() == 1e-2       # word_min, then smaller lambda
    d = _rec("cls", [1e-1, 1e-3, 1e-2], [0, 0, 0], [5, 5, 5])
    assert pick_by_confidence(d).param_value.item() == 1e-3       # all tied: least regularised


def test_rl_lower_regularisation_means_more_iterations() -> None:
    d = _rec("rl", [10, 50, 200], [80, 80, 80], [70, 70, 70])
    assert pick_by_confidence(d).param_value.item() == 200
    assert np.all(np.diff(regularisation(["rl"] * 3, [10, 50, 200])) < 0)
    assert np.all(np.diff(regularisation(["wiener"] * 3, [1e-3, 1e-2, 1e-1])) > 0)


def test_missing_confidence_is_never_preferred() -> None:
    d = _rec("inverse", [1e-12, 1e-3], [np.nan, 0], [np.nan, 0])
    assert pick_by_confidence(d).param_value.item() == 1e-3


def test_one_pick_per_image_and_method_and_oracle_is_max() -> None:
    d = pd.concat([_rec("wiener", [1e-3, 1e-2], [90, 0], [1, 1], [0.2, 0.9], key="a"),
                   _rec("wiener", [1e-3, 1e-2], [0, 95], [1, 1], [0.5, 0.4], key="b")])
    p = pick_by_confidence(d).set_index("key")
    assert p.loc["a", "param_value"] == 1e-3 and p.loc["b", "param_value"] == 1e-2
    o = per_plate_oracle(d).set_index("key").char_acc
    assert o["a"] == 0.9 and o["b"] == 0.5
