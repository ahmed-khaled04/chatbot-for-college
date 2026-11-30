import numpy as np
import pandas as pd

from chatbot_college.data.outliers import (
    cap_iqr,
    iqr_flags,
    removal_rules,
    zscore_flags,
)


def _x():
    rng = np.random.default_rng(0)
    a = np.r_[rng.normal(0, 1, 200), 50.0]  # one extreme value in group "a"
    b = np.linspace(99, 101, 201)  # group "b": no outliers, but far from "a"
    X = pd.DataFrame({"f": np.r_[a, b]})
    groups = pd.Series(["a"] * 201 + ["b"] * 201)
    return X, groups


def test_detection_is_per_group():
    X, groups = _x()
    z, i = zscore_flags(X, groups)["f"], iqr_flags(X, groups)["f"]
    assert z.iloc[200] and i.iloc[200]  # the extreme value in "a" is flagged
    assert not z.iloc[201:].any()  # group "b" is not flagged just for being large


def test_cap_iqr_removes_iqr_outliers():
    X, groups = _x()
    capped, fences = cap_iqr(X, groups)
    assert capped.loc[200, "f"] == fences.loc["a", ("upper", "f")]
    assert not iqr_flags(capped, groups)["f"].any()


def test_removal_rules():
    feats = pd.DataFrame({"a_n_words": [1, 50], "a_non_alpha_ratio": [0.2, 0.95]})
    r = removal_rules(feats)
    assert r["answer_too_short"].tolist() == [True, False]
    assert r["answer_not_text"].tolist() == [False, True]
