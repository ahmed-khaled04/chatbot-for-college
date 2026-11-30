import numpy as np
import pandas as pd

from chatbot_college.models.imbalance import (
    compare_strategies,
    imbalance_report,
    resample,
)


def _data(seed=0):
    rng = np.random.default_rng(seed)
    n = {"a": 600, "b": 150, "c": 100}
    X = np.vstack([rng.normal(i * 2, 1, (k, 4)) for i, k in enumerate(n.values())])
    y = np.concatenate([[c] * k for c, k in n.items()])
    return X, y


def test_resamplers_balance_classes():
    X, y = _data()
    for s in ["undersample", "oversample", "smote", "adasyn"]:
        _, yr = resample(X, y, s)
        counts = pd.Series(yr).value_counts()
        # ADASYN is only approximately balanced
        assert counts.max() / counts.min() < 1.2, s
    _, yn = resample(X, y, "none")
    assert len(yn) == len(y)


def test_imbalance_report_and_compare():
    X, y = _data()
    rep = imbalance_report(pd.Series(y))
    assert rep.loc["a", "ratio_to_smallest"] == 6.0
    summary, per_class = compare_strategies(X, y, X, y, strategies=["none", "smote"])
    assert list(summary.index) == ["none", "smote"] and per_class.shape == (2, 3)
