"""Step 4: outlier detection (Z-score, IQR, Isolation Forest) and handling.

All detectors run **per subject** (CS questions are naturally ~4x longer, so a
global threshold would flag the whole CS class) on **log1p** features
(raw lengths are strongly right-skewed; Z-score assumes ~normal data).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

# Zero-inflated counts (n_latex, n_code, n_markdown) are excluded: with Q1 = Q3 = 0
# IQR flags *any* LaTeX as an outlier, but LaTeX is a style, not an error.
CORE_FEATURES = [
    "q_n_words",
    "a_n_words",
    "q_avg_word_len",
    "a_avg_word_len",
    "q_non_alpha_ratio",
    "a_non_alpha_ratio",
]

MIN_ANSWER_WORDS = 5
MAX_ANSWER_NON_ALPHA = 0.9


def log_features(feats: pd.DataFrame, cols: list[str] = CORE_FEATURES) -> pd.DataFrame:
    return np.log1p(feats[cols])


def zscore_flags(X: pd.DataFrame, groups: pd.Series, thr: float = 3.0) -> pd.DataFrame:
    z = X.groupby(groups, observed=True).transform(lambda s: (s - s.mean()) / s.std())
    return z.abs() > thr


def iqr_flags(X: pd.DataFrame, groups: pd.Series, k: float = 1.5) -> pd.DataFrame:
    g = X.groupby(groups, observed=True)
    q1, q3 = (
        g.transform(lambda s: s.quantile(0.25)),
        g.transform(lambda s: s.quantile(0.75)),
    )
    iqr = q3 - q1
    return (X < q1 - k * iqr) | (X > q3 + k * iqr)


def iforest_flags(
    X: pd.DataFrame, groups: pd.Series, contamination: float = 0.02, seed: int = 42
) -> pd.Series:
    out = pd.Series(False, index=X.index)
    for idx in X.groupby(groups, observed=True).groups.values():
        model = IsolationForest(contamination=contamination, random_state=seed)
        out.loc[idx] = model.fit_predict(X.loc[idx]) == -1
    return out


def detect(feats: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Row-level flags from the three detectors + a 2-of-3 consensus."""
    X, groups = log_features(feats), feats["subject"]
    out = pd.DataFrame(
        {
            "zscore": zscore_flags(X, groups).any(axis=1),
            "iqr": iqr_flags(X, groups).any(axis=1),
            "iforest": iforest_flags(X, groups, seed=seed),
        }
    )
    out["n_methods"] = out[["zscore", "iqr", "iforest"]].sum(axis=1)
    out["consensus"] = out["n_methods"] >= 2
    return out


def removal_rules(feats: pd.DataFrame) -> pd.DataFrame:
    """Rows removed after inspection: answers that are not usable chatbot answers."""
    return pd.DataFrame(
        {
            "answer_too_short": feats["a_n_words"] < MIN_ANSWER_WORDS,
            "answer_not_text": feats["a_non_alpha_ratio"] >= MAX_ANSWER_NON_ALPHA,
        }
    )


def cap_iqr(
    X: pd.DataFrame, groups: pd.Series, k: float = 1.5
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cap each column at its per-group IQR fences [Q1 - k*IQR, Q3 + k*IQR].

    Applied to log1p features. Returns (capped, fences per group).
    """
    g = X.groupby(groups, observed=True)
    q1, q3 = g.quantile(0.25), g.quantile(0.75)
    lo_f, hi_f = q1 - k * (q3 - q1), q3 + k * (q3 - q1)
    lower = lo_f.reindex(groups.to_numpy()).set_axis(X.index)
    upper = hi_f.reindex(groups.to_numpy()).set_axis(X.index)
    capped = X.clip(lower=lower, upper=upper, axis=None)
    fences = pd.concat({"lower": lo_f, "upper": hi_f}, axis=1)
    return capped, fences
