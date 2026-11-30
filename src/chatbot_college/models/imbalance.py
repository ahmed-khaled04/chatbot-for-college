"""Step 6: class-imbalance strategies (applied to the TRAIN split only)."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from imblearn.over_sampling import ADASYN, SMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score

STRATEGIES = ["none", "class_weight", "undersample", "oversample", "smote", "adasyn"]


def imbalance_report(y: pd.Series) -> pd.DataFrame:
    counts = y.value_counts()
    out = counts.rename("rows").to_frame()
    out["pct"] = (100 * counts / counts.sum()).round(2)
    out["ratio_to_smallest"] = (counts / counts.min()).round(2)
    return out


def resample(
    X: np.ndarray, y: np.ndarray, strategy: str, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Return a (possibly) resampled copy of the training data."""
    samplers = {
        "undersample": RandomUnderSampler(random_state=seed),
        "oversample": RandomOverSampler(random_state=seed),
        "smote": SMOTE(k_neighbors=5, random_state=seed),
        "adasyn": ADASYN(n_neighbors=5, random_state=seed),
    }
    if strategy in ("none", "class_weight"):
        return X, y
    return samplers[strategy].fit_resample(X, y)


def compare_strategies(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    strategies: list[str] = STRATEGIES,
    seed: int = 42,
    C: float = 1.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train the same LogisticRegression per strategy; score on the untouched val set.

    Returns (summary metrics, per-class recall).
    """
    labels = np.unique(y_train)
    rows, recalls = [], {}
    for s in strategies:
        t0 = time.time()
        Xr, yr = resample(X_train, y_train, s, seed)
        clf = LogisticRegression(
            C=C,
            max_iter=2000,
            class_weight="balanced" if s == "class_weight" else None,
        ).fit(Xr, yr)
        p = clf.predict(X_val)
        rows.append(
            {
                "strategy": s,
                "train_rows": len(yr),
                "macro_f1": f1_score(y_val, p, average="macro"),
                "balanced_acc": balanced_accuracy_score(y_val, p),
                "weighted_f1": f1_score(y_val, p, average="weighted"),
                "min_class_recall": recall_score(
                    y_val, p, average=None, labels=labels
                ).min(),
                "seconds": round(time.time() - t0, 1),
            }
        )
        recalls[s] = recall_score(y_val, p, average=None, labels=labels)
    summary = pd.DataFrame(rows).set_index("strategy")
    per_class = pd.DataFrame(recalls, index=labels).T
    return summary, per_class
