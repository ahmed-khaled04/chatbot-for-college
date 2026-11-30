"""Group-aware, stratified train/val/test split.

Rows in the same `dup_group` (near-duplicate questions, cos >= 0.93) always land in
the same split, so reworded copies of a question cannot leak from train to test.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def group_split(
    y: pd.Series | np.ndarray,
    groups: pd.Series | np.ndarray,
    val: float = 0.15,
    test: float = 0.15,
    n_folds: int = 20,
    seed: int = 42,
) -> np.ndarray:
    """Return an array of "train"/"val"/"test" labels.

    StratifiedGroupKFold makes `n_folds` group-disjoint, class-stratified folds;
    whole folds are then assigned to test/val/train.
    """
    n_test, n_val = round(test * n_folds), round(val * n_folds)
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold = np.empty(len(y), dtype=int)
    for f, (_, idx) in enumerate(sgkf.split(np.zeros(len(y)), y, groups)):
        fold[idx] = f
    return np.where(
        fold < n_test, "test", np.where(fold < n_test + n_val, "val", "train")
    )
