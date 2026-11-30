import numpy as np
import pandas as pd

from chatbot_college.data.split import group_split


def test_group_split_is_group_disjoint_and_stratified():
    rng = np.random.default_rng(0)
    n = 4000
    y = rng.choice(["a", "b", "c"], size=n, p=[0.6, 0.3, 0.1])
    groups = rng.integers(0, 1500, size=n)  # many small groups
    split = group_split(y, groups, val=0.15, test=0.15, n_folds=20, seed=0)
    df = pd.DataFrame({"y": y, "g": groups, "split": split})

    assert (df.groupby("g")["split"].nunique() == 1).all()  # no group crosses splits
    frac = df["split"].value_counts(normalize=True)
    assert abs(frac["test"] - 0.15) < 0.03 and abs(frac["val"] - 0.15) < 0.03
    dist = pd.crosstab(df["split"], df["y"], normalize="index")
    assert (dist.max() - dist.min()).max() < 0.05  # class mix similar in every split
