"""Step 2: duplicate detection and removal."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from chatbot_college.features.similarity import topk_cosine

_HTML = re.compile(r"<[^>]+>")
_PREFIX = re.compile(r"^\s*question\s*:\s*", re.IGNORECASE)
_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def normalize_for_dedup(text: str | None) -> str:
    """Aggressive key for duplicate matching (NOT the text used for training)."""
    if not isinstance(text, str):
        return ""
    t = _HTML.sub(" ", text)
    t = _PREFIX.sub("", t).lower()
    return _NON_ALNUM.sub(" ", t).strip()


def exact_duplicate_report(df: pd.DataFrame) -> pd.DataFrame:
    """Count/% of rows that are a repeat of an earlier row, for several keys."""
    keys = {
        "all columns": df.columns.drop("source_id", errors="ignore").tolist(),
        "question + answer": ["question", "answer"],
        "question only": ["question"],
        "answer only": ["answer"],
        "normalised question + answer": ["q_norm", "a_norm"],
        "normalised question": ["q_norm"],
    }
    rows = []
    for name, cols in keys.items():
        n = int(df.duplicated(subset=cols, keep="first").sum())
        rows.append({"key": name, "duplicates": n, "pct": round(100 * n / len(df), 2)})
    return pd.DataFrame(rows).set_index("key")


def cross_subject_conflicts(df: pd.DataFrame, key: str = "q_norm") -> pd.DataFrame:
    """Questions that appear under more than one subject (label conflicts)."""
    n_subj = df.groupby(key)["subject"].nunique()
    conflict_keys = n_subj[n_subj > 1].index
    return df[df[key].isin(conflict_keys)].sort_values(key)


def near_duplicate_pairs(
    emb: np.ndarray, threshold: float = 0.95, k: int = 10
) -> pd.DataFrame:
    """Pairs (i, j), i < j, with cosine similarity >= threshold.

    `emb` must be L2-normalised. Exact search (torch matmul).
    """
    sims, idx = topk_cosine(emb, emb, k=k)
    i = np.repeat(np.arange(len(emb)), idx.shape[1])  # k may be clipped to len(emb)
    pairs = pd.DataFrame({"i": i, "j": idx.ravel(), "sim": sims.ravel()})
    pairs = pairs[(pairs.j >= 0) & (pairs.i != pairs.j) & (pairs.sim >= threshold)]
    lo, hi = np.minimum(pairs.i, pairs.j), np.maximum(pairs.i, pairs.j)
    pairs = pd.DataFrame({"i": lo, "j": hi, "sim": pairs.sim.values})
    return pairs.drop_duplicates(["i", "j"]).reset_index(drop=True)


def near_duplicate_mask(n: int, pairs: pd.DataFrame) -> np.ndarray:
    """True for rows to drop: each pair keeps the earlier row (keep='first')."""
    drop = np.zeros(n, dtype=bool)
    drop[pairs["j"].to_numpy()] = True
    return drop


def group_ids(n: int, pairs: pd.DataFrame) -> np.ndarray:
    """Connected components of the near-duplicate graph (for group-aware splits)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    g = coo_matrix((np.ones(len(pairs)), (pairs["i"], pairs["j"])), shape=(n, n))
    return connected_components(g, directed=False)[1]


def deduplicate(
    df: pd.DataFrame,
    emb: np.ndarray,
    near_threshold: float = 0.97,
    group_threshold: float = 0.93,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Full step-2 pipeline. `df` must have q_norm/a_norm and align with `emb`.

    Returns (deduplicated df with `dup_group`, per-row flag table for all rows).
    Order: exact (q+a) -> normalised question -> cross-subject conflicts -> near-dups.
    """
    n = len(df)
    # Categories are mutually exclusive so counts add up: conflict > exact > normalised.
    flags = pd.DataFrame(index=df.index)
    conflict = df["q_norm"].isin(cross_subject_conflicts(df)["q_norm"]).to_numpy()
    exact = df.duplicated(["question", "answer"], keep="first").to_numpy()
    flags["exact_qa"] = exact & ~conflict
    flags["norm_question"] = (
        df.duplicated("q_norm", keep="first").to_numpy() & ~exact & ~conflict
    )
    flags["subject_conflict"] = conflict

    kept_so_far = ~(flags["exact_qa"] | flags["norm_question"] | conflict).to_numpy()
    pairs = near_duplicate_pairs(emb, threshold=min(near_threshold, group_threshold))
    pairs = pairs[kept_so_far[pairs.i] & kept_so_far[pairs.j]]

    near = near_duplicate_mask(n, pairs[pairs.sim >= near_threshold])
    flags["near_dup"] = near & kept_so_far
    flags["drop"] = flags[
        ["exact_qa", "norm_question", "subject_conflict", "near_dup"]
    ].any(axis=1)

    groups = group_ids(n, pairs[pairs.sim >= group_threshold])
    out = df.assign(dup_group=groups)[~flags["drop"].to_numpy()]
    return out.reset_index(drop=True), flags


def regroup(
    emb: np.ndarray, old_groups: np.ndarray, threshold: float = 0.93
) -> np.ndarray:
    """Merge existing groups with near-duplicate pairs found in a *new* embedding.

    Needed after cleaning/truncation: texts that differed only in stripped formatting
    or in words past the cap become near-identical and must share a split group.
    """
    n = len(emb)
    pairs = near_duplicate_pairs(emb, threshold=threshold)
    first = (
        pd.Series(np.arange(n))
        .groupby(np.asarray(old_groups))
        .transform("min")
        .to_numpy()
    )
    same = first != np.arange(n)
    old = pd.DataFrame({"i": first[same], "j": np.arange(n)[same], "sim": 1.0})
    return group_ids(n, pd.concat([pairs, old], ignore_index=True))
