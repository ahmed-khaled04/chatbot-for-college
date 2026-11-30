import numpy as np
import pandas as pd

from chatbot_college.data.duplicates import (
    deduplicate,
    near_duplicate_pairs,
    normalize_for_dedup,
)


def test_normalize_for_dedup():
    assert normalize_for_dedup("Question: What <b>is</b> X?") == "what is x"
    assert normalize_for_dedup(None) == ""


def test_near_duplicate_pairs_orders_and_thresholds():
    emb = np.array([[1, 0], [1, 0], [0, 1]], dtype=np.float32)
    pairs = near_duplicate_pairs(emb, threshold=0.99, k=3)
    assert pairs[["i", "j"]].values.tolist() == [[0, 1]]


def test_deduplicate_pipeline():
    df = pd.DataFrame(
        {
            "question": ["A?", "A?", "a ?", "B?", "B?", "C?", "D?"],
            "answer": ["x", "x", "y", "b1", "b2", "c", "d"],
            "subject": ["math", "math", "math", "bio", "chem", "math", "math"],
        }
    )
    df["q_norm"] = df.question.map(normalize_for_dedup)
    df["a_norm"] = df.answer.map(normalize_for_dedup)
    # C and D are near-duplicates (identical vectors); others orthogonal-ish
    emb = np.eye(7, dtype=np.float32)
    emb[6] = emb[5]
    out, flags = deduplicate(df, emb, near_threshold=0.99, group_threshold=0.99)
    assert flags["exact_qa"].tolist() == [0, 1, 0, 0, 0, 0, 0]
    assert flags["norm_question"].tolist() == [0, 0, 1, 0, 0, 0, 0]
    assert flags["subject_conflict"].tolist() == [0, 0, 0, 1, 1, 0, 0]
    assert flags["near_dup"].tolist() == [0, 0, 0, 0, 0, 0, 1]
    assert out.question.tolist() == ["A?", "C?"]


def test_regroup_merges_old_groups_and_new_pairs():
    from chatbot_college.data.duplicates import regroup

    emb = np.eye(5, dtype=np.float32)
    emb[4] = emb[3]  # rows 3 and 4 are now identical in the new embedding
    old = np.array([0, 0, 1, 2, 3])  # rows 0 and 1 were already grouped
    g = regroup(emb, old, threshold=0.99)
    assert g[0] == g[1] and g[3] == g[4]
    assert len({g[0], g[2], g[3]}) == 3
