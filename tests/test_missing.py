import numpy as np
import pandas as pd

from chatbot_college.data.missing import hidden_missing_flags, knn_impute

LONG = " Here is the full worked solution with all steps." * 10


def _df(rows):
    return pd.DataFrame(
        rows, columns=["question", "answer", "source", "topic", "sub_topic"]
    )


def test_refusals_only_flagged_for_generated_source():
    df = _df(
        [
            ("Q1?", "As an AI, I cannot see images.", "camel-ai/math", "t", "s"),
            (
                "Q2?",
                "As an AI, I cannot plot. However, I can guide you." + LONG,
                "camel-ai/math",
                "t",
                "s",
            ),
            (
                "Q3?",
                "Sorry, this is false: counterexample.",
                "stackexchange/cs",
                None,
                None,
            ),
            (
                "I'm sorry, I can't write a numerical problem.",
                "ok",
                "camel-ai/math",
                "t",
                "s",
            ),
        ]
    )
    f = hidden_missing_flags(df)
    assert f["a_refusal_hard"].tolist() == [True, False, False, False]
    assert f["a_refusal_soft"].tolist() == [False, True, False, False]
    assert f["q_not_a_question"].tolist() == [False, False, False, True]
    assert f["topic_nan"].tolist() == [False, False, True, False]


def test_knn_impute_weighted_vote():
    known = np.array([[1, 0], [1, 0], [0, 1]], dtype=np.float32)
    y = np.array(["a", "a", "b"], dtype=object)
    query = np.array([[1, 0], [0, 1]], dtype=np.float32)
    assert knn_impute(known, y, query, k=1).tolist() == ["a", "b"]
