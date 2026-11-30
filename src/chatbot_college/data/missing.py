"""Step 3: detect and handle missing values (explicit NaN and hidden missing text)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score

from chatbot_college.features.similarity import topk_cosine

_PLACEHOLDER = r"(?i)\s*(n/?a|none|null|nan|-+|\?+|tbd|\.+)?\s*"
# Answer that OPENS with a refusal / apology from the generator
_REFUSAL_OPEN = (
    r"(?i)^\W*(?:as an ai\b|i'?m sorry|i am sorry|i apologi[sz]e|"
    r"unfortunately,? (?:i|as an ai)|sorry,|"
    r"i (?:cannot|can't|am unable|'m unable|do not have|don't have) |"
    r"it is not possible to (?:determine|answer|provide|calculate))"
)
# ...but then goes on to actually help
_RECOVERY = (
    r"(?i)\bhowever\b|\bbut i can\b|here(?:'s| is) (?:how|a|the)|\bthe correct\b"
)
# Question that is generator chatter instead of a question
_BAD_QUESTION = (
    r"(?i)^\W*(?:unfortunately|as an ai|as a language model|i'?m sorry|"
    r"i apologi[sz]e|i am sorry)"
)


def hidden_missing_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Per-row boolean flags for missing / effectively-missing content."""
    q, a = df["question"].fillna(""), df["answer"].fillna("")
    # Refusals are a generator artefact: human Stack Exchange answers often open
    # with "Sorry, this is false: ..." or "I can't comment yet, but ..." and are real.
    generated = df["source"].astype(str).str.startswith("camel-ai")
    a_refusal = generated & a.str.slice(0, 200).str.contains(_REFUSAL_OPEN, regex=True)
    recovers = a.str.slice(0, 500).str.contains(_RECOVERY, regex=True) & (
        a.str.len() > 300
    )
    return pd.DataFrame(
        {
            "q_nan": df["question"].isna(),
            "a_nan": df["answer"].isna(),
            "q_placeholder": q.str.fullmatch(_PLACEHOLDER),
            "a_placeholder": a.str.fullmatch(_PLACEHOLDER),
            "q_not_a_question": generated & q.str.contains(_BAD_QUESTION, regex=True),
            "a_refusal_hard": a_refusal & ~recovers,
            "a_refusal_soft": a_refusal & recovers,
            "topic_nan": df["topic"].isna(),
            "sub_topic_nan": df["sub_topic"].isna(),
        },
        index=df.index,
    )


def missing_report(flags: pd.DataFrame) -> pd.DataFrame:
    out = flags.sum().rename("rows").to_frame()
    out["pct"] = (100 * out["rows"] / len(flags)).round(3)
    return out


# --------------------------------------------------------------------- imputation


def knn_impute(
    emb_known: np.ndarray, y_known: np.ndarray, emb_query: np.ndarray, k: int = 10
) -> np.ndarray:
    """Similarity-weighted majority vote of the k nearest labelled rows."""
    sims, idx = topk_cosine(emb_query, emb_known, k=k)
    labels = y_known[idx]
    out = np.empty(len(emb_query), dtype=object)
    for r in range(len(emb_query)):
        votes: dict = {}
        for lab, w in zip(labels[r], sims[r]):
            votes[lab] = votes.get(lab, 0.0) + float(w)
        out[r] = max(votes, key=votes.get)
    return out


def topic_imputation_experiment(
    emb: np.ndarray,
    topic: np.ndarray,
    subject: np.ndarray,
    mask_frac: float = 0.2,
    ks: tuple[int, ...] = (1, 5, 10, 25),
    seed: int = 42,
) -> pd.DataFrame:
    """Hide `mask_frac` of known topics (MCAR), impute, score against the truth."""
    rng = np.random.default_rng(seed)
    hidden = rng.random(len(topic)) < mask_frac
    y_true = topic[hidden]
    known = pd.DataFrame({"topic": topic[~hidden], "subject": subject[~hidden]})

    preds = {
        "mode (global)": np.full(hidden.sum(), known["topic"].mode()[0], dtype=object),
        "mode (per subject)": pd.Series(subject[hidden])
        .map(known.groupby("subject")["topic"].agg(lambda s: s.mode()[0]))
        .to_numpy(),
    }
    for k in ks:
        # restrict neighbours to the same subject (topics never cross subjects)
        p = np.empty(hidden.sum(), dtype=object)
        for s in np.unique(subject[hidden]):
            qm = subject[hidden] == s
            km = subject[~hidden] == s
            p[qm] = knn_impute(emb[~hidden][km], topic[~hidden][km], emb[hidden][qm], k)
        preds[f"KNN (k={k}, embeddings)"] = p

    rows = [
        {
            "method": m,
            "accuracy": accuracy_score(y_true, p),
            "macro_f1": f1_score(y_true, p, average="macro", zero_division=0),
        }
        for m, p in preds.items()
    ]
    return pd.DataFrame(rows).set_index("method").round(4)


# --------------------------------------------------------------------- CS pseudo-topics


def name_clusters(texts: pd.Series, labels: np.ndarray, n_terms: int = 3) -> dict:
    """Name each cluster by its top distinguishing TF-IDF terms."""
    vec = TfidfVectorizer(
        stop_words="english",
        max_features=20000,
        ngram_range=(1, 2),
        min_df=5,
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b",
    )
    X = vec.fit_transform(texts)
    vocab = np.array(vec.get_feature_names_out())
    overall = np.asarray(X.mean(axis=0)).ravel()
    names = {}
    for c in np.unique(labels):
        score = np.asarray(X[labels == c].mean(axis=0)).ravel() - overall
        names[c] = ", ".join(vocab[np.argsort(score)[::-1][:n_terms]])
    return names
