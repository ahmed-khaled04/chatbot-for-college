"""Meta-features computed from raw text (used in EDA, outlier and leakage checks)."""

from __future__ import annotations

import pandas as pd

_LATEX = r"\$|\\[a-zA-Z]+"
_CODE = (
    r"```|`[^`\n]+`"  # code fences / inline code only (keywords match plain English)
)
_URL = r"https?://"
_MARKDOWN = r"(?m)^\s*(#{1,6}\s|[-*]\s|\d+\.\s)|\*\*"


def text_stats(s: pd.Series, prefix: str) -> pd.DataFrame:
    """Length/style features for one text column; NaN-safe."""
    s = s.fillna("").astype(str)
    words = s.str.split()
    n_chars = s.str.len()
    n_words = words.str.len()
    alpha = s.str.count(r"[A-Za-z]")
    out = pd.DataFrame(
        {
            "n_chars": n_chars,
            "n_words": n_words,
            "avg_word_len": (alpha / n_words.where(n_words > 0)).fillna(0),
            "n_lines": s.str.count("\n") + 1,
            "non_alpha_ratio": (1 - alpha / n_chars.where(n_chars > 0)).fillna(0),
            "non_ascii_ratio": (
                s.str.count(r"[^\x00-\x7F]") / n_chars.where(n_chars > 0)
            ).fillna(0),
            "n_latex": s.str.count(_LATEX),
            "n_code": s.str.count(_CODE),
            "has_url": s.str.contains(_URL, regex=True),
            "n_markdown": s.str.count(_MARKDOWN),
        }
    )
    return out.add_prefix(f"{prefix}_")


def add_text_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Return df with q_* and a_* meta-feature columns appended."""
    return pd.concat(
        [df, text_stats(df["question"], "q"), text_stats(df["answer"], "a")], axis=1
    )
