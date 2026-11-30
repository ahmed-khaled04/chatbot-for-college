"""Text cleaning: remove source fingerprints so the classifier learns content, not style.

Three outputs per row:
- question_clean : decoded, de-formatted, LaTeX-normalised question (retrieval/display)
- question_model : question_clean truncated to the first N words (classifier input)
- answer_clean   : decoded answer without generator refusal preambles; markdown and
                   LaTeX are kept because the Streamlit UI renders them
"""

from __future__ import annotations

import html
import re

import pandas as pd

# ------------------------------------------------------------------ shared

_TAG = re.compile(r"</?[a-zA-Z][^>]*>")
_WS = re.compile(r"[ \t\r\f\v]+")
_MANY_NL = re.compile(r"\n{3,}")


def decode_html(t: str) -> str:
    """Decode entities (twice: SE text is sometimes double-encoded) and drop tags."""
    t = html.unescape(html.unescape(t))
    return _TAG.sub(" ", t)


# ------------------------------------------------------------------ questions

# "Sure, here's a question for a math student to solve:\n\n..." (camel-ai generator)
_PREAMBLE = re.compile(
    r"(?is)^\s*(?:sure|certainly|great|okay|ok|of course|absolutely|here(?:'s| is| are))\b"
    r"[^\n]{0,250}?:\s*(?:\n+|(?=[A-Z0-9\"']))"
)
_Q_PREFIX = re.compile(r"(?i)^\s*(?:question|problem)\s*\d*\s*:\s*")
_MD_BOLD = re.compile(r"(\*\*|__)(.+?)\1", re.DOTALL)
_MD_HEADING = re.compile(r"(?m)^\s*#{1,6}\s+")
_MD_BULLET = re.compile(r"(?m)^\s*[-*+]\s+")

# LaTeX -> plain text (order matters)
_LATEX_SUBS = [
    (re.compile(r"\\([{}#&_%$^])"), r"\1"),  # escaped chars: \{ -> {, \# -> #
    (re.compile(r"\$\$|\$|\\\(|\\\)|\\\[|\\\]"), " "),  # math delimiters
    (re.compile(r"\\(?:frac|dfrac|tfrac)\s*\{([^{}]*)\}\s*\{([^{}]*)\}"), r"(\1)/(\2)"),
    (
        re.compile(
            r"\\(?:text|mathrm|mathbf|mathit|mathsf|mathcal|mathbb|operatorname)\s*\{([^{}]*)\}"
        ),
        r"\1",
    ),
    (re.compile(r"\\(?:left|right|big|Big|bigg|Bigg)\b"), ""),
    (re.compile(r"\\(?:le|leq)\b"), " <= "),
    (re.compile(r"\\(?:ge|geq)\b"), " >= "),
    (re.compile(r"\\(?:ne|neq)\b"), " != "),
    (re.compile(r"\\(?:cdot|times)\b"), " * "),
    (re.compile(r"\\(?:to|rightarrow|mapsto)\b"), " -> "),
    (re.compile(r"\\(?:langle|rangle)\b"), " "),
    (
        re.compile(r"\\([a-zA-Z]+)"),
        r" \1 ",
    ),  # any other macro -> its name (\alpha -> alpha)
    (re.compile(r"\\[,;:! ]|\\\\"), " "),  # spacing commands, line breaks
    (re.compile(r"[{}]"), ""),
]


def normalise_latex(t: str) -> str:
    for pat, rep in _LATEX_SUBS:
        t = pat.sub(rep, t)
    return t


def strip_markdown(t: str) -> str:
    t = _MD_BOLD.sub(r"\2", t)
    t = _MD_HEADING.sub("", t)
    return _MD_BULLET.sub("", t)


def clean_question(t: str) -> str:
    t = decode_html(t)
    t = _PREAMBLE.sub("", t, count=1)
    t = _Q_PREFIX.sub("", t)
    t = strip_markdown(t)
    t = normalise_latex(t)
    t = " ".join(t.split())  # one line, single spaces
    if (
        len(t) >= 2 and t[0] == '"' and t[-1] == '"'
    ):  # camel-ai wraps ~7k questions in quotes
        t = t[1:-1].strip()
    return t


def truncate_words(t: str, n: int | None) -> str:
    if n is None:
        return t
    words = t.split()
    return " ".join(words[:n])


# ------------------------------------------------------------------ answers

# "As an AI language model, I cannot plot graphs. However, I can guide you ..."
_REFUSAL_PREAMBLE = re.compile(
    r"(?is)^\s*(?:as an ai\b|i'?m sorry|i am sorry|i apologi[sz]e|unfortunately,? (?:i|as an ai))"
    r".{0,300}?[.!]\s+(?:however,?\s*)?"
)


def clean_answer(t: str, strip_refusal: bool = False) -> str:
    t = decode_html(t)
    if strip_refusal:
        t = _REFUSAL_PREAMBLE.sub("", t, count=1)
        t = t[:1].upper() + t[1:]
    t = "\n".join(_WS.sub(" ", line).strip() for line in t.split("\n"))
    return _MANY_NL.sub("\n\n", t).strip()


# ------------------------------------------------------------------ dataframe


def clean_frame(df: pd.DataFrame, max_question_words: int | None = 64) -> pd.DataFrame:
    out = df.copy()
    out["question_clean"] = out["question"].map(clean_question)
    out["question_model"] = out["question_clean"].map(
        lambda t: truncate_words(t, max_question_words)
    )
    soft = out.get("a_soft_refusal", pd.Series(False, index=out.index)).fillna(False)
    out["answer_clean"] = [
        clean_answer(a, bool(s)) for a, s in zip(out["answer"], soft, strict=True)
    ]
    return out
