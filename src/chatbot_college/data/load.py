"""Download the raw datasets and merge them into one table.

This module only *reshapes* the data. It deliberately does no cleaning
(no dedup, no stripping, no dropping of empties), so the preprocessing
notebooks (steps 2-4) see the data as it really is.

Usage:
    uv run python -m chatbot_college.data.load           # download + build qa.parquet
    uv run python -m chatbot_college.data.load --force   # rebuild even if it exists
"""

from __future__ import annotations

import argparse
import gzip
import json
import zipfile
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

from chatbot_college.config import INTERIM_DIR, RAW_DIR, SCHEMA

CAMEL_SUBJECTS = ["physics", "chemistry", "biology", "math"]

CS_REPO = "flax-sentence-embeddings/stackexchange_titlebody_best_voted_answer_jsonl"
CS_FILE = "cs.stackexchange.com.jsonl.gz"
REVISIONS = {
    "math": "c1b9a23cfbb77b34668df5705b6e8832a06046c1",
    "physics": "a7a962cb4da69bc7c9d1a41231066cffc5eec93d",
    "chemistry": "16b27e68de06f5ae6958111834efb7a90a8b8d81",
    "biology": "47548972e88339ce263dd4b3efe234cfebfbbd64",
    "cs": "5ce5373dcaed72457e1b61860d7368dca0f10179",
}

QA_PATH = INTERIM_DIR / "qa.parquet"


# --------------------------------------------------------------------------- download


def download_camel(subject: str) -> Path:
    """Download camel-ai/<subject>/<subject>.zip into data/raw/camel-ai/."""
    return Path(
        hf_hub_download(
            repo_id=f"camel-ai/{subject}",
            filename=f"{subject}.zip",
            revision=REVISIONS[subject],
            repo_type="dataset",
            local_dir=RAW_DIR / "camel-ai" / subject,
        )
    )


def download_cs() -> Path:
    """Download the cs.stackexchange dump into data/raw/stackexchange/."""
    return Path(
        hf_hub_download(
            repo_id=CS_REPO,
            filename=CS_FILE,
            revision=REVISIONS["cs"],
            repo_type="dataset",
            local_dir=RAW_DIR / "stackexchange",
        )
    )


# --------------------------------------------------------------------------- parse


def _get(record: dict, *keys: str):
    """Return the first key that exists (camel-ai has a typo'd `topic;` key)."""
    for k in keys:
        if k in record:
            return record[k]
    return None


def parse_camel_zip(path: Path, subject: str) -> pd.DataFrame:
    """One JSON file per Q&A inside the zip -> DataFrame in the unified schema."""
    rows = []
    with zipfile.ZipFile(path) as zf:
        for name in zf.namelist():
            if not name.endswith(".json"):
                continue
            rec = json.loads(zf.read(name))
            rows.append(
                {
                    "question": _get(rec, "message_1"),
                    "answer": _get(rec, "message_2"),
                    "subject": subject,
                    "topic": _get(rec, "topic;", "topic"),
                    "sub_topic": _get(rec, "sub_topic"),
                    "source": f"camel-ai/{subject}",
                    "source_id": Path(name).stem,
                }
            )
    return pd.DataFrame(rows)


def parse_stackexchange_jsonl(path: Path, subject: str = "cs") -> pd.DataFrame:
    """Each line is `[title_and_body, best_answer]`; SE has no topic labels."""
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            pair = json.loads(line)
            q, a = (pair + [None, None])[:2] if isinstance(pair, list) else (None, None)
            rows.append(
                {
                    "question": q,
                    "answer": a,
                    "subject": subject,
                    "topic": None,
                    "sub_topic": None,
                    "source": "stackexchange/cs",
                    "source_id": str(i),
                }
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- build


def build_qa(force: bool = False) -> pd.DataFrame:
    """Download everything (cached) and write data/interim/qa.parquet."""
    if QA_PATH.exists() and not force:
        print(f"{QA_PATH} exists, loading (use --force to rebuild)")
        return pd.read_parquet(QA_PATH)

    frames = []
    for subject in CAMEL_SUBJECTS:
        print(f"[camel-ai] {subject} ...", flush=True)
        frames.append(parse_camel_zip(download_camel(subject), subject))
    print("[stackexchange] cs ...", flush=True)
    frames.append(parse_stackexchange_jsonl(download_cs()))

    df = pd.concat(frames, ignore_index=True)[SCHEMA + ["source_id"]]
    for col in ["subject", "source"]:
        df[col] = df[col].astype("category")

    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(QA_PATH, index=False)
    print(f"wrote {len(df):,} rows -> {QA_PATH}")
    return df


def load_qa() -> pd.DataFrame:
    """Load the merged raw table (builds it on first use)."""
    return build_qa(force=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true", help="rebuild qa.parquet")
    args = ap.parse_args()
    out = build_qa(force=args.force)
    print(out.groupby("subject", observed=True).size().rename("rows").to_string())
