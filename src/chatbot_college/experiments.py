"""Shared run records and integrity checks for the graduation experiments."""

import hashlib
import json
from pathlib import Path
from importlib.metadata import version
from tempfile import NamedTemporaryFile
import numpy as np
import pandas as pd
from chatbot_college.config import (
    INTERIM_DIR,
    PROCESSED_DIR,
    RAW_DIR,
    RESULTS,
    SEED,
    SUBJECTS,
)
from chatbot_college.data.load import REVISIONS
from chatbot_college.features.embeddings import MODEL_REVISION, text_digest


def save_json(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
        temporary = Path(handle.name)
    temporary.replace(path)


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def processed():
    return pd.read_parquet(PROCESSED_DIR / "qa_clean.parquet")


def split_membership(df):
    return df[["source", "source_id", "subject", "split_group", "split"]].to_csv(
        index=False
    )


def verify_data():
    df = processed()
    raw = pd.read_parquet(INTERIM_DIR / "qa.parquet", columns=["subject"])
    assert set(df.subject.unique()) == set(SUBJECTS)
    assert set(df.split.unique()) == {"train", "val", "test"}
    assert not df.duplicated(["source", "source_id"]).any()
    assert df.groupby("split_group").split.nunique().max() == 1
    assert df.question_model.str.split().str.len().max() <= 32
    assert df.groupby("split", observed=True).subject.nunique().min() == 5
    emb = PROCESSED_DIR / "emb_question_model32_minilm.npy"
    manifest = json.loads(
        (INTERIM_DIR / "emb_question_model32_minilm.manifest.json").read_text()
    )
    assert manifest["input"]["texts"] == text_digest(df.question_model)
    assert (
        manifest["input"]["revision"] == MODEL_REVISION
        and sha(emb) == manifest["sha256"]
    )
    assert np.load(emb, mmap_mode="r").shape == (len(df), 384)
    splits = split_membership(df)
    counts = {str(k): int(v) for k, v in df.split.value_counts().items()}
    leakage = pd.read_csv(RESULTS / "reproduced_leakage.csv", index_col=0)
    recall = pd.read_csv(RESULTS / "reproduced_imbalance_recall.csv", index_col=0)
    reproduction = {
        "raw_rows_match": len(raw) == 140010,
        "clean_rows_match": len(df) == 132407,
        "split_counts_match": counts == {"train": 92685, "val": 19861, "test": 19861},
        "grouped_test_neighbor_rate": float(leakage.iloc[0, 0]),
        "random_test_neighbor_rate": float(leakage.iloc[1, 0]),
        "physics_recall_unbalanced": float(recall.loc["none", "physics"]),
        "physics_recall_smote": float(recall.loc["smote", "physics"]),
    }
    info = {
        "seed": SEED,
        "dataset_revisions": REVISIONS,
        "encoder_revision": MODEL_REVISION,
        "raw_rows": len(raw),
        "clean_rows": len(df),
        "split_counts": counts,
        "reproduction": reproduction,
        "split_sha256": hashlib.sha256(splits.encode()).hexdigest(),
        "embedding_sha256": sha(emb),
        "processed_sha256": sha(PROCESSED_DIR / "qa_clean.parquet"),
        "raw_files": {
            str(p.relative_to(RAW_DIR)): sha(p)
            for p in RAW_DIR.rglob("*")
            if p.name.endswith((".zip", ".gz"))
        },
        "packages": {
            k: version(k)
            for k in (
                "scikit-learn",
                "torch",
                "numpy",
                "pandas",
                "imbalanced-learn",
                "sentence-transformers",
            )
        },
    }
    save_json(RESULTS / "data_manifest.json", info)
    (PROCESSED_DIR / "split_membership.csv").write_text(splits)
    return info
