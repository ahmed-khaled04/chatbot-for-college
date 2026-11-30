"""Train-only subject indexes. Query representations use the full cleaned question."""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from chatbot_college.config import MODELS_DIR, RESULTS, SUBJECTS
from chatbot_college.data.clean import clean_question
from chatbot_college.experiments import processed, save_json, sha
from chatbot_college.features.embeddings import embed

INDEX = MODELS_DIR / "retrieval"


def build():
    df = (
        processed()
        .query("split == 'train'")
        .sort_values(["subject", "source", "source_id"])
    )
    columns = ["source", "source_id", "subject", "question_clean", "answer_clean"]
    df = df[columns].reset_index(drop=True)
    if df.empty or df.duplicated(["source", "source_id"]).any():
        raise ValueError("A nonempty index with unique source records is required")
    INDEX.mkdir(parents=True, exist_ok=True)
    # Publish the manifest last. A partial rebuild must never serve a mixed index.
    manifest = INDEX / "manifest.json"
    manifest.unlink(missing_ok=True)
    df.to_parquet(INDEX / "records.parquet", index=False)
    vec = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
        max_features=200000,
        dtype=np.float32,
    )
    matrix = vec.fit_transform(df.question_clean)
    sparse.save_npz(INDEX / "lexical.npz", matrix)
    joblib.dump(vec, INDEX / "vectorizer.joblib", compress=3)
    embed(df.question_clean.tolist(), INDEX / "semantic.npy")
    files = ["records.parquet", "lexical.npz", "vectorizer.joblib", "semantic.npy"]
    save_json(
        manifest,
        {
            "rows": len(df),
            "split": "train",
            "split_sha256": json.loads((RESULTS / "data_manifest.json").read_text())[
                "split_sha256"
            ],
            "files": {name: sha(INDEX / name) for name in files},
        },
    )


class Retriever:
    def __init__(self, folder=INDEX, methods=("tfidf", "minilm")):
        self.folder = Path(folder)
        meta = json.loads((self.folder / "manifest.json").read_text())
        if meta["split"] != "train":
            raise ValueError("Evidence index must contain training records")
        names = ["records.parquet"]
        if "tfidf" in methods:
            names += ["vectorizer.joblib", "lexical.npz"]
        if "minilm" in methods:
            names += ["semantic.npy"]
        for name in names:
            if sha(self.folder / name) != meta["files"][name]:
                raise ValueError(f"Rebuild the inconsistent retrieval index ({name})")
        self.records = pd.read_parquet(self.folder / "records.parquet")
        self.bounds = {}
        for subject in SUBJECTS:
            ix = np.flatnonzero(self.records.subject == subject)
            if not len(ix) or ix[-1] - ix[0] + 1 != len(ix):
                raise ValueError(f"Invalid index order for {subject}")
            self.bounds[subject] = slice(ix[0], ix[-1] + 1)
        if "tfidf" in methods:
            self.vec = joblib.load(self.folder / "vectorizer.joblib")
            self.lex = sparse.load_npz(self.folder / "lexical.npz").tocsr()
        if "minilm" in methods:
            self.dense = np.load(self.folder / "semantic.npy", mmap_mode="r")

    def search(self, question, subject, method, k=5):
        text = clean_question(question)
        if not text or k <= 0:
            return []
        block = self.bounds[subject]
        if method == "tfidf":
            scores = (self.lex[block] @ self.vec.transform([text]).T).toarray().ravel()
        elif method == "minilm":
            scores = self.dense[block] @ embed([text])[0]
        else:
            raise ValueError(f"Unknown retrieval method {method}")
        hits = np.argsort(-scores, kind="stable")[:k]
        result = []
        for i in hits:
            row = self.records.iloc[int(i) + block.start]
            result.append(
                {
                    "source": str(row.source),
                    "id": str(row.source_id),
                    "subject": subject,
                    "question": row.question_clean,
                    "answer": row.answer_clean,
                    "score": float(scores[i]),
                }
            )
        return result


if __name__ == "__main__":
    build()
