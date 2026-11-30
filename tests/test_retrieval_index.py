import json
import numpy as np
import pandas as pd
from chatbot_college.config import SUBJECTS
from chatbot_college.models import retriever


def test_index_excludes_validation_and_test_and_retrieves_full_question(
    tmp_path, monkeypatch
):
    rows = []
    for subject in SUBJECTS:
        for split in ["train", "val", "test"]:
            for i in range(2):
                rows.append(
                    dict(
                        split=split,
                        subject=subject,
                        source="fixture",
                        source_id=f"{subject}-{split}-{i}",
                        question_clean=f"{subject} common concept {i}",
                        answer_clean=f"{subject} explanation",
                    )
                )
    frame = pd.DataFrame(rows)
    dest = tmp_path / "index"
    (tmp_path / "data_manifest.json").write_text(
        json.dumps({"split_sha256": "fixture"})
    )

    def encoder(texts, path):
        np.save(path, np.ones((len(texts), 2), dtype=np.float32))

    monkeypatch.setattr(retriever, "INDEX", dest)
    monkeypatch.setattr(retriever, "RESULTS", tmp_path)
    monkeypatch.setattr(retriever, "processed", lambda: frame)
    monkeypatch.setattr(retriever, "embed", encoder)
    retriever.build()
    idx = retriever.Retriever(dest, methods=("tfidf",))
    assert len(idx.records) == 10
    assert all("-train-" in key for key in idx.records.source_id)
    hits = idx.search("the " * 32 + "physics", "physics", "tfidf", k=20)
    assert len(hits) == 2 and all(
        r["subject"] == "physics" and r["score"] > 0 for r in hits
    )
