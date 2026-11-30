import joblib
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

from chatbot_college.features import embeddings
from chatbot_college.models.classifier import SubjectClassifier


def test_raw_text_parity_and_reload(tmp_path):
    clf = make_pipeline(CountVectorizer(), MultinomialNB()).fit(
        ["force mass", "wave force", "divide integer", "integer number"],
        ["physics", "physics", "math", "math"],
    )
    bundle = SubjectClassifier(clf, "text")
    q = "Question: <b>force</b> " + "mass " * 32 + "integer"
    assert bundle.features([q]) == ["force" + " mass" * 31]
    path = tmp_path / "model.joblib"
    joblib.dump(bundle, path)
    assert joblib.load(path).predict([q]).tolist() == ["physics"]


def test_cache_changes_with_text_order_revision_and_corruption(tmp_path, monkeypatch):
    calls = []

    class Fake:
        def encode(self, texts, **options):
            calls.append(list(texts))
            return np.array([[len(s)] for s in texts], dtype=np.float32)

    monkeypatch.setattr(embeddings, "encoder", lambda model, revision: Fake())
    path = tmp_path / "cache.npy"
    for texts, revision in [
        (["a", "bb"], "a"),
        (["a", "bb"], "a"),
        (["bb", "a"], "a"),
        (["bb", "a"], "b"),
    ]:
        assert embeddings.embed(texts, path, revision=revision).ravel().tolist() == [
            len(s) for s in texts
        ]
    assert len(calls) == 3
    path.write_bytes(b"broken")
    embeddings.embed(["bb", "a"], path, revision="b")
    assert len(calls) == 4
