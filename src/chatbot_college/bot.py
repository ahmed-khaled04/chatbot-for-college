"""Application entry point shared by Streamlit, evaluation, and smoke tests."""

from functools import lru_cache
import json
import os
import joblib
from chatbot_college.config import MODELS_DIR, RESULTS, SUBJECTS
from chatbot_college.data.clean import clean_question
from chatbot_college.experiments import sha
from chatbot_college.models.generator import generate
from chatbot_college.models.retriever import INDEX, Retriever


class CollegeBot:
    def __init__(self, backend=None):
        config = json.loads((RESULTS / "retrieval_selection.json").read_text())
        selected = json.loads((RESULTS / "selection.json").read_text())
        info = json.loads((INDEX / "manifest.json").read_text())
        path = MODELS_DIR / (selected["model"] + ".joblib")
        if (
            sha(path) != selected["models"][selected["model"]]
            or config["index_sha256"] != sha(INDEX / "manifest.json")
            or selected["split_sha256"] != info["split_sha256"]
        ):
            raise ValueError(
                "The classifier, index and retrieval settings must come from the same run"
            )
        self.classifier = joblib.load(path)
        self.method = config["method"]
        self.threshold = config["threshold"]
        self.retriever = Retriever(methods=(self.method,))
        self.backend = backend or os.environ.get("COLLEGE_BACKEND", "ollama")

    def answer(self, question, subject=None):
        if not isinstance(question, str) or not clean_question(question):
            raise ValueError("Enter a question with some text.")
        if subject is not None and subject not in SUBJECTS:
            raise ValueError("Unknown subject")
        predicted = str(self.classifier.predict([question])[0])
        used = subject or predicted
        hits = self.retriever.search(question, used, self.method, k=3)
        evidence = [hit for hit in hits if hit["score"] >= self.threshold]
        result = generate(question, evidence, self.backend)
        return dict(result, detected_subject=predicted, subject=used)


@lru_cache(maxsize=1)
def _bot():
    return CollegeBot()


def answer(question, subject=None):
    return _bot().answer(question, subject)
