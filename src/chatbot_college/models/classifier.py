"""A serializable raw-question classifier. Training and serving share this transformation."""

from dataclasses import dataclass
import numpy as np
from chatbot_college.config import MAX_QUESTION_WORDS
from chatbot_college.data.clean import clean_question, truncate_words
from chatbot_college.features.embeddings import DEFAULT_MODEL, MODEL_REVISION, embed


@dataclass
class SubjectClassifier:
    estimator: object
    representation: str
    cap: int = MAX_QUESTION_WORDS
    model_name: str = DEFAULT_MODEL
    revision: str = MODEL_REVISION

    def features(self, questions):
        texts = [truncate_words(clean_question(q), self.cap) for q in questions]
        if self.representation == "dense":
            return embed(texts, model_name=self.model_name, revision=self.revision)
        return texts

    def predict(self, questions):
        return self.estimator.predict(self.features(questions))

    def scores_from_features(self, features):
        if hasattr(self.estimator, "predict_proba"):
            return self.estimator.predict_proba(features)
        return np.asarray(self.estimator.decision_function(features))
