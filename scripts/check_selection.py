"""Acceptance check in a fresh process, with the frozen artifacts."""

import json
import joblib
import numpy as np
from chatbot_college.config import MODELS_DIR, RESULTS
from chatbot_college.experiments import sha

if __name__ == "__main__":
    run = json.loads((RESULTS / "selection.json").read_text())
    path = MODELS_DIR / (run["model"] + ".joblib")
    assert sha(path) == run["models"][run["model"]]
    actual = joblib.load(path).predict(run["probe_questions"])
    np.testing.assert_array_equal(actual, run["probe_predictions"])
    print(f"Fresh-process reload reproduced all {len(actual)} validation predictions.")
