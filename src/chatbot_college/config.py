"""Project-wide paths and constants."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"
FIGURES_DIR = Path(os.environ.get("COLLEGE_FIGURES_DIR", ROOT / "reports" / "figures"))
RESULTS = ROOT / "reports" / "results"

SEED = 42

SUBJECTS = ["physics", "chemistry", "biology", "math", "cs"]
SCHEMA = ["question", "answer", "subject", "topic", "sub_topic", "source"]

# Step 5b / 6 decisions
MAX_QUESTION_WORDS = 32  # classifier input cap (leakage vs content experiment)
IMBALANCE_STRATEGY = "smote"  # train split only; see notebooks/06_imbalance.ipynb
