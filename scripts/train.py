"""AMIT Step 7. Fit and compare models on group-disjoint development data."""

import json
import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from chatbot_college.config import (
    FIGURES_DIR,
    MODELS_DIR,
    PROCESSED_DIR,
    RESULTS,
    SEED,
    SUBJECTS,
)
from chatbot_college.experiments import processed, save_json, sha, verify_data
from chatbot_college.models.classifier import SubjectClassifier
from chatbot_college.models.imbalance import resample


def metrics(y, pred):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, pred, labels=SUBJECTS, average="macro", zero_division=0
    )
    return dict(
        accuracy=accuracy_score(y, pred),
        precision=precision,
        recall=recall,
        macro_f1=f1,
    )


def vectorizer():
    return TfidfVectorizer(
        min_df=2,
        sublinear_tf=True,
        ngram_range=(1, 2),
        max_features=160000,
        dtype=np.float32,
    )


def candidates():
    # Insertion order is the simplicity tie-breaker.
    return {
        "majority": ("text", DummyClassifier(strategy="most_frequent")),
        "tfidf_nb": ("text", make_pipeline(vectorizer(), MultinomialNB(alpha=0.3))),
        "tfidf_svm": (
            "text",
            make_pipeline(vectorizer(), LinearSVC(C=1, random_state=SEED)),
        ),
        "minilm_lr": (
            "dense",
            LogisticRegression(C=1, max_iter=500, random_state=SEED),
        ),
        "minilm_svm": ("dense", LinearSVC(C=1, random_state=SEED)),
        "minilm_mlp": (
            "dense",
            MLPClassifier(
                hidden_layer_sizes=(64,),
                alpha=0.01,
                max_iter=40,
                n_iter_no_change=5,
                tol=0.0005,
                batch_size=512,
                random_state=SEED,
            ),
        ),
    }


def train():
    manifest = verify_data()
    df = processed()
    emb = np.load(PROCESSED_DIR / "emb_question_model32_minilm.npy", mmap_mode="r")
    train_rows = np.flatnonzero(df.split == "train")
    val_rows = np.flatnonzero(df.split == "val")
    texts = df.question_model.to_numpy()
    y = df.subject.astype(str).to_numpy()
    groups = df.split_group.to_numpy()
    configs = candidates()
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
    rows = []
    for fold, (a, b) in enumerate(
        cv.split(train_rows, y[train_rows], groups[train_rows]), 1
    ):
        a, b = train_rows[a], train_rows[b]
        assert not set(groups[a]).intersection(groups[b])
        dense, balanced = resample(emb[a], y[a], "smote", SEED)
        for name, (kind, prototype) in configs.items():
            X = emb if kind == "dense" else texts
            clf = clone(prototype)
            clf.fit(
                dense if kind == "dense" else X[a],
                balanced if kind == "dense" else y[a],
            )
            row = dict(
                model=name,
                fold=fold,
                train_macro_f1=metrics(y[a], clf.predict(X[a]))["macro_f1"],
                **metrics(y[b], clf.predict(X[b])),
            )
            rows.append(row)
            print(f"fold {fold} {name} macro-F1 {row['macro_f1']:.5f}", flush=True)
        pd.DataFrame(rows).to_csv(RESULTS / "cv_folds.csv", index=False)
    avg = (
        pd.DataFrame(rows)
        .groupby("model", sort=False)
        .mean(numeric_only=True)
        .drop(columns="fold")
    )
    avg["cv_f1_sd"] = pd.DataFrame(rows).groupby("model").macro_f1.std()
    avg = avg.sort_values("macro_f1", ascending=False, kind="stable")
    avg.to_csv(RESULTS / "model_comparison.csv")
    winner = avg.index[0]
    curves = []
    kind, base = configs[winner]
    X = emb if kind == "dense" else texts
    rng = np.random.default_rng(SEED)
    shuffled = rng.permutation(np.unique(groups[train_rows]))
    for fraction in (0.1, 0.3, 0.6, 1.0):
        subset = train_rows[
            np.isin(
                groups[train_rows], shuffled[: max(1, int(len(shuffled) * fraction))]
            )
        ]
        a, b = (
            resample(X[subset], y[subset], "smote", SEED)
            if kind == "dense"
            else (X[subset], y[subset])
        )
        model = clone(base).fit(a, b)
        curves.append(
            dict(
                rows=len(subset),
                train=metrics(y[subset], model.predict(X[subset]))["macro_f1"],
                validation=metrics(y[val_rows], model.predict(X[val_rows]))["macro_f1"],
            )
        )
    curves = pd.DataFrame(curves)
    curves.to_csv(RESULTS / "learning_curve.csv", index=False)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    curves.plot(
        x="rows",
        y=["train", "validation"],
        marker="o",
        ylabel="Macro-F1",
        xlabel="Training rows",
        title=winner,
    )
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "07_learning_curve.png")
    plt.close()
    avg.macro_f1.sort_values().plot.barh(
        xlim=(0, 1),
        xlabel="Five-fold mean macro-F1",
        title="Subject classifier comparison",
    )
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "07_model_comparison.png")
    plt.close()
    MODELS_DIR.mkdir(exist_ok=True)
    for name in dict.fromkeys(["tfidf_nb", winner]):
        rep, proto = configs[name]
        fitted = (
            model
            if name == winner
            else clone(proto).fit(texts[train_rows], y[train_rows])
        )
        bundle = SubjectClassifier(fitted, rep)
        path = MODELS_DIR / f"{name}.joblib"
        joblib.dump(bundle, path, compress=3)
        probe = df.question.iloc[val_rows[:20]].tolist()
        assert np.array_equal(joblib.load(path).predict(probe), bundle.predict(probe))
    selection = {
        "model": winner,
        "representation": kind,
        "baseline": "tfidf_nb",
        "cv_macro_f1": float(avg.iloc[0].macro_f1),
        "validation_macro_f1": float(curves.iloc[-1].validation),
        "seed": SEED,
        "split_sha256": manifest["split_sha256"],
        "models": {n: sha(MODELS_DIR / f"{n}.joblib") for n in {winner, "tfidf_nb"}},
        "probe_questions": probe,
        "probe_predictions": bundle.predict(probe).tolist(),
    }
    save_json(RESULTS / "selection.json", selection)
    print(
        json.dumps(
            {k: selection[k] for k in ["model", "cv_macro_f1", "validation_macro_f1"]}
        )
    )


if __name__ == "__main__":
    with threadpool_limits(limits=3):
        train()
