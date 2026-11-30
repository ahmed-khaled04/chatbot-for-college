"""AMIT Step 8. Evaluate only frozen models and rebuild the report from saved predictions."""

import argparse
import json
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc,
)
from chatbot_college.config import (
    ROOT,
    MODELS_DIR,
    RESULTS,
    FIGURES_DIR,
    SUBJECTS,
    PROCESSED_DIR,
)
from chatbot_college.experiments import processed, sha, save_json


def predict():
    run = json.loads((RESULTS / "selection.json").read_text())
    manifest = json.loads((RESULTS / "data_manifest.json").read_text())
    if manifest["split_sha256"] != run["split_sha256"]:
        raise ValueError("Selected model and split manifest disagree")
    if manifest["processed_sha256"] != sha(PROCESSED_DIR / "qa_clean.parquet"):
        raise ValueError("Processed data changed since selection")
    test = processed().query("split == 'test'").reset_index(drop=True)
    if len(test) != manifest["split_counts"]["test"]:
        raise ValueError("Test set changed since selection")
    benchmark = pd.read_csv(ROOT / "evaluation/questions.tsv", sep="\t")
    external = benchmark.query("split == 'final' and subject != 'outside'").copy()
    styled = [
        "Hi everyone, I have a question.\n\n" + q + "\n\nThanks for any insight!"
        for q in external.question
    ]
    rows = test[["source", "source_id", "subject", "question", "split_group"]].copy()
    rows["words"] = test.question_clean.str.split().str.len()
    for name in dict.fromkeys([run["baseline"], run["model"]]):
        path = MODELS_DIR / (name + ".joblib")
        if sha(path) != run["models"][name]:
            raise ValueError("Classifier checksum mismatch")
        bundle = joblib.load(path)
        X = bundle.features(test.question.tolist())
        rows[name] = bundle.estimator.predict(X)
        scores = bundle.scores_from_features(X)
        for index, label in enumerate(bundle.estimator.classes_):
            rows[name + "_score_" + label] = scores[:, index]
        external[name] = bundle.predict(external.question.tolist())
        external[name + "_forum"] = bundle.predict(styled)
    rows.to_parquet(RESULTS / "test_predictions.parquet", index=False)
    external.to_csv(RESULTS / "independent_subject_predictions.csv", index=False)


def report():
    run = json.loads((RESULTS / "selection.json").read_text())
    baseline, winner = run["baseline"], run["model"]
    data = pd.read_parquet(RESULTS / "test_predictions.parquet")
    external = pd.read_csv(RESULTS / "independent_subject_predictions.csv")
    metrics = {}
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for name in dict.fromkeys([baseline, winner]):
        pred = data[name]
        summary = classification_report(
            data.subject, pred, labels=SUBJECTS, output_dict=True, zero_division=0
        )
        curve = {}
        fig, ax = plt.subplots()
        for label in SUBJECTS:
            x, y, _ = roc_curve(data.subject.eq(label), data[name + "_score_" + label])
            curve[label] = float(auc(x, y))
            ax.plot(x, y, label=f"{label} {curve[label]:.3f}")
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.set(
            xlabel="False positive rate",
            ylabel="True positive rate",
            title=f"One-vs-rest ROC · {name}",
        )
        ax.legend()
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / f"08_roc_{name}.png")
        plt.close(fig)
        summary["ovr_auc_by_subject"] = curve
        summary["macro_ovr_auc"] = float(np.mean(list(curve.values())))
        metrics[name] = summary
    save_json(RESULTS / "classification.json", metrics)
    cm = confusion_matrix(data.subject, data[winner], labels=SUBJECTS)
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(cm, display_labels=SUBJECTS).plot(
        ax=ax, colorbar=False, cmap="Blues", values_format="d"
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "08_confusion.png")
    plt.close(fig)
    failures = data[data.subject != data[winner]]
    text = [
        "# Final subject-classifier evaluation",
        "",
        f"The frozen {winner} classifier was evaluated on {len(data):,} held-out rows. The split and model selection precede these predictions.",
        "",
        "| Model | Accuracy | Macro precision | Macro recall | Macro F1 | Macro OvR AUC |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, s in metrics.items():
        m = s["macro avg"]
        text.append(
            f"| {name} | {s['accuracy']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1-score']:.4f} | {s['macro_ovr_auc']:.4f} |"
        )
    text += [
        "",
        "## Errors and source style",
        "",
        "| True subject | Precision | Recall | F1 | Most frequent wrong subject | Accuracy at ≤12 words | Accuracy at >12 words |",
        "|---|---:|---:|---:|---|---:|---:|",
    ]
    for label in SUBJECTS:
        row = metrics[winner][label]
        group = data[data.subject == label]
        mis = failures.loc[failures.subject == label, winner].value_counts()
        top = f"{mis.index[0]} ({int(mis.iloc[0])} errors)" if len(mis) else "None"
        slices = [
            f"{part[winner].eq(label).mean():.3f} (n={len(part)})"
            if len(part)
            else "— (n=0)"
            for part in [group[group.words <= 12], group[group.words > 12]]
        ]
        text.append(
            f"| {label} | {row['precision']:.3f} | {row['recall']:.3f} | {row['f1-score']:.3f} | {top} | {slices[0]} | {slices[1]} |"
        )
    errors = failures.groupby("subject", observed=True).head(4).copy()
    errors["question"] = errors.question.str.replace(
        r"(?m)[ \t]+$", "", regex=True
    ).str.strip()
    errors[["subject", winner, "source", "source_id", "question"]].to_csv(
        RESULTS / "error_examples.csv", index=False
    )
    text += [
        "",
        "## Independent questions",
        "",
        f"The frozen classifier answered the routing task correctly on {int(external[winner].eq(external.subject).sum())} of {len(external)} original final questions. Each subject contributed ten. This small, assistant-authored sample is descriptive.",
        f"After the same forum greeting and sign-off were added to each question, {int(external[winner + '_forum'].eq(external.subject).sum())} of {len(external)} labels were correct and {int(external[winner + '_forum'].ne(external[winner]).sum())} predictions changed.",
        "",
        "The historic 32-word cap was selected on the full corpus before the split. Source and subject are confounded for Computer Science. Length slices and the independent questions help characterize this risk. A larger student-authored set from additional sources would give a stronger external estimate.",
        "",
        "The saved predictions contain one row per source record and one decision score per class. ROC uses each class’s own margin or probability. The classification report, confusion matrix, and error examples can be regenerated without fitting a model.",
    ]
    (ROOT / "reports/final_evaluation.md").write_text("\n".join(text) + "\n")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if not args.report_only:
        predict()
    report()
