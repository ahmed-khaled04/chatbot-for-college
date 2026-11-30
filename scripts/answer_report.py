"""Summarize independently reviewed final answers and compute supplemental overlap metrics."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from rouge_score.rouge_scorer import RougeScorer
from huggingface_hub import hf_hub_download
from bert_score import BERTScorer
from chatbot_college.config import ROOT, RESULTS, SUBJECTS
from chatbot_college.experiments import save_json
from chatbot_college.features.embeddings import DEFAULT_MODEL, MODEL_REVISION


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--before-guard", action="store_true", help="Summarize the archived first run"
    )
    args = parser.parse_args()
    answers_file = (
        "answers_before_guard.jsonl" if args.before_guard else "answers_final.jsonl"
    )
    suffix = "_before_guard" if args.before_guard else ""
    answers = pd.DataFrame(
        json.loads(x) for x in (RESULTS / answers_file).read_text().splitlines()
    )
    benchmark = pd.read_csv(ROOT / "evaluation/questions.tsv", sep="\t")
    expected = benchmark[benchmark["split"] == "final"].set_index("question")["subject"]
    if (
        len(answers) != len(expected)
        or answers.question.duplicated().any()
        or not answers.question.map(expected).eq(answers.subject).all()
    ):
        raise ValueError("Expected benchmark subjects do not match the saved answers")
    review = pd.read_csv(RESULTS / f"answer_review{suffix}.csv", keep_default_na=False)
    if set(review.qid) != set(answers.qid):
        raise ValueError("Every final response needs exactly one reviewed row")
    rows = answers.merge(review, on="qid", validate="one_to_one")
    abstain = rows["mode"].eq("insufficient")
    inscope = rows.subject.ne("outside")
    delivered = rows[~abstain & inscope]
    for col in ("correct", "relevant", "grounded"):
        if not set(delivered[col].astype(str)).issubset({"0", "1"}):
            raise ValueError(f"Unscored delivered answer in {col}")
    result = {
        "final_queries": len(rows),
        "in_scope": int(inscope.sum()),
        "out_of_scope": int((~inscope).sum()),
        "in_scope_delivered": len(delivered),
        "in_scope_abstentions": int((inscope & abstain).sum()),
        "outside_abstentions": int((~inscope & abstain).sum()),
        "modes": {str(k): int(v) for k, v in rows["mode"].value_counts().items()},
    }
    for col in ("correct", "relevant", "grounded"):
        result[col + "_delivered"] = int(delivered[col].astype(int).sum())
    result["by_subject"] = {}
    for subject in SUBJECTS:
        actual = delivered[delivered.subject == subject]
        result["by_subject"][subject] = {
            "questions": int(rows.subject.eq(subject).sum()),
            "delivered": len(actual),
            **{
                col: int(actual[col].astype(int).sum())
                for col in ("correct", "relevant", "grounded")
            },
        }
    if len(delivered):
        rouge = RougeScorer(["rougeL"], use_stemmer=True)
        result["rougeL_F1_delivered"] = float(
            np.mean(
                [
                    rouge.score(r.expected, r.answer)["rougeL"].fmeasure
                    for r in delivered.itertuples()
                ]
            )
        )
        local = Path(
            hf_hub_download(
                DEFAULT_MODEL,
                "model.safetensors",
                revision=MODEL_REVISION,
                local_files_only=True,
            )
        ).parent
        scorer = BERTScorer(
            model_type=str(local),
            num_layers=6,
            device="cpu",
            rescale_with_baseline=False,
            use_fast_tokenizer=True,
        )
        _, _, f = scorer.score(
            delivered.answer.tolist(), delivered.expected.tolist(), batch_size=8
        )
        result["bertscore_F1_minilm_layer6_delivered"] = float(f.mean())
    save_json(RESULTS / f"answer_quality{suffix}.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
