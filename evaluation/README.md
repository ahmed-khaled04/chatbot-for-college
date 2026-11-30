# Independent question set

The 100 in-scope English questions and reference points were written by the implementing assistant before the classifier predictions or retrieval results were inspected. Each subject contributes ten development and ten final questions. Ten additional out-of-scope requests test abstention, five per split. A student or instructor did not author these labels.

Use development queries to select the retrieval method and score threshold. Freeze the configuration before running final questions. Report subject routing, evidence retrieval with the correct subject supplied, and the complete automatic route separately. Correct routing alone does not establish that an answer is useful.

For evidence assessment, a relevant record must contain information sufficient to answer the question, including a transferable rule for a numerical exercise. A shared subject or a different exercise's numerical answer alone is insufficient. For answer review, check correctness against the expected points, direct relevance to the question, and support in the displayed citations. Report abstentions separately from wrong answers and give denominators.


## Retrieval judgments

The local Ollama Llama 3.1 model assesses a pooled set of up to ten records per question. The pool combines the first five hits from each retriever under the expected subject. Record order is shuffled with a deterministic seed, and the judge sees the question, reference answer, original question, and answer excerpt. A judgment is accepted only if its quotation matches the archived answer excerpt. The reported recall and reciprocal rank apply to this judged pool. The evaluation cannot identify every relevant record in the full index. The automatic route is assessed over the three records the app can use.

## Final answer review

Review all 55 final responses and record a row for each query. For delivered in-scope answers, mark each criterion independently as 1 or 0.

- **Correct.** The answer includes the expected concept or result, with no material contradiction.
- **Relevant.** The response addresses the question directly.
- **Grounded.** The shown record supports the claims in the answer. Review the source alongside the answer.
- **Abstained.** The system returned an insufficient-evidence response. Track these outcomes as coverage and count out-of-scope abstentions separately.

Run `python scripts/answer_report.py` to aggregate the answer review. ROUGE-L and MiniLM-based BERTScore compare delivered text with the reference points. These scores supplement the three review criteria.

The original answer run is preserved as `answers_before_guard.jsonl` with its own review. The release replay uses the same questions after fixing worked-example and prompt defects. Use `python scripts/answer_report.py --before-guard` for the archived run and `python scripts/answer_report.py` for the replay.
