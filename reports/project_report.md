# College Study Desk project report

## Objective

Build a local tutor for five college subjects. A subject classifier routes each question into a training-only question-and-answer index. The app presents an evidence-grounded reply, a labeled retrieved answer, or a clear abstention. Students can inspect the original evidence and override the detected subject.

## Data and preparation

The reproducible rebuild started with 140,010 records spanning Physics, Chemistry, Biology, Mathematics, and Computer Science. CAMEL supplies four synthetic data collections. Computer Science uses a public Stack Exchange archive. Exact and semantic duplicate removal left 132,585 rows. Missing-value checks left 132,431 rows. Removing broken or unusable outlier answers left 132,407 rows.

The project uses the existing cleaner, a 32-word classifier input, and full cleaned questions for search. The group-aware split keeps near-duplicate groups together. Training contains 92,685 rows. Validation and test contain 19,861 each. The test-to-train cosine audit at 0.93 yielded no matches. The historical random split yielded 19.23%.

The dataset revision and license attributions are in the README. The Step 1–6 notebooks and figures document the exploratory checks. The rebuild writes fresh notebook outputs into a separate local cache.

## Model selection and evaluation

The model selection compared six candidates with five stratified, group-disjoint folds on the training split. TF-IDF vocabulary fitting stayed inside each fold. SMOTE balanced dense training-fold embeddings only. The sparse lexical models kept their inputs sparse.

TF-IDF Linear SVM placed first with mean macro-F1 of 0.9791. The nearest competitor, MiniLM with a small MLP, scored 0.9721 and reached its iteration cap in every fold. TF-IDF Naive Bayes scored 0.9605. The selected model's validation macro-F1 rose from 0.9611 at 9,635 training rows to 0.9819 at 92,685. Its final training score was 0.9985. The gap was 0.0166 and the curve was still rising. A new Python process reproduced the saved pipeline's predictions for all 20 validation probes.

On the frozen holdout of 19,861 corpus questions, SVM accuracy was **98.26%** and macro-F1 was **0.9791**. Naive Bayes reached 96.85% accuracy and 0.9623 macro-F1. The SVM's macro one-vs-rest ROC-AUC was 0.9991. Chemistry had the lowest recall among the five subjects at 95.7%. Chemistry and Physics were often confused.

The SVM routed 32 of 50 independently phrased final questions correctly. In a paired stress test with an added forum-style greeting and sign-off, it routed 10 of 50 correctly. These questions were written by the implementing assistant. Their results show a practical reason to offer the subject override. Broader student-written benchmarks and additional source coverage are priorities for a follow-up evaluation.

[Model comparison and learning curves](../notebooks/07_fit_diagnostics.ipynb) · [Final classifier evaluation](final_evaluation.md)

## Retrieval and local generation

The index contains 92,685 training records. Each record retains its dataset, source ID, cleaned question, and cleaned answer. The app searches only the selected subject. Automatic routing uses the frozen classifier and manual routing uses the student’s selection.

On 50 development course questions, TF-IDF found judged evidence in its top five for 48% of queries. MiniLM did so for 66%. Among the 39 questions with at least one judged record in the combined pool, Recall@5 was 0.4573 for TF-IDF and 0.7126 for MiniLM. The development results selected MiniLM at a cosine threshold of 0.56, with up to three retrieved records sent to the answering pipeline.

The local Llama model drafts the answer and returns a source number and quotation. The app checks the quotation against the record before showing the answer. The observable evidence helps students assess the reply. Generation may still omit a key detail or make a claim the source cannot support. The final answer review measures that risk directly.

### Final retrieval results

The final pool had judged evidence for 32 of 50 course questions. The judge was local Llama 3.1. Every accepted judgment included a quotation verified against the archived evidence. Recall and reciprocal rank therefore describe this pooled benchmark.

| Test configuration | Pooled recall at first rank | Pooled recall at cutoff | Reciprocal rank at cutoff | Hit at cutoff across all 50 |
|---|---:|---:|---:|---:|
| TF-IDF with expected subject, cutoff 5 | 0.0444 | 0.3446 | 0.2703 | 32% |
| MiniLM with expected subject, cutoff 5 | 0.3443 | 0.7370 | 0.6547 | 54% |
| MiniLM with automatic routing and threshold, cutoff 3 | 0.2502 | 0.4068 | 0.4375 | 34% |

### Answer-quality assessment

The first final answer run delivered 17 of 50 in-scope answers. The review marked 6 correct, 15 relevant, and 14 supported by the displayed source. It exposed two worked-example failures. The bot copied a derivative from a different coefficient and added a unit to a geometry question that had none. The updated answer pipeline checks that explicit givens, powers, and units match the student problem. It also asks the generator to answer the complete question, including the mechanism in a why question and both sides of a comparison.

The team can inspect both recorded runs. The release replay reused the same answers benchmark after the defect was identified. The classifier, retriever, evidence threshold, and retrieval judgments stayed frozen throughout that replay.

| Subject | Final course questions | Delivered | Correct | Relevant | Fully grounded |
|---|---:|---:|---:|---:|---:|
| Physics | 10 | 0 | 0 | 0 | 0 |
| Chemistry | 10 | 6 | 6 | 6 | 5 |
| Biology | 10 | 7 | 7 | 7 | 7 |
| Mathematics | 10 | 1 | 1 | 1 | 1 |
| Computer Science | 10 | 7 | 5 | 7 | 4 |
| **Total** | **50** | **21** | **19** | **21** | **17** |

The release replay abstained on all five out-of-scope questions. It also abstained on all ten final Physics questions and nine final Math questions. Those abstentions matter alongside the 19 correct answers. The sustained out-of-scope result comes from a small sample. A separate development smoke test produced a cited answer in each of the five subjects, including Physics.

A matching quotation confirms that text appears in the record. Four delivered answers still included claims the displayed record did not fully support. Two Computer Science answers were incomplete or mistaken. Some archived answers themselves are incomplete. The coverage and grounding trade-offs leave room to improve corpus quality, student-language routing, and reasoning for exercises with new givens. The answer review was done by the implementing assistant. The optional lexical and semantic overlap metrics were ROUGE-L F1 of 0.1777 and MiniLM-based BERTScore F1 of 0.5287 for delivered answers.

[Retrieval metrics](results/retrieval_final.json) · [Answer review](results/answer_review.csv) · [Answer coverage](results/answer_quality.json)

## Delivery and verification

The Streamlit app runs locally with the saved classifier and retrieval index. A live browser run recorded a cited biology reply, source expansion, and an abstention for an out-of-scope question. The automated smoke test used working artifacts for all five subjects and verified subject override, history clearing, and the labeled source fallback when Ollama's model was unavailable. All 27 automated tests passed.

[Setup and architecture](../README.md) · [Slide-ready content](presentation.md) · [Demo script](demo_script.md) · [21-second recording](demo.mp4)
