# College Subjects Chatbot — Project Plan

AMIT Data Science & AI Diploma · Graduation Project · 4 weeks · 2 members

## Implementation record

The starting assessment and the frozen independent question set were committed in `4180d0a`. The rebuild pins five dataset revisions and the MiniLM revision. Executed copies of the historical notebooks go to the local rebuild cache. The original planning decisions are retained in the decisions log.

The rebuild reproduced 140,010 raw and 132,407 cleaned records. The split contained 92,685 training, 19,861 validation, and 19,861 test rows. No group crossed a split. The test-to-train cosine check at 0.93 found zero matches, compared with 19.23% under the historical random-split check.

Step 6 reproduced the validation Physics recall increase from 91.82% to 93.49%. Step 7 selected TF-IDF with Linear SVM after five group-aware folds. Mean macro-F1 was 0.9791. Validation macro-F1 rose from 0.9611 at 9,635 training rows to 0.9819 at 92,685 rows. A fresh process reproduced all 20 saved probe predictions. The MiniLM MLP reached the 40-iteration cap in each fold.

Step 8 measured 98.26% accuracy, 0.9791 macro-F1, and 0.9991 macro one-vs-rest AUC on the held-out corpus. Independent-question accuracy was 32/50. Applying the same forum greeting and sign-off to those questions reduced accuracy to 10/50. These results are recorded in the [classification report](reports/final_evaluation.md).

The answering pipeline uses a training-only MiniLM index and Ollama `llama3.1:8b`. The development set selected a 0.56 threshold. On final queries with the expected subject supplied, MiniLM had a 54% top-five hit rate and TF-IDF had 32%. The release replay answered 21/50 in-scope questions. The review marked 19 correct and 17 fully grounded. All five out-of-scope questions received an abstention. The first run and the revised worked-example checks are documented in the [project report](reports/project_report.md).

The local Streamlit app passed the live browser check and the end-to-end smoke test with saved artifacts. Development probes returned cited answers for all five subjects. Subject override, history clearing, and the unavailable-generator fallback passed. The full test suite passed 27 tests. The verified recording is in [reports/demo.mp4](reports/demo.mp4).

## 1. Goal

A chatbot that answers student questions about college subjects (Physics, Chemistry, Biology, Math, Computer Science).
It follows the 8 mandatory preprocessing/evaluation steps, and every step is shown in a notebook with plots and written conclusions.

## 2. Approach (hybrid: classify, then retrieve, then generate)

```
user question
   │
   ▼
text cleaning (same pipeline as training; classifier sees the first 32 words)
   │
   ▼
[Model A] Subject classifier ──► predicted subject
   │                                (graded ML part: steps 6–8 apply here)
   ▼
[Model B] Semantic retriever (MiniLM embeddings + exact cosine top-k), searched within that subject
   │
   ▼
top-k similar Q&A pairs ──► abstain when evidence is insufficient
   │
   ▼
[Model C] Local Ollama generator writes the answer from question + top-k context (RAG)
   │        (shows the retrieved source answer when generation is unavailable)
   ▼
Streamlit chat UI (answer + retrieved sources)
```

Why this design:
- **Classification** produces a labelled target, so the required steps all apply properly: imbalance handling, over/underfitting checks, confusion matrix, ROC-AUC, and a baseline-vs-final comparison.
- **Retrieval** keeps the answers grounded in the dataset. The **local generator** turns the retrieved text into a natural reply. It runs offline on a laptop (Apple GPU/MPS) with no API costs.

## 3. Data

| Subject | Source (Hugging Face) | Rows loaded | License |
|---|---|---|---|
| Physics | `camel-ai/physics` | 20,000 | CC BY-NC 4.0 |
| Chemistry | `camel-ai/chemistry` | 20,000 | CC BY-NC 4.0 |
| Biology | `camel-ai/biology` | 20,000 | CC BY-NC 4.0 |
| Math | `camel-ai/math` | 50,000 | CC BY-NC 4.0 |
| CS | `flax-sentence-embeddings/stackexchange_titlebody_best_voted_answer_jsonl` (`cs.stackexchange.com`) | 30,010 | CC BY-NC-SA 4.0 |

- camel-ai provides synthetic GPT Q&A with topic and sub-topic labels. Stack Exchange provides real forum Q&A with no topic labels.
- Non-commercial licenses are fine for an academic project; they must be credited in the README.
- Rejected:
  - small CS multiple-choice sets (100–1.8k rows);
  - Stack Exchange for every subject (the dump has no college-level math.stackexchange);
  - `sciq` (multiple-choice format).

**Main risk: style leakage.** CS is real forum text and the others are synthetic, so a classifier could learn style instead of subject. This was confirmed in step 5 and reduced in step 5b (see below).

## 4. The 8 required steps: what was done

| Step | Notebook | Result |
|---|---|---|
| **1. Load & explore** | `01_load_explore.ipynb` | Loaded 140,010 rows. Checked shape, dtypes, summary statistics, samples and type mismatches. Found imbalance (Math 35.7%), 100% missing CS topics, HTML and `Question:` prefixes, and a style gap between the sources. |
| **2. Duplicates** | `02_duplicates.ipynb` | Exact, normalised, cross-subject and semantic (MiniLM, cos ≥ 0.97) duplicates. Dropped 7,425 rows (5.3%), keeping the first. Causes: the camel-ai generator repeating prompts. Near-duplicates (0.93–0.97) were kept and grouped so they can't leak across splits. |
| **3. Missing values** | `03_missing_values.ipynb` | Explicit NaN plus hidden missing values (generator refusals, "questions" that aren't questions). Deleted 154 rows (< 5% rule). Compared topic-imputation techniques: KNN on embeddings 93.7% vs mode 3.9%. CS topics filled with KMeans pseudo-topics. |
| **4. Outliers** | `04_outliers.ipynb` | Z-score, IQR and Isolation Forest per subject on log1p meta-features. Removed 24 inspected broken answers and capped features at the IQR fences. Remaining outliers: 0.04% (Z-score) / 0.00% (IQR). |
| **5. Visualisations** | `05_visualisations.ipynb` | 9 groups: balance, KDE, top terms, correlation heatmap, pairplot, problems heatmap + duplicate flags, funnel, t-SNE, style-leakage check. A style-only classifier gets CS F1 0.86 → leakage confirmed. |
| **5b. Cleaning + split** | `05b_text_cleaning_split.ipynb` | Removed source fingerprints (HTML, quotes, generator preambles, markdown, LaTeX). Classifier input capped at 32 words (style-only CS F1 0.86 → 0.56, content F1 0.978). Group-aware stratified 70/15/15 split: test↔train near-duplicate leakage 0.00% (vs 19.2% for a random split). |
| **6. Imbalance** | `06_imbalance.ipynb` | 2.45 : 1 (moderate). Compared none / class weights / undersampling / oversampling / SMOTE / ADASYN on the train split. Paired bootstrap: **SMOTE** is the only strategy with a significant weakest-class gain (physics recall +1.7 pts) and no significant macro-F1 loss. |
| **7. Over/underfitting** | `07_fit_diagnostics.ipynb` | Six candidates compared with five group-aware folds. Training-fold SMOTE applied to dense candidates. TF-IDF Linear SVM selected at 0.9791 mean macro-F1. The final learning-curve gap was 0.0166. |
| **8. Metrics** | `08_evaluation.ipynb` | Frozen SVM and Naive Bayes assessed on 19,861 held-out examples. Reports include per-subject errors, confusion matrix, ROC curves, and the independent style check. |

## 5. Models

| Role | Baseline | Selected implementation |
|---|---|---|
| Subject classifier | Dummy majority and TF-IDF Multinomial Naive Bayes | TF-IDF Linear SVM on the cleaned 32-word input |
| Retriever | TF-IDF cosine | Exact cosine search over `all-MiniLM-L6-v2` training embeddings |
| Generator | Return top retrieved answer | Local Ollama Llama 3.1 8B with a verified supporting quote and explicit abstention |

## 6. Repo layout

```
data/{raw,interim,processed}/   # gitignored; rebuilt by the loader + notebooks
notebooks/01..08_*.ipynb        # one notebook per required step (+ 05b cleaning/split)
src/chatbot_college/
    config.py    paths, seed, decisions (MAX_QUESTION_WORDS, IMBALANCE_STRATEGY)
    data/        load.py, duplicates.py, missing.py, outliers.py, clean.py, split.py
    features/    text_stats.py, embeddings.py, similarity.py
    models/      imbalance.py, classifier.py, retriever.py, generator.py
    bot.py       end-to-end answer(question, subject=None) pipeline
app/streamlit_app.py            # local student interface
models/          # saved models, gitignored
reports/figures/ # plots for the presentation
tests/
```

Rebuild the data: `uv run python -m chatbot_college.data.load`, then run notebooks 01 → 06 in order.

## 7. Timeline and status

| Week | Deliverables | Status |
|---|---|---|
| **0** | Plan, uv environment, repo, `.gitignore` | ✅ done |
| **1** | Datasets, loader + unified schema, steps 1–3 | ✅ done |
| **2** | Steps 4–6, cleaning pipeline, group-aware split | ✅ done |
| **3** | Subject classifier, Steps 7–8, retrieval benchmark, local answering system | ✅ done |
| **4** | Streamlit app, smoke test, reproducible README, report, slide-ready content, and verified demo recording | ✅ done |

**Open items**
- Collect a larger student-authored benchmark and prioritize short Physics and Mathematics questions. The current set contains 20 independently phrased assistant-authored questions per subject.
- Assign team members to roles A and B.

**Team of 2:**
- **Member A:** data, EDA, steps 1–6, cleaning pipeline, splits, and the presentation figures.
- **Member B:** classifier, retriever, generator, steps 7–8, `bot.py` and the Streamlit UI.

## 8. Decisions log

| Date | Decision | Why |
|---|---|---|
| 2026-11-30 | Subjects: Physics, Chemistry, Biology, Math, CS | Course scope; a CS dataset was found |
| 2026-11-30 | camel-ai ×4 + cs.stackexchange | camel has no CS; the SE dump has no college-level math |
| 2026-11-30 | Answering = retrieval + local flan-t5-base RAG (no API) | Offline, free, grounded answers |
| 2026-11-30 | Final classifier = MiniLM embeddings + LogReg/MLP; baseline TF-IDF + NB | Strong and fast on a Mac; SMOTE and learning curves fit naturally |
| 2026-11-30 | Near-dup threshold: drop ≥ 0.97, group ≥ 0.93 | ≥ 0.97 = rewording; 0.93–0.97 = same template, different numbers |
| 2026-11-30 | No FAISS; torch exact search | libomp clash crashes the process |
| 2026-11-30 | Classifier input = cleaned question, first 32 words | Cuts style leakage by about a third for −0.4 pt content F1 |
| 2026-11-30 | Split groups rebuilt on cleaned embeddings | First split leaked 7.4% near-dups into test; now 0.00% |
| 2026-11-30 | Imbalance strategy = SMOTE (train only) | Only significant weakest-class gain with no significant macro-F1 loss |
