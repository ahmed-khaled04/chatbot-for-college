# College Study Desk · slide-ready content

## 1. A local tutor for college subjects

- Ask a question in Physics, Chemistry, Biology, Mathematics, or Computer Science.
- Inspect the original question and supporting passage behind the reply.
- Choose a subject manually when a question spans disciplines.

## 2. Prepare the Q&A collection

- 140,010 raw records from four CAMEL datasets and one Stack Exchange archive.
- 132,407 remaining after duplicate, missing-value, and outlier checks.
- Groups of similar questions stay together across training, validation, and test.
- On the historical cosine check, the grouped split moved test-to-train matches from 19.23% to zero.

[Cleaning funnel](figures/05_funnel.png) and [split by subject](figures/05b_split_stratification.png).

## 3. Train the subject classifier

- Compare majority class, TF-IDF Naive Bayes, TF-IDF SVM, and three MiniLM classifiers.
- Fit TF-IDF inside each training fold. Balance the dense training folds with SMOTE.
- Select by mean macro-F1 over five group-aware folds.
- Check the learning curve and train-to-validation gap.

[Model comparison](figures/07_model_comparison.png) and [learning curve](figures/07_learning_curve.png).

## 4. Evaluate the frozen classifier

- TF-IDF Linear SVM reached **98.26% held-out accuracy** and **0.9791 macro-F1**.
- It routed **32 of 50** independently phrased questions correctly. The forum-style variant fell to **10 of 50**.

- Report held-out accuracy, macro-F1, per-subject metrics, and one-vs-rest ROC-AUC.
- Use the confusion matrix to identify common routing mistakes.
- Use independently phrased questions to check transfer beyond the training corpus.

[Confusion matrix](figures/08_confusion.png) and [evaluation report](final_evaluation.md).

## 5. Search evidence and answer

- Compare TF-IDF and MiniLM retrieval over training records.
- Select thresholds using development questions.
- Generate locally with Ollama and verify the supporting quotation against the cited record.
- Show either a generated answer, a labeled retrieved source answer, or an insufficient-evidence message.

## 6. Demonstrate and discuss limitations

- With the expected subject supplied, MiniLM found evidence in the top five for **54%** of final questions. TF-IDF reached **32%**.
- The release replay answered **21 of 50** course questions. **19** were correct and **17** were fully supported by their sources.
- The automatic route abstained on all five out-of-scope prompts.

- Ask a supported question and expand the cited record.
- Try an out-of-scope question and review the abstention.
- Discuss source-style bias, corpus errors, numerical exercises, and coverage on short questions.
- Present the share of questions answered alongside the quality of the answers delivered.

[Demo script](demo_script.md).
