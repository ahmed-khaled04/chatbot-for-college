# Initial technical assessment

The starting commit is `e687a6a`. The seven executed notebooks cover AMIT Steps 1–6, including the extra cleaning and split notebook. Their code, historical findings, and figures are retained. The fresh clone contains no raw data, processed data, model, retrieval index, evaluation notebook, or runnable chat interface.

The historical notebooks report 140,010 raw and 132,407 cleaned pairs. The expected split is 92,685 training, 19,861 validation, and 19,861 test rows. A score from the Step 6 validation experiment measures subject routing. It cannot establish answer quality.

Two existing design choices affect later results. Step 5b chose the 32-word cap on the full collection before splitting and fitted a TF-IDF vocabulary before its exploratory cross-validation. Later experiments must fit their own vocabulary inside each training fold. Computer Science also comes from a different source than the other subjects. Independent, consistently worded questions provide a second generalization check.

The earlier cache identified embeddings by row count. Reproducible training requires the exact text sequence, model revision, and array digest. Source IDs identify individual records within a dataset. Stack Exchange IDs here are archive line numbers, not thread IDs.

The checked-in plan calls for a local generator. The approved download budget favors the already installed Ollama Llama 3.1 8B over an additional FLAN-T5 download. Runtime mode and evidence are exposed in the student interface.

