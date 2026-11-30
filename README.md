# College Study Desk

A local Streamlit tutor for Physics, Chemistry, Biology, Mathematics, and Computer Science. It routes each question to a subject, retrieves evidence from archived college Q&A, and uses Ollama to write a reply when the evidence supports one. Students can inspect the source record and override the detected subject.

## Open the app

From the repository root, install Python 3.12 and [uv](https://docs.astral.sh/uv/). Restore the environment with `uv sync --locked`. The training pipeline creates the large files in `data/` and `models/` locally. On a fresh clone, complete the rebuild below before launching.

```sh
uv run streamlit run app/streamlit_app.py
```

Open the local URL printed by Streamlit. On this Mac, the prepared environment can also launch with `./.venv/bin/streamlit run app/streamlit_app.py`. To ask one question from the terminal or run the checks:

```sh
uv run chatbot-college "Why does binary search require sorted input?"
uv run pytest -q
uv run python scripts/smoke.py
```

The default generator connects to Ollama at `http://127.0.0.1:11434` and uses `llama3.1:8b`. On the project Mac this model is already installed. Start Ollama if necessary. On another machine, select an installed model with `COLLEGE_OLLAMA_MODEL` or explicitly choose `COLLEGE_BACKEND=retrieval`. `COLLEGE_OLLAMA_URL` changes the local endpoint. When generation is unavailable, an eligible retrieved record is labeled with its original question. Insufficient evidence produces an abstention.

## Rebuild and evaluate

Use the repository root for these commands. The first run downloads the pinned archives and MiniLM weights. Keep the same lockfile and model revision when reproducing results. After the first online setup, set `HF_HUB_OFFLINE=1` to use the cached artifacts.

```sh
uv sync --locked
uv run python scripts/rebuild.py
uv run python scripts/train.py
uv run python scripts/check_selection.py
uv run python scripts/execute_notebook.py notebooks/07_fit_diagnostics.ipynb
uv run python scripts/evaluate.py
uv run python scripts/execute_notebook.py notebooks/08_evaluation.ipynb
uv run python -m chatbot_college.models.retriever
uv run python scripts/retrieval_eval.py development
uv run python scripts/retrieval_eval.py final
uv run pytest -q
uv run python scripts/smoke.py
```

The rebuild uses the original notebooks in order and writes executed copies and regenerated figures to `.cache/rebuild/`. After a failure, `scripts/rebuild.py --from-step 05b` resumes from that notebook when its preceding artifacts are intact. The new notebooks visualize saved experiments. `scripts/evaluate.py --report-only` regenerates the classification report from the saved predictions.

Rebuilding the evidence judgments uses the local Ollama model, even if the student app is configured to return retrieved text. The independent question set is versioned in `evaluation/`. Development queries determine the retriever and acceptance threshold. Final queries evaluate the frozen configuration. The checkpoints contain source references and supporting quotes, and record the model-assisted judgment method. A new benchmark or changed index requires fresh judgments.

## Architecture

```mermaid
flowchart TD
    Q[Student question] --> C[Shared text cleaner]
    C --> T[First 32 words]
    T --> S[Frozen subject classifier]
    S --> R[Selected subject]
    O[Student subject override] --> R
    C --> F[Full cleaned question]
    F --> H[Search training Q&A]
    R --> H
    H --> E{Sufficient evidence?}
    E -->|No| A[Explain insufficient evidence]
    E -->|Yes| G[Local Ollama generator]
    G --> V[Verify cited passage]
    V --> D[Answer and source record]
    V -->|Unsupported| A
    G -->|Unavailable| X[Display the retrieved source answer]
```

## Data and attribution

The four CAMEL datasets contain synthetic academic Q&A. Their dataset cards identify CC BY-NC 4.0. The Computer Science archive contains Stack Exchange title/body and best-voted answer pairs. Its Hugging Face card identifies CC BY-NC-SA 4.0. Each displayed source includes the dataset and the original archive record identifier. For Stack Exchange this identifier is a line number in the pinned archive. The archive omits original thread IDs and author names.

- CAMEL-AI datasets for [Physics](https://huggingface.co/datasets/camel-ai/physics), [Chemistry](https://huggingface.co/datasets/camel-ai/chemistry), [Biology](https://huggingface.co/datasets/camel-ai/biology), and [Math](https://huggingface.co/datasets/camel-ai/math).
- Computer Science community contributions, distributed in the [Stack Exchange Q&A dataset](https://huggingface.co/datasets/flax-sentence-embeddings/stackexchange_titlebody_best_voted_answer_jsonl).
- The semantic encoder is [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). Generation on the project Mac uses [Llama 3.1 via Ollama](https://ollama.com/library/llama3.1).

[Project progress](PLAN.md) · [Project report](reports/project_report.md) · [Classification report](reports/final_evaluation.md) · [Evaluation protocol](evaluation/README.md) · [Demo recording](reports/demo.mp4)
