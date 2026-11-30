# College Subjects Chatbot

AMIT Data Science & AI Diploma graduation project: a chatbot that answers questions on college subjects. It classifies each question into a subject, then retrieves an answer from a semantic index. See [PLAN.md](PLAN.md) for the plan, progress and decisions.

## Setup

```bash
uv sync                 # creates .venv with Python 3.12 and installs dependencies
uv run jupyter lab      # notebooks
uv run streamlit run app/streamlit_app.py   # chat UI (week 4)
```
