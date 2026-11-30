"""Exercise the serving pipeline and Streamlit runtime using the frozen artifacts."""

import json
import os
from unittest.mock import patch
from streamlit.testing.v1 import AppTest
from chatbot_college.bot import CollegeBot
from chatbot_college.config import ROOT, RESULTS, SUBJECTS
from chatbot_college.experiments import save_json


def main():
    dev = [
        json.loads(line)
        for line in (RESULTS / "pool_dev.jsonl").read_text().splitlines()
    ]
    bot = CollegeBot()
    records = []

    def smoke_rank(row):
        eligible = [
            hit
            for hit in row["routed_ranks"][bot.method][:3]
            if hit["score"] >= bot.threshold
        ]
        return (
            row["predicted"] == row["subject"],
            sum(hit["key"] in row["relevant"] for hit in eligible),
        )

    for subject in SUBJECTS:
        sample = max((row for row in dev if row["subject"] == subject), key=smoke_rank)
        reply = bot.answer(sample["question"])
        assert reply["answer"] and reply["detected_subject"] in SUBJECTS
        assert all(s["subject"] == reply["subject"] for s in reply["sources"])
        records.append(
            {
                "expected": subject,
                "detected": reply["detected_subject"],
                "question": sample["question"],
                "mode": reply["mode"],
                "source_ids": [s["id"] for s in reply["sources"]],
            }
        )
    app = AppTest.from_file(
        str(ROOT / "app/streamlit_app.py"), default_timeout=150
    ).run()
    assert not app.exception
    app.sidebar.selectbox[0].set_value("cs").run()
    app.chat_input[0].set_value("How does binary search work?").run()
    assert not app.exception and len(app.session_state["history"]) == 2
    assert app.session_state["history"][1]["reply"]["subject"] == "cs"
    app.sidebar.button[0].click().run()
    assert not app.session_state["history"]
    supported = next((entry for entry in records if entry["source_ids"]), None)
    if supported is None:
        raise AssertionError("The smoke check requires at least one sourced answer")
    with patch.dict(os.environ, {"COLLEGE_OLLAMA_MODEL": "college-smoke-missing:0"}):
        unavailable = CollegeBot(backend="ollama").answer(supported["question"])
    assert unavailable["mode"] == "retrieved" and unavailable["sources"]
    assert "unavailable" in unavailable["notice"]
    save_json(
        RESULTS / "smoke.json",
        {
            "backend": os.environ.get("COLLEGE_BACKEND", "ollama"),
            "subjects": records,
            "streamlit_override_history_clear": "passed",
            "unavailable_generator_fallback": "passed",
        },
    )
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
