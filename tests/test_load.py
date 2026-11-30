import gzip
import json
import zipfile

import pandas as pd

from chatbot_college.data.load import parse_camel_zip, parse_stackexchange_jsonl


def test_parse_camel_zip_handles_topic_typo(tmp_path):
    path = tmp_path / "physics.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(
            "001_002_003.json",
            json.dumps(
                {
                    "topic;": "Optics",
                    "sub_topic": "Lenses",
                    "message_1": "Q?",
                    "message_2": "A.",
                }
            ),
        )
        zf.writestr("README.txt", "ignored")
    df = parse_camel_zip(path, "physics")
    assert len(df) == 1
    row = df.iloc[0]
    assert (row.question, row.answer, row.topic, row.sub_topic) == (
        "Q?",
        "A.",
        "Optics",
        "Lenses",
    )
    assert row.source == "camel-ai/physics" and row.source_id == "001_002_003"


def test_parse_stackexchange_jsonl(tmp_path):
    path = tmp_path / "cs.jsonl.gz"
    with gzip.open(path, "wt") as f:
        f.write(json.dumps(["What is a TM?", "A machine."]) + "\n")
        f.write(json.dumps(["Only a question"]) + "\n")  # malformed -> answer None
    df = parse_stackexchange_jsonl(path)
    assert list(df.question) == ["What is a TM?", "Only a question"]
    assert df.answer.iloc[0] == "A machine." and pd.isna(df.answer.iloc[1])
    assert df.topic.isna().all() and (df.subject == "cs").all()
