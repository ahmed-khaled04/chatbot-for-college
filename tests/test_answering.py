import pytest
from chatbot_college.models import generator
from chatbot_college.bot import CollegeBot

HIT = {
    "source": "fixture",
    "id": "1",
    "question": "What does a queue do?",
    "subject": "cs",
    "answer": "The first item inserted is the first item removed.",
    "score": 0.8,
}


def test_generator_requires_cited_passage(monkeypatch):
    monkeypatch.setattr(
        generator,
        "local_json",
        lambda *a: dict(answer="FIFO.", source=1, quote="first item inserted"),
    )
    result = generator.generate("How does a queue work?", [HIT], "ollama")
    assert result["mode"] == "generated" and result["sources"][0]["id"] == "1"
    monkeypatch.setattr(
        generator,
        "local_json",
        lambda *a: dict(answer="FIFO.", source=1, quote="unsourced claim"),
    )
    assert generator.generate("Queue?", [HIT], "ollama")["mode"] == "insufficient"


def test_generator_down_and_incompatible_arithmetic(monkeypatch):
    def down(*args):
        raise ConnectionError("offline")

    monkeypatch.setattr(generator, "local_json", down)
    assert generator.generate("Queue?", [HIT], "ollama")["mode"] == "retrieved"
    assert (
        generator.generate(
            "A 12 kg body?", [dict(HIT, question="A 3 kg body?")], "ollama"
        )["mode"]
        == "insufficient"
    )
    assert generator.generate("Empty?", [], "retrieval")["sources"] == []


def test_power_and_units_match_the_student_problem():
    assert generator.incompatible_numbers(
        "Can you find the derivative of x squared?",
        "Find the derivative of 7x^2.",
    )
    assert not generator.incompatible_numbers(
        "Find the derivative of x squared.", "Differentiate x^2."
    )
    assert generator.incompatible_numbers(
        "Find the hypotenuse for legs 8 and 15.",
        "Find the hypotenuse for legs 8 cm and 15 cm.",
    )


def test_bot_override_threshold_and_blank():
    class Classifier:
        def predict(self, questions):
            return ["physics"]

    class Search:
        def search(self, q, subject, method, k):
            assert subject == "cs"
            return [HIT]

    bot = CollegeBot.__new__(CollegeBot)
    bot.classifier = Classifier()
    bot.retriever = Search()
    bot.method = "tfidf"
    bot.threshold = 0.85
    bot.backend = "retrieval"
    r = bot.answer("Queue?", "cs")
    assert (r["detected_subject"], r["subject"], r["mode"]) == (
        "physics",
        "cs",
        "insufficient",
    )
    with pytest.raises(ValueError):
        bot.answer("   ")
