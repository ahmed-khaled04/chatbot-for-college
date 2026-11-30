"""College Subjects Chatbot."""


def main():
    """Ask one question using the locally built artifacts."""
    import argparse
    import json
    from chatbot_college.config import SUBJECTS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", help="A student question")
    parser.add_argument("--subject", choices=SUBJECTS)
    args = parser.parse_args()
    from chatbot_college.bot import answer

    print(json.dumps(answer(args.question, args.subject), ensure_ascii=False, indent=2))
