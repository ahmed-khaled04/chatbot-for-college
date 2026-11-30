"""Student-facing interface. Start with streamlit run app/streamlit_app.py."""

import streamlit as st
from chatbot_college.bot import CollegeBot

LABELS = {
    "physics": "Physics",
    "chemistry": "Chemistry",
    "biology": "Biology",
    "math": "Mathematics",
    "cs": "Computer Science",
}
MODES = {
    "generated": "Generated from evidence",
    "retrieved": "Retrieved source answer",
    "insufficient": "Insufficient evidence",
}
EXAMPLES = {
    "physics": "What changes in a light wave as it enters glass from air?",
    "chemistry": "How does a buffer resist a small addition of acid?",
    "biology": "Which organelle performs most aerobic ATP production in a typical animal cell?",
    "math": "What is the probability of rolling an even number on one fair six-sided die?",
    "cs": "Why does binary search require sorted input?",
}
st.set_page_config(page_title="College Study Desk", page_icon="📚", layout="centered")


@st.cache_resource(show_spinner=False)
def load_bot():
    return CollegeBot()


def render(reply):
    st.caption(f"{LABELS[reply['subject']]} · {MODES[reply['mode']]}")
    if reply["detected_subject"] != reply["subject"]:
        st.caption(f"Automatically detected {LABELS[reply['detected_subject']]}.")
    if reply.get("notice"):
        st.info(reply["notice"])
    for source in reply["sources"]:
        if reply["mode"] == "retrieved":
            st.markdown("**Source question**")
            st.write(source["question"])
    st.markdown(reply["answer"])
    for s in reply["sources"]:
        with st.expander(f"View evidence · {s['source']} · {s['id']}"):
            st.markdown("**Question in the dataset**")
            st.write(s["question"])
            if s.get("quote"):
                st.markdown("**Supporting passage**")
                st.write(s["quote"])
            st.markdown("**Source answer**")
            st.write(s["answer"])
            repo = (
                "flax-sentence-embeddings/stackexchange_titlebody_best_voted_answer_jsonl"
                if s["source"] == "stackexchange/cs"
                else s["source"]
            )
            st.link_button(
                "Open dataset card", "https://huggingface.co/datasets/" + repo
            )


def main():
    st.title("College Study Desk")
    st.write("Ask a course question and check the evidence behind the answer.")
    if "history" not in st.session_state:
        st.session_state.history = []
    with st.sidebar:
        st.header("Study settings")
        subject = st.selectbox(
            "Subject",
            ["auto", *LABELS],
            format_func=lambda s: LABELS.get(s, "Detect automatically"),
        )
        if st.button("Clear conversation", disabled=not st.session_state.history):
            st.session_state.history = []
            st.rerun()
    for item in st.session_state.history:
        with st.chat_message(item["role"]):
            if item["role"] == "user":
                st.write(item["question"])
            else:
                render(item["reply"])
    example = None
    if not st.session_state.history:
        st.subheader("Try a question", anchor=False)
        for key in ["physics", "biology", "cs"] if subject == "auto" else [subject]:
            if st.button(EXAMPLES[key], key="example_" + key):
                example = EXAMPLES[key]
    question = st.chat_input("Ask about a college subject", max_chars=2500) or example
    if question:
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            try:
                with st.spinner("Finding evidence and preparing your answer…"):
                    reply = load_bot().answer(
                        question, None if subject == "auto" else subject
                    )
            except FileNotFoundError:
                st.error(
                    "The study models are missing. Run the data, training and retrieval setup commands in the README, then try again."
                )
                return
            except (ValueError, OSError, RuntimeError) as exc:
                st.error(f"Could not answer this question. {exc}")
                return
            render(reply)
        st.session_state.history.extend(
            [
                {"role": "user", "question": question},
                {"role": "assistant", "reply": reply},
            ]
        )
        st.rerun()


if __name__ == "__main__":
    main()
