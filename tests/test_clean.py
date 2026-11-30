from chatbot_college.data.clean import clean_answer, clean_question, truncate_words


def test_html_entities_and_tags():
    assert clean_question("Is a &gt; b &amp;&amp; <b>c</b>?") == "Is a > b && c ?"
    assert clean_question("x &amp;gt; y") == "x > y"  # double-encoded


def test_generator_preamble_prefix_and_quotes():
    q = "Sure, here's a question for a math student to solve:\n\nWhat is 2+2?"
    assert clean_question(q) == "What is 2+2?"
    assert clean_question('"How does X affect Y?"') == "How does X affect Y?"
    assert clean_question("Question: What is DNA?") == "What is DNA?"
    # a real question that merely starts with "Here" must survive
    assert clean_question("Here the graph G is planar. Is it 4-colourable?").startswith(
        "Here the graph"
    )


def test_markdown_and_latex():
    assert clean_question("**Find** $\\frac{a}{b}$ for $x \\in \\mathbb{R}$") == (
        "Find (a)/(b) for x in R"
    )
    assert clean_question("$O(n \\log n)$ and $a \\le b$") == "O(n log n) and a <= b"


def test_truncate_words():
    assert truncate_words("a b c d", 2) == "a b"
    assert truncate_words("a b", None) == "a b"


def test_clean_answer_soft_refusal_keeps_content_and_markdown():
    a = "As an AI language model, I cannot plot graphs. However, I can guide you.\n\n**Step 1**: x"
    out = clean_answer(a, strip_refusal=True)
    assert out == "I can guide you.\n\n**Step 1**: x"
    assert clean_answer("ok &lt;3", strip_refusal=False) == "ok <3"


def test_escaped_latex_chars():
    out = clean_question(r"$L = \{ w \in \{0,1\}^* \mid \#a(w) = 2 \}$")
    assert "\\" not in out and out == "L = w in 0,1^* mid #a(w) = 2"
