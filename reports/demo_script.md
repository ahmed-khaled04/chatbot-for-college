# College Study Desk demo script

1. Start the app from the repository root with `uv run streamlit run app/streamlit_app.py`. Open the URL printed in the terminal.
2. Show the subject selector and leave it on **Detect automatically**. Explain that the classifier recognizes Physics, Chemistry, Biology, Mathematics, and Computer Science.
3. Ask an in-scope question. Read its detected subject and the label above the answer. Expand the cited record and point out the original question, the supporting passage, and the dataset card.
4. Ask an out-of-scope question. Show the insufficient-evidence response and explain that the assistant depends on archived course material.
5. Switch to a manual subject, then clear the conversation. Explain that automatic routing can miss short or ambiguous questions.
6. Close by showing the classification report and the separate answer evaluation. Present the number of final responses delivered as well as the quality of the answers delivered.

To make a silent screen recording, use Node.js with Playwright, Google Chrome, and FFmpeg. Start the app, then run `node scripts/record_demo.cjs`. The script uses the live site and writes `reports/demo.mp4`. The environment variables `COLLEGE_DEMO_QUESTION`, `COLLEGE_DEMO_ABSTENTION`, and `COLLEGE_DEMO_URL` select the examples and local server.
