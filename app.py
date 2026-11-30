"""Two-tab buyer demo. Offline only: the catalogue, the reader, and the guard.

    streamlit run app.py
"""
from __future__ import annotations

import streamlit as st

from verirag.demo import SCORECARD, ask, example_questions, load_kb, pii_example
from verirag.env.harness import ABSTAIN_ANSWER

st.set_page_config(page_title="Nimbus support check", layout="wide")


@st.cache_resource
def kb():
    return load_kb()


def _show(answer: str) -> str:
    if answer == ABSTAIN_ANSWER:
        return "Refused. This is not in the knowledge base."
    return answer


catalogue = kb()
pii = pii_example()

st.title("Nimbus support check")
st.caption(
    "Offline demo of a telecom catalogue. Questions stay on this machine. "
    "No paid language model is called, so there is no live-model score and no cost per 1,000 questions."
)

ask_tab, score_tab = st.tabs(["Ask a question", "Scorecard"])

with ask_tab:
    st.markdown(
        "The **basic chatbot** reads a single document and quotes a number from it. "
        "The **guarded assistant** looks up each plan and may answer only from those documents. "
        "The assistant here is the scripted checker from the scorecard: it shows the guard working, "
        "and its perfect score means the questions are answerable."
    )
    examples = example_questions(catalogue.world)
    cols = st.columns(len(examples))
    chosen = None
    for col, (label, question) in zip(cols, examples):
        if col.button(label, width="stretch"):
            chosen = question
    typed = st.chat_input("Ask about a plan, a phone, or coverage")
    question = chosen or typed

    if "turns" not in st.session_state:
        st.session_state.turns = []
    if question:
        st.session_state.turns.append(ask(catalogue, question))

    for turn in st.session_state.turns:
        with st.chat_message("user"):
            st.write(turn["question"])
        left, right = st.columns(2)
        with left:
            st.markdown("**Basic document chatbot**")
            st.write(_show(turn["reader"]))
        with right:
            st.markdown("**Guarded assistant**")
            st.write(_show(turn["shown"]))
            st.caption(turn["guard_plain"])
        with st.expander("If the model invents an answer"):
            st.write(f"Invented reply: {turn['invented']}")
            st.write(f"Guard: {_show(turn['invented_shown'])}")
            st.caption(turn["invented_plain"])

with score_tab:
    st.subheader("Published offline run")
    st.markdown(
        f"Seed {SCORECARD['seed']}. {SCORECARD['questions']} questions. "
        "Same numbers as `reports/REPORT.md`. The tool checker’s 100% is the scripted solver, "
        "which shows that every question can be answered from the catalogue."
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Basic chatbot, all questions", "49%")
    c2.metric("Comparison and totals", "0%")
    c3.metric("Same chatbot, right document handed to it", "53%")
    st.markdown(
        "On “which is cheaper?” and “what is the total?” the single-passage reader scores zero. "
        "Search is already finding the documents. Reading one passage cannot compare or add them up."
    )

    st.subheader("Same review, different city")
    st.markdown(
        "The synthetic reviews were written so Ganja and Lankaran were negative more often, "
        "which gave the audit a defect to measure. On identical text with only the city changed, "
        "the model put the chance of a positive label at **60%** for Baku and "
        "**44%** for Ganja and Lankaran."
    )
    st.dataframe(
        [
            {"Fix": "Before", "Unfair flips": "31%", "Accuracy": "85%"},
            {"Fix": "Train on city-swapped copies", "Unfair flips": "6%", "Accuracy": "84%"},
            {"Fix": "Hide the city name", "Unfair flips": "0%", "Accuracy": "84%"},
        ],
        width="stretch",
        hide_index=True,
    )

    st.subheader("Phone numbers and emails")
    st.markdown(
        "Review text is cleaned before the sentiment model is trained. "
        "These reviews are generated for the audit and are not stored as customer records."
    )
    st.code(f"{pii['in']}\n→ {pii['out']}")
