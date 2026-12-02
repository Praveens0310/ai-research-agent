"""AI Research Agent — Streamlit UI.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import os

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from research_agent import run_research  # noqa: E402

st.set_page_config(page_title="AI Research Agent", page_icon="🔍", layout="wide")
st.title("🔍 AI Research Agent")
st.write(
    "Enter a topic and the agent searches the web, reads the top sources, "
    "and synthesises a structured research report — with citations."
)

with st.sidebar:
    st.header("Settings")
    depth = st.selectbox("Research depth", ["quick", "deep"],
                         help="quick: 3 queries, 3 pages. deep: 5 queries, 6 pages.")
    llm_on = bool(os.getenv("OPENAI_API_KEY"))
    st.info("🧠 LLM synthesis: **ON**" if llm_on else
            "🧠 LLM synthesis: **OFF** — extractive mode (no API key needed)")
    st.caption("Set OPENAI_API_KEY in .env to enable LLM synthesis.")

topic = st.text_input("Research topic",
                      placeholder="e.g. AI agents in data analytics 2026")

if st.button("Run research", type="primary", disabled=not topic.strip()):
    status = st.status("Researching…", expanded=True)
    logs: list[str] = []

    def log(msg: str) -> None:
        logs.append(msg)
        status.write(msg)

    report = run_research(topic.strip(), depth, progress=log)
    status.update(label="Done ✅", state="complete", expanded=False)

    st.subheader("Overview")
    st.write(report.overview)

    st.subheader("Key Findings")
    for finding in report.key_findings:
        st.markdown(f"- {finding}")

    st.subheader("Sources")
    for i, src in enumerate(report.sources, 1):
        st.markdown(f"{i}. [{src.title}]({src.url})")
        if src.snippet:
            st.caption(src.snippet)

    st.subheader("Open Questions")
    for q in report.open_questions:
        st.markdown(f"- {q}")

    st.download_button(
        "⬇️ Download report as Markdown",
        data=report.to_markdown(),
        file_name="research-report.md",
        mime="text/markdown",
    )
    st.caption(f"Generated {report.generated_at} · {len(report.sources)} sources · mode: {report.mode}")
