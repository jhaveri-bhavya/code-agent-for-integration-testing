"""Streamlit chat UI. Run: `uv run streamlit run src/code_agent/app.py`."""

import streamlit as st
from langchain_core.messages import HumanMessage
from langgraph.errors import GraphRecursionError

from code_agent.agent import graph, suggest_next
from code_agent.config import WORKSPACE

st.set_page_config(page_title="Code Agent")
st.title("Code Agent")
st.session_state.setdefault("messages", [])
st.session_state.setdefault("suggestions", [])

STARTERS = [
    "Find the HumanEval problem about checking whether any two numbers are closer than a threshold, then run its solution against its tests.",
    "Search MBPP for a string-manipulation problem, solve it in Python and run the tests.",
    "What do the Wikipedia passages say about Abraham Lincoln?",
    "Summarize the main topics in my PDFs.",
]

with st.sidebar:
    st.header("Workspace")
    files = sorted(p for p in WORKSPACE.glob("*") if p.is_file()) if WORKSPACE.exists() else []
    for p in files:
        st.download_button(p.name, p.read_bytes(), file_name=p.name, key=f"dl-{p.name}")
    if not files:
        st.caption("No files yet.")

results = {m.tool_call_id: m.content for m in st.session_state.messages if m.type == "tool"}
for m in st.session_state.messages:
    if m.type == "human":
        st.chat_message("user").markdown(m.content)
    elif m.type == "ai":
        with st.chat_message("assistant"):
            for tc in m.tool_calls:
                with st.expander(f"Tool: {tc['name']}"):
                    st.json(tc["args"])
                    st.code(results.get(tc["id"], "(no result)"), language="text")
            if m.content:
                st.markdown(m.content)

# Buttons only queue their text; it is sent on the next run, like a typed message.
buttons = STARTERS if not st.session_state.messages else st.session_state.suggestions
for i, text in enumerate(buttons):
    if st.button(text, key=f"btn-{i}"):
        st.session_state.pending = text
        st.rerun()

prompt = st.chat_input("Ask about your documents or ask for code…") or st.session_state.pop("pending", None)
if prompt:
    st.session_state.messages.append(HumanMessage(prompt))
    st.session_state.suggestions = []
    try:
        with st.spinner("Thinking…"):
            result = graph.invoke({"messages": st.session_state.messages}, config={"recursion_limit": 12})
            st.session_state.suggestions = suggest_next(result["messages"])  # once per answer, never while rendering
        st.session_state.messages = result["messages"]
    except GraphRecursionError:
        st.session_state.messages.pop()  # keep history to completed turns only
        st.error("Stopped after too many steps.")
        st.stop()
    st.rerun()
