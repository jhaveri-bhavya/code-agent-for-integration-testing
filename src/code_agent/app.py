"""Streamlit chat UI. Run: `uv run streamlit run src/code_agent/app.py`."""

import streamlit as st
from langchain_core.messages import HumanMessage
from langgraph.errors import GraphRecursionError

from code_agent.agent import graph
from code_agent.config import WORKSPACE

st.set_page_config(page_title="Code Agent")
st.title("Code Agent")
st.session_state.setdefault("messages", [])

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

if prompt := st.chat_input("Ask about your documents or ask for code…"):
    st.session_state.messages.append(HumanMessage(prompt))
    try:
        with st.spinner("Thinking…"):
            result = graph.invoke({"messages": st.session_state.messages}, config={"recursion_limit": 12})
        st.session_state.messages = result["messages"]
    except GraphRecursionError:
        st.session_state.messages.pop()  # keep history to completed turns only
        st.error("Stopped after too many steps.")
        st.stop()
    st.rerun()
