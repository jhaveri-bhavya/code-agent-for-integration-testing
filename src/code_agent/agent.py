"""LangGraph agent that answers with two tools: `search_docs` and `run_python`."""

import sys

import mlflow
from langchain_core.messages import SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.errors import GraphRecursionError
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from code_agent import (  # module imports avoid the run_python name clash
    sandbox,
    vectorstore,
)
from code_agent.config import LISA_API_KEY, LISA_BASE_URL, LISA_MODEL

mlflow.set_experiment("code-agent")
mlflow.langchain.autolog()  # every graph.invoke becomes a trace; view with `uv run mlflow ui`

# Qwen3-Coder's recommended sampling; greedy decoding makes it repeat itself.
llm = ChatOpenAI(base_url=LISA_BASE_URL, api_key=LISA_API_KEY, model=LISA_MODEL,
                 temperature=0.7, top_p=0.8)


@tool
def search_docs(query: str) -> str:
    """Search the knowledge base (PDFs, HumanEval, MBPP, Wikipedia passages). Returns chunks with source and ref."""
    return "\n\n".join(f"[{d.metadata['source']} {d.metadata['ref']}]\n{d.page_content}"
                       for d in vectorstore.search(query))


@tool
def run_python(code: str, filename: str = "main.py") -> str:
    """Write a Python file to the workspace, run it in a sandbox (no internet), return stdout/stderr."""
    return sandbox.run_python(code, filename)


TOOLS = [search_docs, run_python]
SYSTEM = ("You answer using the documents. Use search_docs for facts. "
          "Use run_python when code or computation is needed. Cite sources.")


def agent_node(state: MessagesState) -> dict:
    """Call the LLM with the tools bound and append its reply.

    Args:
        state: The conversation so far.

    Returns:
        A state update with the model's new message.
    """
    return {"messages": [llm.bind_tools(TOOLS).invoke([SystemMessage(SYSTEM)] + state["messages"])]}


def suggest_next(messages: list) -> list[str]:
    """Ask the LLM for 3 short follow-up prompts, one per line. Returns [] on any error.

    Args:
        messages: The conversation, as returned by `graph.invoke(...)["messages"]`.

    Returns:
        Up to 3 follow-up prompts the user could send next.
    """
    try:
        question = next(m.content for m in reversed(messages) if m.type == "human")
        answer = next(m.content for m in reversed(messages) if m.type == "ai" and m.content)
        reply = llm.invoke(f"Question: {question}\n\nAnswer: {answer}\n\n"
                           "Write 3 short follow-up prompts the user could send next, "
                           "one per line, no numbering.").content
        lines = [ln.strip().lstrip("-*• ").strip() for ln in reply.splitlines()]
        return [ln for ln in lines if ln][:3]
    except Exception:
        return []


g = StateGraph(MessagesState)
g.add_node("agent", agent_node)
g.add_node("tools", ToolNode(TOOLS, handle_tool_errors=True))  # model sees the error text instead of the turn crashing
g.add_edge(START, "agent")
g.add_conditional_edges("agent", tools_condition)  # goes to tools or END
g.add_edge("tools", "agent")
graph = g.compile()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # model replies can contain emoji; Windows consoles default to cp1252
    question = " ".join(sys.argv[1:]) or "Find HumanEval/0 in the docs and run its solution against its tests with Python."
    try:
        result = graph.invoke({"messages": [("user", question)]}, config={"recursion_limit": 12})
    except GraphRecursionError:
        sys.exit("stopped after too many steps")
    for m in result["messages"]:
        print(f"--- {m.type}")
        for tc in getattr(m, "tool_calls", []):
            print(f"tool_call: {tc['name']}({tc['args']})")
        print(str(m.content)[:1000])
