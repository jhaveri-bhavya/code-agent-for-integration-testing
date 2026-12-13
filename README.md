# Code Agent

A coding agent that can be used in software integration testing.  

 The agent is built with LangGraph and an OpenAI-compatible LLM (LISA), which is Hochschule Hof's (University of Applied Sciences Hof) coding model. For now, the agent has two tools. `search_docs` retrieves chunks from Milvus. `run_python` writes code into `./workspace` and runs it in a throw-away Docker container with no network. The Streamlit UI shows starter prompts on an empty chat and suggested next steps after each answer, and MLflow records every agent run as a trace.

## Quickstart

Requires [uv](https://docs.astral.sh/uv/), Docker Desktop and a LISA API key. Copy `.env.example` to `.env`, set `LISA_API_KEY`, and put your PDFs in `data/pdfs/`. Then:

```
uv sync
docker compose up -d
uv run python -m code_agent.ingest data/pdfs
uv run streamlit run src/code_agent/app.py
uv run mlflow ui
```

The last command is optional; it shows the agent traces at http://127.0.0.1:5000.

## Docs

[Documentation](https://jhaveri-bhavya.github.io/code-agent-for-integration-testing/): architecture, setup and API reference. To read the docs locally, run `uv run zensical serve`.

## v2 ideas

- More tools (e.g. file reading, web search, test runners)
- Conversation memory (LangGraph checkpointer)
- A judge LLM to check answers
- Evaluations on HumanEval/MBPP
- Open WebUI / Open Terminal as the front end

## Data sources and licenses

The knowledge base includes these openly licensed datasets from the Hugging Face Hub (downloaded at ingest time, not stored in this repo):

| Dataset | License | Use |
|---|---|---|
| [openai/openai_humaneval](https://huggingface.co/datasets/openai/openai_humaneval) (HumanEval, Chen et al., 2021) | MIT | Code problems with solutions and tests |
| [google-research-datasets/mbpp](https://huggingface.co/datasets/google-research-datasets/mbpp), `sanitized` config (MBPP, Austin et al., 2021) | CC BY 4.0 | Python problems with solutions and tests |
| [rag-datasets/rag-mini-wikipedia](https://huggingface.co/datasets/rag-datasets/rag-mini-wikipedia), `text-corpus` config | CC BY 3.0 | Wikipedia passages for general Q&A.
