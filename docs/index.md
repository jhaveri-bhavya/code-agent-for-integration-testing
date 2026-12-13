# Code Agent

A coding agent that can be used in software integration testing. LISA AI is Hochschule Hof's (University of Applied Sciences Hof) coding model. 


Currently it has the following tools:

1. **`search_docs`** looks up relevant chunks in Milvus.
2. **`run_python`** writes a Python file into `./workspace` and runs it in a throw-away Docker container with no network, then reads the output.

The LLM decides which tool to call. The loop stops when the model answers without calling a tool.
The UI shows **starter prompts** on an empty chat and **suggested next steps** after each answer.

## Architecture

```
Streamlit UI ──> LangGraph agent ──> LISA LLM (OpenAI-compatible)
                      │
                      ├── search_docs ──> Milvus (Docker) <── ingest.py (PDFs via Docling + HF datasets → embeddings)
                      └── run_python  ──> python:3.12-slim container (Docker), ./workspace mounted
```

**Stack:** uv · Docling · langchain-text-splitters · Milvus (`langchain-milvus`) · sentence-transformers embeddings (`langchain-huggingface`) · LangGraph · `langchain-openai` (for LISA) · `datasets` (Hugging Face) · Streamlit · docker-py · Zensical (docs).

See [Setup](setup.md) to run it and the [API reference](reference.md) for the modules.
