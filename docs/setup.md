# Setup

## Prerequisites

- [uv](https://docs.astral.sh/uv/)
- Docker Desktop, running (`docker ps` works)
- A LISA API key

## 1. Configure

Copy `.env.example` to `.env` and fill in `LISA_API_KEY`. `.env` is git-ignored; never commit it.

| Variable | Default |
|---|---|
| `LISA_BASE_URL` | `https://chat-1.ki-awz.iisys.de/api` |
| `LISA_API_KEY` | (required) |
| `LISA_MODEL` | `lisa-code-101` |
| `MILVUS_URI` | `http://localhost:19530` |
| `COLLECTION` | `docs` |
| `EMBED_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` |

A variable already set in your shell wins over `.env`.

## 2. Start Milvus

```
docker compose up -d
```

The ports are bound to `127.0.0.1` only.

## 3. Ingest

Put your PDFs in `data/pdfs/`, then:

```
uv run python -m code_agent.ingest data/pdfs
```

This rebuilds the collection from the PDFs plus HumanEval, MBPP and mini-Wikipedia. Run it again only when PDFs or datasets change.

## 4. Run

```
uv run streamlit run src/code_agent/app.py
```

## Docs

```
uv run zensical serve
```
