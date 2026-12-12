"""Load PDFs and open Hugging Face datasets into Milvus. Run: `uv run python -m code_agent.ingest data/pdfs`."""

import sys
from collections import Counter
from pathlib import Path

from datasets import load_dataset

from docling.document_converter import DocumentConverter
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from code_agent.vectorstore import get_vectorstore


def load_pdfs(folder: str | Path) -> list[Document]:
    """Convert every PDF in a folder to Markdown and split it into chunks.

    Args:
        folder: Folder that holds the PDF files.

    Returns:
        Chunks with metadata `source`, `kind` ("pdf") and `ref`, all strings.
    """
    converter = DocumentConverter()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    docs = []
    for path in sorted(Path(folder).glob("*.pdf")):
        md = converter.convert(path).document.export_to_markdown()
        meta = {"source": path.name, "kind": "pdf", "ref": path.name}
        docs += splitter.create_documents([md], metadatas=[meta])
    return docs


def load_hf_datasets() -> list[Document]:
    """Load HumanEval, MBPP (sanitized) and mini-Wikipedia passages, one document per row.

    Returns:
        Documents with metadata `source`, `kind` ("code" or "qa") and `ref`, all strings.
    """
    docs = []
    for r in load_dataset("openai/openai_humaneval", split="test"):
        text = "\n\n".join([r["prompt"], r["canonical_solution"], r["test"]])
        docs.append(Document(text, metadata={"source": "humaneval", "kind": "code", "ref": r["task_id"]}))
    for r in load_dataset("google-research-datasets/mbpp", "sanitized", split="test"):
        text = "\n\n".join([r["prompt"], r["code"], "\n".join(r["test_list"])])
        docs.append(Document(text, metadata={"source": "mbpp", "kind": "code", "ref": str(r["task_id"])}))
    for r in load_dataset("rag-datasets/rag-mini-wikipedia", "text-corpus", split="passages"):
        docs.append(Document(r["passage"], metadata={"source": "wiki", "kind": "qa", "ref": str(r["id"])}))
    return docs


def main() -> None:
    """Rebuild the collection from the PDFs in the folder given on the command line plus the HF datasets."""
    docs = load_pdfs(sys.argv[1] if len(sys.argv) > 1 else "data/pdfs") + load_hf_datasets()
    if not docs:
        sys.exit("No documents found; nothing ingested.")
    get_vectorstore(drop_old=True).add_documents(docs)
    counts = Counter("pdf" if d.metadata["kind"] == "pdf" else d.metadata["source"] for d in docs)
    print(", ".join(f"{k}={v}" for k, v in counts.items()))


if __name__ == "__main__":
    main()
