"""Load PDFs into Milvus. Run: `uv run python -m code_agent.ingest data/pdfs`."""

import sys
from pathlib import Path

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


def main() -> None:
    """Rebuild the collection from the PDFs in the folder given on the command line."""
    docs = load_pdfs(sys.argv[1] if len(sys.argv) > 1 else "data/pdfs")
    if not docs:
        sys.exit("No PDF chunks found; nothing ingested.")
    get_vectorstore(drop_old=True).add_documents(docs)
    print(f"Ingested {len(docs)} chunks.")


if __name__ == "__main__":
    main()
