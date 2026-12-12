"""Embeddings, the Milvus vector store handle, and similarity search."""

import sys
from functools import cache

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_milvus import Milvus

from code_agent.config import COLLECTION, EMBED_MODEL, MILVUS_URI


def get_vectorstore(drop_old: bool = False) -> Milvus:
    """Return the Milvus vector store for the configured collection.

    Args:
        drop_old: Delete the existing collection first (used when re-ingesting).

    Returns:
        A LangChain `Milvus` store using sentence-transformers embeddings.
    """
    emb = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    return Milvus(embedding_function=emb, collection_name=COLLECTION,
                  connection_args={"uri": MILVUS_URI}, auto_id=True, drop_old=drop_old)


_store = cache(get_vectorstore)  # load the embedding model once per process, not per query


def search(query: str, k: int = 4) -> list[Document]:
    """Return the chunks most similar to a query.

    Args:
        query: Natural-language question or keywords.
        k: Number of chunks to return.

    Returns:
        The top-k documents with their `source`, `kind` and `ref` metadata.
    """
    return _store().similarity_search(query, k=k)


if __name__ == "__main__":
    for d in search(" ".join(sys.argv[1:]) or "What is a palindrome?"):
        print(f"[{d.metadata['source']} {d.metadata['ref']}] {d.page_content[:200]!r}\n")
