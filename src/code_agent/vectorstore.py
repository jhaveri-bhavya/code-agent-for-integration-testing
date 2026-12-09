"""Embeddings and the Milvus vector store handle."""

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
