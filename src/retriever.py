from typing import Optional
"""Vector store retrieval interface."""

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class RetrievedChunk:
    text: str
    source: str
    score: float
    metadata: Optional[dict] = None


class BaseRetriever(ABC):
    """Abstract retriever — implement for your vector store."""

    @abstractmethod
    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        ...


class ChromaRetriever(BaseRetriever):
    """Retriever using ChromaDB (default, easiest setup)."""

    def __init__(
        self,
        collection_name: str = "documents",
        persist_directory: str = "./chroma_db",
        embedding_model: str = "text-embedding-3-small",
        top_k: int = 5,
    ):
        import chromadb
        from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

        self.top_k = top_k
        self.client = chromadb.PersistentClient(path=persist_directory)

        embedding_fn = OpenAIEmbeddingFunction(model_name=embedding_model)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=embedding_fn,
        )

    def retrieve(self, query: str, top_k: Optional[int] = None) -> list[RetrievedChunk]:
        k = top_k or self.top_k
        results = self.collection.query(query_texts=[query], n_results=k)

        chunks = []
        for i in range(len(results["documents"][0])):
            chunks.append(
                RetrievedChunk(
                    text=results["documents"][0][i],
                    source=results["metadatas"][0][i].get("source", "unknown"),
                    score=1.0 - (results["distances"][0][i] if results["distances"] else 0),
                    metadata=results["metadatas"][0][i],
                )
            )
        return chunks

    def add_documents(self, documents: list[dict]):
        """Add documents to the collection. Each dict needs 'text' and 'source'."""
        self.collection.add(
            documents=[d["text"] for d in documents],
            metadatas=[{"source": d.get("source", "unknown")} for d in documents],
            ids=[f"doc_{i}" for i in range(len(documents))],
        )
