from typing import Optional
"""Local retriever using ChromaDB default embeddings (no API key needed)."""

from src.retriever import BaseRetriever, RetrievedChunk
import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction


class LocalChromaRetriever(BaseRetriever):
    def __init__(self, collection_name="documents", persist_directory="./chroma_db", top_k=3):
        self.top_k = top_k
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.ef = DefaultEmbeddingFunction()
        self.collection = self.client.get_or_create_collection(
            name=collection_name, embedding_function=self.ef
        )

    def retrieve(self, query, top_k=None):
        k = top_k or self.top_k
        results = self.collection.query(query_texts=[query], n_results=k)
        chunks = []
        for i in range(len(results["documents"][0])):
            chunks.append(RetrievedChunk(
                text=results["documents"][0][i],
                source=results["metadatas"][0][i].get("source", "unknown"),
                score=1.0 - (results["distances"][0][i] if results["distances"] else 0),
            ))
        return chunks
