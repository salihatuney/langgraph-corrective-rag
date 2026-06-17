"""Unit tests for graph nodes."""

import pytest
from unittest.mock import MagicMock

from src.nodes import NodeFactory
from src.state import GraphState


class MockRetriever:
    def retrieve(self, query, top_k=5):
        from src.retriever import RetrievedChunk
        return [
            RetrievedChunk(text="CRAG adds self-correction to RAG.", source="doc1.md", score=0.9),
            RetrievedChunk(text="LangGraph builds stateful workflows.", source="doc2.md", score=0.85),
        ]


class MockSearch:
    def search(self, query, max_results=3):
        return ["Web result: CRAG is a technique for improving RAG pipelines."]


def make_state(**overrides) -> GraphState:
    base = {
        "question": "What is Corrective RAG?",
        "documents": [],
        "web_results": [],
        "relevant_documents": [],
        "relevance_scores": [],
        "answer": "",
        "generation_context": [],
        "hallucination_score": 0.0,
        "relevancy_score": 0.0,
        "is_hallucinated": False,
        "is_relevant": True,
        "retry_count": 0,
        "max_retries": 2,
        "route": "",
        "rewritten_query": "",
        "trace_id": "",
        "node_history": [],
    }
    base.update(overrides)
    return base


class TestRetrieveNode:
    def test_retrieves_documents(self):
        llm = MagicMock()
        nodes = NodeFactory(llm=llm, retriever=MockRetriever())

        state = make_state()
        result = nodes.retrieve(state)

        assert len(result["documents"]) == 2
        assert result["documents"][0]["source"] == "doc1.md"
        assert "retrieve" in result["node_history"]

    def test_uses_rewritten_query(self):
        llm = MagicMock()
        retriever = MagicMock()
        retriever.retrieve.return_value = []
        nodes = NodeFactory(llm=llm, retriever=retriever)

        state = make_state(rewritten_query="improved query")
        nodes.retrieve(state)

        retriever.retrieve.assert_called_once_with("improved query")


class TestWebSearchNode:
    def test_web_search_adds_results(self):
        llm = MagicMock()
        nodes = NodeFactory(
            llm=llm, retriever=MockRetriever(), search_provider=MockSearch()
        )

        state = make_state(relevant_documents=[])
        result = nodes.web_search(state)

        assert len(result["web_results"]) == 1
        assert len(result["relevant_documents"]) == 1
        assert result["route"] == "generate"


class TestGenerateNode:
    def test_generates_answer(self):
        llm = MagicMock()
        llm.invoke.return_value = MagicMock(content="CRAG improves RAG quality.")

        nodes = NodeFactory(llm=llm, retriever=MockRetriever())

        state = make_state(relevant_documents=[
            {"text": "CRAG adds self-correction.", "source": "doc.md", "score": 0.9}
        ])
        result = nodes.generate(state)

        assert result["answer"] == "CRAG improves RAG quality."
        assert len(result["generation_context"]) == 1
