from typing import Optional
"""Graph node implementations for Corrective RAG."""

import json
import re

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage

from src.prompts import (
    GENERATION_PROMPT,
    HALLUCINATION_CHECK_PROMPT,
    QUERY_REWRITE_PROMPT,
    RELEVANCE_GRADING_PROMPT,
    RELEVANCY_CHECK_PROMPT,
)
from src.retriever import BaseRetriever
from src.state import GraphState
from src.web_search import BaseSearchProvider


class NodeFactory:
    """Creates graph node functions with injected dependencies."""

    def __init__(
        self,
        llm: BaseChatModel,
        retriever: BaseRetriever,
        search_provider: Optional[BaseSearchProvider] = None,
        relevance_threshold: float = 0.7,
        hallucination_threshold: float = 0.8,
    ):
        self.llm = llm
        self.retriever = retriever
        self.search = search_provider
        self.relevance_threshold = relevance_threshold
        self.hallucination_threshold = hallucination_threshold

    def retrieve(self, state: GraphState) -> dict:
        """Retrieve documents from vector store."""
        query = state.get("rewritten_query") or state["question"]
        chunks = self.retriever.retrieve(query)

        documents = [
            {"text": c.text, "source": c.source, "score": c.score}
            for c in chunks
        ]
        history = state.get("node_history", []) + ["retrieve"]

        return {"documents": documents, "node_history": history}

    def grade_documents(self, state: GraphState) -> dict:
        """Grade each document for relevance."""
        question = state["question"]
        documents = state["documents"]
        relevant = []
        scores = []

        for i, doc in enumerate(documents):
            prompt = RELEVANCE_GRADING_PROMPT.format(
                document=doc["text"][:1000], question=question
            )
            response = self.llm.invoke([HumanMessage(content=prompt)])
            parsed = self._parse_json(response.content)

            is_relevant = parsed.get("score", "no").lower() == "yes"
            scores.append({
                "document_index": i,
                "is_relevant": is_relevant,
                "reason": parsed.get("reason", ""),
            })

            if is_relevant:
                relevant.append(doc)

        # Decide route
        if len(relevant) == len(documents):
            route = "generate"
        elif len(relevant) > 0:
            route = "generate"  # Have some relevant docs, proceed
        else:
            route = "web_search" if self.search else "rewrite"

        history = state.get("node_history", []) + ["grade_documents"]

        return {
            "relevant_documents": relevant,
            "relevance_scores": scores,
            "route": route,
            "node_history": history,
        }

    def rewrite_query(self, state: GraphState) -> dict:
        """Rewrite the query for better retrieval."""
        question = state["question"]
        retry_count = state.get("retry_count", 0)

        prompt = QUERY_REWRITE_PROMPT.format(question=question)
        response = self.llm.invoke([HumanMessage(content=prompt)])

        history = state.get("node_history", []) + ["rewrite_query"]

        return {
            "rewritten_query": response.content.strip(),
            "retry_count": retry_count + 1,
            "route": "retrieve",
            "node_history": history,
        }

    def web_search(self, state: GraphState) -> dict:
        """Fall back to web search."""
        question = state["question"]
        web_results = []

        if self.search:
            web_results = self.search.search(question)

        # Merge web results with any relevant documents
        relevant = state.get("relevant_documents", [])
        for result in web_results:
            relevant.append({
                "text": result,
                "source": "web_search",
                "score": 0.5,
            })

        history = state.get("node_history", []) + ["web_search"]

        return {
            "relevant_documents": relevant,
            "web_results": web_results,
            "route": "generate",
            "node_history": history,
        }

    def generate(self, state: GraphState) -> dict:
        """Generate answer from relevant documents."""
        question = state["question"]
        documents = state.get("relevant_documents", [])

        context_texts = [d["text"] for d in documents]
        context = "\n\n---\n\n".join(context_texts)

        prompt = GENERATION_PROMPT.format(context=context, question=question)
        response = self.llm.invoke([HumanMessage(content=prompt)])

        history = state.get("node_history", []) + ["generate"]

        return {
            "answer": response.content.strip(),
            "generation_context": context_texts,
            "node_history": history,
        }

    def check_hallucination(self, state: GraphState) -> dict:
        """Check if the answer is grounded in context."""
        context = "\n\n---\n\n".join(state.get("generation_context", []))
        answer = state["answer"]

        prompt = HALLUCINATION_CHECK_PROMPT.format(context=context, answer=answer)
        response = self.llm.invoke([HumanMessage(content=prompt)])
        parsed = self._parse_json(response.content)

        score = float(parsed.get("score", 0))
        is_hallucinated = score < self.hallucination_threshold

        history = state.get("node_history", []) + ["check_hallucination"]

        return {
            "hallucination_score": score,
            "is_hallucinated": is_hallucinated,
            "node_history": history,
        }

    def check_relevancy(self, state: GraphState) -> dict:
        """Check if the answer addresses the question."""
        question = state["question"]
        answer = state["answer"]

        prompt = RELEVANCY_CHECK_PROMPT.format(question=question, answer=answer)
        response = self.llm.invoke([HumanMessage(content=prompt)])
        parsed = self._parse_json(response.content)

        score = float(parsed.get("score", 0))
        is_relevant = parsed.get("is_relevant", score >= 0.7)

        history = state.get("node_history", []) + ["check_relevancy"]

        if state.get("is_hallucinated", False):
            route = "rewrite" if state.get("retry_count", 0) < state.get("max_retries", 2) else "fail"
        elif not is_relevant:
            route = "rewrite" if state.get("retry_count", 0) < state.get("max_retries", 2) else "done"
        else:
            route = "done"

        return {
            "relevancy_score": score,
            "is_relevant": is_relevant,
            "route": route,
            "node_history": history,
        }

    @staticmethod
    def _parse_json(text: str) -> dict:
        """Extract JSON from LLM response."""
        try:
            match = re.search(r"\{[^}]+\}", text, re.DOTALL)
            if match:
                return json.loads(match.group())
        except (json.JSONDecodeError, ValueError):
            pass
        return {}
