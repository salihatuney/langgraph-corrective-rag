"""Graph state schema for Corrective RAG pipeline."""

from typing import TypedDict


class GraphState(TypedDict):
    """State that flows through the LangGraph corrective RAG pipeline."""

    # Input
    question: str

    # Retrieval
    documents: list[dict]  # [{text, source, score}]
    web_results: list[str]

    # Grading
    relevant_documents: list[dict]
    relevance_scores: list[dict]  # [{document_index, score, is_relevant}]

    # Generation
    answer: str
    generation_context: list[str]  # Final context used for generation

    # Quality checks
    hallucination_score: float
    relevancy_score: float
    is_hallucinated: bool
    is_relevant: bool

    # Control flow
    retry_count: int
    max_retries: int
    route: str  # "generate" | "web_search" | "rewrite" | "done" | "fail"
    rewritten_query: str

    # Metadata
    trace_id: str
    node_history: list[str]
