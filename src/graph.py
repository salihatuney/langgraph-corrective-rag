"""LangGraph Corrective RAG state graph."""

from langgraph.graph import END, StateGraph

from src.nodes import NodeFactory
from src.state import GraphState


def build_graph(nodes: NodeFactory, max_retries: int = 2) -> StateGraph:
    """Build the Corrective RAG state graph."""

    graph = StateGraph(GraphState)

    # ── Add nodes ──────────────────────────────────────────────────
    graph.add_node("retrieve", nodes.retrieve)
    graph.add_node("grade_documents", nodes.grade_documents)
    graph.add_node("rewrite_query", nodes.rewrite_query)
    graph.add_node("web_search", nodes.web_search)
    graph.add_node("generate", nodes.generate)
    graph.add_node("check_hallucination", nodes.check_hallucination)
    graph.add_node("check_relevancy", nodes.check_relevancy)

    # ── Entry point ────────────────────────────────────────────────
    graph.set_entry_point("retrieve")

    # ── Edges ──────────────────────────────────────────────────────
    graph.add_edge("retrieve", "grade_documents")

    # After grading: route based on relevance
    graph.add_conditional_edges(
        "grade_documents",
        _route_after_grading,
        {
            "generate": "generate",
            "web_search": "web_search",
            "rewrite": "rewrite_query",
        },
    )

    # After web search: always generate
    graph.add_edge("web_search", "generate")

    # After rewrite: check retry limit
    graph.add_conditional_edges(
        "rewrite_query",
        lambda state: _check_retry(state, max_retries),
        {
            "retrieve": "retrieve",
            "fail": END,
        },
    )

    # After generation: check hallucination
    graph.add_edge("generate", "check_hallucination")

    # After hallucination check: check relevancy
    graph.add_edge("check_hallucination", "check_relevancy")

    # After relevancy check: done, rewrite, or fail
    graph.add_conditional_edges(
        "check_relevancy",
        _route_after_checks,
        {
            "done": END,
            "rewrite": "rewrite_query",
            "fail": END,
        },
    )

    return graph


def compile_graph(nodes: NodeFactory, max_retries: int = 2):
    """Build and compile the graph, ready to invoke."""
    graph = build_graph(nodes, max_retries)
    return graph.compile()


# ── Routing functions ──────────────────────────────────────────────

def _route_after_grading(state: GraphState) -> str:
    return state.get("route", "generate")


def _check_retry(state: GraphState, max_retries: int) -> str:
    if state.get("retry_count", 0) >= max_retries:
        return "fail"
    return "retrieve"


def _route_after_checks(state: GraphState) -> str:
    return state.get("route", "done")
