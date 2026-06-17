"""CLI interface for Corrective RAG pipeline."""

import argparse
import os
import sys

import yaml

from src.graph import compile_graph
from src.llm import LLMConfig, build_llm
from src.nodes import NodeFactory
from src.retriever import ChromaRetriever
from src.web_search import build_search_provider


def main():
    parser = argparse.ArgumentParser(description="Corrective RAG CLI")
    parser.add_argument("question", help="Question to ask")
    parser.add_argument("--config", default="configs/config.yaml", help="Config file")
    parser.add_argument("--verbose", "-v", action="store_true", help="Show node trace")
    args = parser.parse_args()

    # Load config
    if os.path.exists(args.config):
        with open(args.config) as f:
            config = yaml.safe_load(f)
    else:
        config = {}

    # Build components
    llm_cfg = config.get("llm", {})
    llm = build_llm(LLMConfig(
        provider=llm_cfg.get("provider", "openai"),
        model=llm_cfg.get("model", "gpt-4o-mini"),
        base_url=llm_cfg.get("base_url"),
        temperature=llm_cfg.get("temperature", 0.1),
    ))

    ret_cfg = config.get("retriever", {})
    retriever = ChromaRetriever(
        collection_name=ret_cfg.get("collection", "documents"),
        top_k=ret_cfg.get("top_k", 5),
    )

    search_cfg = config.get("web_search", {})
    try:
        search = build_search_provider(
            search_cfg.get("provider", "duckduckgo"),
            search_cfg.get("api_key"),
        )
    except (ValueError, Exception):
        search = None

    graph_cfg = config.get("graph", {})
    nodes = NodeFactory(
        llm=llm,
        retriever=retriever,
        search_provider=search,
        relevance_threshold=graph_cfg.get("relevance_threshold", 0.7),
        hallucination_threshold=graph_cfg.get("hallucination_threshold", 0.8),
    )

    compiled = compile_graph(nodes, graph_cfg.get("max_retries", 2))

    # Run
    initial_state = {
        "question": args.question,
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
        "max_retries": graph_cfg.get("max_retries", 2),
        "route": "",
        "rewritten_query": "",
        "trace_id": "",
        "node_history": [],
    }

    print(f"\nQuestion: {args.question}\n")

    result = compiled.invoke(initial_state)

    print(f"Answer: {result.get('answer', 'No answer generated.')}\n")

    if args.verbose:
        print(f"Nodes visited: {' → '.join(result.get('node_history', []))}")
        print(f"Hallucination score: {result.get('hallucination_score', 0):.2f}")
        print(f"Relevancy score: {result.get('relevancy_score', 0):.2f}")
        sources = {d["source"] for d in result.get("relevant_documents", [])}
        print(f"Sources: {', '.join(sources)}")


if __name__ == "__main__":
    main()
