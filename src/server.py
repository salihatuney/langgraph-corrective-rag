from typing import Optional
"""FastAPI server for Corrective RAG pipeline."""

import os
import yaml
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from src.graph import compile_graph
from src.llm import LLMConfig, build_llm
from src.nodes import NodeFactory
from src.retriever import ChromaRetriever
from src.web_search import build_search_provider


# ── Models ─────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str
    max_retries: int = 2


class QueryResponse(BaseModel):
    answer: str
    sources: list[str]
    nodes_visited: list[str]
    hallucination_score: float
    relevancy_score: float


# ── App setup ──────────────────────────────────────────────────────

compiled_graph = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global compiled_graph

    config_path = os.getenv("CONFIG_PATH", "configs/config.yaml")
    if os.path.exists(config_path):
        with open(config_path) as f:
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

    compiled_graph = compile_graph(nodes, graph_cfg.get("max_retries", 2))

    yield


app = FastAPI(
    title="Corrective RAG API",
    description="LangGraph-powered self-correcting RAG pipeline",
    version="0.1.0",
    lifespan=lifespan,
)


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """Run a query through the Corrective RAG pipeline."""
    initial_state = {
        "question": request.question,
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
        "max_retries": request.max_retries,
        "route": "",
        "rewritten_query": "",
        "trace_id": "",
        "node_history": [],
    }

    result = compiled_graph.invoke(initial_state)

    sources = list({
        d["source"]
        for d in result.get("relevant_documents", [])
        if d.get("source")
    })

    return QueryResponse(
        answer=result.get("answer", "No answer generated."),
        sources=sources,
        nodes_visited=result.get("node_history", []),
        hallucination_score=result.get("hallucination_score", 0.0),
        relevancy_score=result.get("relevancy_score", 0.0),
    )


@app.get("/health")
async def health():
    return {"status": "ok", "graph_loaded": compiled_graph is not None}


def main():
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)


if __name__ == "__main__":
    main()
