"""Basic usage example — minimal working Corrective RAG pipeline."""

from src.graph import compile_graph
from src.llm import LLMConfig, build_llm
from src.nodes import NodeFactory
from src.retriever import ChromaRetriever
from src.web_search import DuckDuckGoSearch

# 1. Build components
llm = build_llm(LLMConfig(
    provider="openai",
    model="gpt-4o-mini",
    temperature=0.1,
))

retriever = ChromaRetriever(
    collection_name="my_docs",
    persist_directory="./chroma_db",
)

search = DuckDuckGoSearch()

# 2. Add some documents (skip if you already have data)
retriever.add_documents([
    {"text": "Corrective RAG adds self-correction loops to standard RAG.", "source": "crag_intro.md"},
    {"text": "LangGraph enables stateful, multi-step agent workflows.", "source": "langgraph_docs.md"},
    {"text": "Retrieval quality directly impacts generation quality.", "source": "rag_best_practices.md"},
])

# 3. Build and compile graph
nodes = NodeFactory(
    llm=llm,
    retriever=retriever,
    search_provider=search,
    relevance_threshold=0.7,
    hallucination_threshold=0.8,
)

graph = compile_graph(nodes, max_retries=2)

# 4. Run a query
result = graph.invoke({
    "question": "How does Corrective RAG improve standard RAG?",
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
})

print(f"Answer: {result['answer']}")
print(f"Nodes: {' → '.join(result['node_history'])}")
print(f"Hallucination score: {result['hallucination_score']:.2f}")
