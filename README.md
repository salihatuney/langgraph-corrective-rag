# LangGraph Corrective RAG

> A **production-ready Corrective RAG pipeline** built with LangGraph — featuring self-correcting retrieval, relevance grading, web search fallback, and hallucination detection.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://python.org)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.2%2B-1C3C3C.svg)](https://github.com/langchain-ai/langgraph)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688.svg)](https://fastapi.tiangolo.com)

---

## What is Corrective RAG?

Standard RAG pipelines retrieve documents and generate an answer — hoping the retrieval was good enough. **Corrective RAG** adds a self-correction loop:

```
Question → Retrieve → Grade relevance → ┐
                                         ├─ All relevant?    → Generate answer → Check hallucination → ✓ Return
                                         ├─ Some irrelevant? → Web search      → Generate answer     → ✓ Return
                                         └─ All irrelevant?  → Rewrite query   → Re-retrieve         → ↻ Loop
```

This dramatically reduces hallucination and improves answer quality by **never generating from bad context**.

---

## Key features

- **Relevance grading** — LLM-as-judge scores each retrieved chunk before generation
- **Adaptive routing** — routes to web search when local retrieval fails
- **Query rewriting** — reformulates vague queries for better retrieval
- **Hallucination check** — validates the generated answer is grounded in context
- **Answer relevancy check** — ensures the answer addresses the original question
- **Configurable retry** — maximum retry count prevents infinite loops
- **FastAPI server** — production HTTP API with streaming support
- **Langfuse tracing** — full observability of every graph node
- **Provider-agnostic** — works with OpenAI, Anthropic, vLLM, Ollama, or any OpenAI-compatible endpoint

---

## Architecture

```
                        ┌─────────────┐
                        │   Question  │
                        └──────┬──────┘
                               │
                        ┌──────▼──────┐
                        │  Retrieve   │
                        │  (top-k)    │
                        └──────┬──────┘
                               │
                        ┌──────▼──────┐
                   ┌────│   Grade     │────┐
                   │    │  documents  │    │
                   │    └─────────────┘    │
                   │                       │
            All relevant            Some/all irrelevant
                   │                       │
                   │                ┌──────▼──────┐
                   │                │  Rewrite    │
                   │                │  query      │──── retry ────┐
                   │                └──────┬──────┘               │
                   │                       │                      │
                   │                ┌──────▼──────┐        ┌──────▼──────┐
                   │                │ Web search  │        │  Retrieve   │
                   │                │ (fallback)  │        │  (retry)    │
                   │                └──────┬──────┘        └─────────────┘
                   │                       │
                   │              ┌────────┘
                   │              │
                   ▼              ▼
              ┌───────────────────────┐
              │       Generate        │
              │     (with context)    │
              └───────────┬───────────┘
                          │
              ┌───────────▼───────────┐
              │  Hallucination check  │
              └───────────┬───────────┘
                          │
              ┌───────────▼───────────┐
              │  Relevancy check      │
              └───────────┬───────────┘
                          │
                    ┌─────▼─────┐
                    │  Answer   │
                    └───────────┘
```

---

## Quick start

### Installation

```bash
git clone https://github.com/salihatuney/langgraph-corrective-rag.git
cd langgraph-corrective-rag

pip install -r requirements.txt
```

### Configuration

```bash
cp configs/config.example.yaml configs/config.yaml
# Edit with your LLM endpoint, API keys, etc.
```

### Run as CLI

```bash
# Single question
python -m src.cli "What are the benefits of retrieval augmented generation?"

# With a specific config
python -m src.cli --config configs/config.yaml "Explain CRAG architecture"
```

### Run as API server

```bash
python -m src.server

# Query the API
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is corrective RAG?"}'

# Streaming response
curl -X POST http://localhost:8000/query/stream \
  -H "Content-Type: application/json" \
  -d '{"question": "What is corrective RAG?"}'
```

---

## Project structure

```
.
├── src/
│   ├── __init__.py
│   ├── graph.py             # LangGraph state graph definition
│   ├── nodes.py             # Graph node implementations
│   ├── state.py             # Graph state schema
│   ├── retriever.py         # Vector store retrieval
│   ├── llm.py               # LLM provider abstraction
│   ├── web_search.py        # Web search fallback (Tavily/SerpAPI/DuckDuckGo)
│   ├── prompts.py           # All prompt templates
│   ├── tracing.py           # Langfuse integration
│   ├── server.py            # FastAPI server
│   └── cli.py               # CLI interface
├── configs/
│   └── config.example.yaml  # Configuration template
├── examples/
│   ├── basic_usage.py       # Minimal working example
│   └── custom_retriever.py  # Bring your own retriever
├── tests/
│   ├── test_nodes.py        # Node unit tests
│   └── test_graph.py        # Integration tests
├── docs/
│   ├── how_it_works.md      # Detailed CRAG explanation
│   └── providers.md         # LLM provider setup guide
├── requirements.txt
└── README.md
```

---

## Configuration

```yaml
# configs/config.example.yaml
llm:
  provider: "openai"              # openai | anthropic | vllm | ollama
  model: "gpt-4o-mini"
  base_url: null                  # Set for vLLM/Ollama
  api_key: null                   # From env: OPENAI_API_KEY
  temperature: 0.1

retriever:
  type: "chroma"                  # chroma | pgvector | weaviate | pinecone
  collection: "documents"
  top_k: 5
  embedding_model: "text-embedding-3-small"

web_search:
  provider: "tavily"              # tavily | serpapi | duckduckgo
  api_key: null                   # From env: TAVILY_API_KEY
  max_results: 3

graph:
  max_retries: 2                  # Max query rewrite attempts
  relevance_threshold: 0.7       # Min score to consider a chunk relevant
  hallucination_threshold: 0.8   # Min grounding score to accept answer

langfuse:
  enabled: false
  host: "https://cloud.langfuse.com"
  public_key: null
  secret_key: null
```

### Environment variables

```bash
# Required
OPENAI_API_KEY=sk-...           # Or your LLM provider key

# For web search fallback
TAVILY_API_KEY=tvly-...         # Or SERPAPI_API_KEY

# For Langfuse tracing (optional)
LANGFUSE_PUBLIC_KEY=pk-...
LANGFUSE_SECRET_KEY=sk-...
```

---

## LLM provider examples

### OpenAI

```yaml
llm:
  provider: "openai"
  model: "gpt-4o-mini"
```

### Anthropic

```yaml
llm:
  provider: "anthropic"
  model: "claude-sonnet-4-6"
```

### vLLM (self-hosted)

```yaml
llm:
  provider: "vllm"
  model: "Qwen/Qwen3-14B-AWQ"
  base_url: "http://localhost:8000/v1"
```

### Ollama (local)

```yaml
llm:
  provider: "ollama"
  model: "llama3.1"
  base_url: "http://localhost:11434/v1"
```

---

## How the graph works

See [`docs/how_it_works.md`](docs/how_it_works.md) for a detailed walkthrough. The short version:

1. **Retrieve** — fetch top-k chunks from the vector store
2. **Grade** — LLM scores each chunk for relevance (binary: yes/no)
3. **Route** — if all chunks are relevant, proceed to generate. If not, rewrite the query or fall back to web search
4. **Generate** — produce an answer using only the graded-relevant context
5. **Hallucination check** — verify the answer is grounded in the context
6. **Relevancy check** — verify the answer addresses the original question
7. **Return or retry** — if checks fail and retries remain, loop back

---

## Extending

### Custom retriever

```python
from src.retriever import BaseRetriever, RetrievedChunk

class MyRetriever(BaseRetriever):
    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        # Your retrieval logic
        return [RetrievedChunk(text="...", source="...", score=0.95)]
```

### Custom web search

```python
from src.web_search import BaseSearchProvider

class MySearch(BaseSearchProvider):
    def search(self, query: str, max_results: int = 3) -> list[str]:
        # Your search logic
        return ["Result 1", "Result 2"]
```

### Adding graph nodes

```python
from src.state import GraphState

def my_custom_node(state: GraphState) -> GraphState:
    # Access state
    question = state["question"]
    documents = state["documents"]

    # Your logic here
    state["documents"] = filtered_documents
    return state
```

---

## Contributing

Contributions are welcome. Please open an issue first to discuss proposed changes.

---

## References

- [Corrective RAG paper (Yan et al., 2024)](https://arxiv.org/abs/2401.15884)
- [LangGraph documentation](https://langchain-ai.github.io/langgraph/)
- [Self-RAG paper (Asai et al., 2023)](https://arxiv.org/abs/2310.11511)

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

## Author

**Saliha Kübra Tuney**  
Senior Data & AI Engineer  
[LinkedIn](https://www.linkedin.com/in/salihakubrab/) · [GitHub](https://github.com/salihatuney)
