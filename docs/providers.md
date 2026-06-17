# LLM provider setup guide

## OpenAI (default)

```bash
export OPENAI_API_KEY="sk-..."
```

```yaml
llm:
  provider: "openai"
  model: "gpt-4o-mini"     # Cost-effective for grading/checking
```

Recommended models: `gpt-4o-mini` for grading nodes (cheap, fast), `gpt-4o` for generation if quality is critical.

## Anthropic

```bash
pip install langchain-anthropic
export ANTHROPIC_API_KEY="sk-ant-..."
```

```yaml
llm:
  provider: "anthropic"
  model: "claude-sonnet-4-6"
```

## vLLM (self-hosted)

No API key needed. Point to your vLLM server:

```yaml
llm:
  provider: "vllm"
  model: "Qwen/Qwen3-14B-AWQ"
  base_url: "http://your-server:8000/v1"
```

Works with any model served by vLLM's OpenAI-compatible API.

## Ollama (local)

```bash
# Install and pull a model
ollama pull llama3.1
```

```yaml
llm:
  provider: "ollama"
  model: "llama3.1"
  base_url: "http://localhost:11434/v1"
```

## Web search providers

### Tavily (recommended for RAG)

Best quality results, designed for AI retrieval:

```bash
export TAVILY_API_KEY="tvly-..."
```

```yaml
web_search:
  provider: "tavily"
```

### DuckDuckGo (no API key)

Free, no signup required:

```yaml
web_search:
  provider: "duckduckgo"
```

## Vector store options

### ChromaDB (default)

Zero configuration, embedded database:

```yaml
retriever:
  type: "chroma"
  collection: "documents"
  persist_directory: "./chroma_db"
```

### Extending to other stores

Implement `BaseRetriever` for your vector store. See `src/retriever.py` and `examples/custom_retriever.py`.
