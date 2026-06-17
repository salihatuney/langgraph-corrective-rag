# How Corrective RAG works

## The problem with standard RAG

Standard RAG follows a simple pipeline: retrieve documents, pass them to the LLM, generate an answer. This works well when retrieval is accurate, but fails silently when it isn't. The LLM receives irrelevant context and either hallucinates an answer or produces a vague response — and the user has no way to know the retrieval failed.

## The Corrective RAG approach

Corrective RAG (CRAG), introduced by Yan et al. (2024), adds a self-assessment and correction layer between retrieval and generation. The key insight is simple: **check if the retrieved documents are actually relevant before generating an answer.**

## Node-by-node walkthrough

### 1. Retrieve

Standard vector similarity search. Fetches the top-k chunks from your vector store based on the user's question. Nothing special here — this is identical to standard RAG.

### 2. Grade documents

This is where CRAG diverges from standard RAG. Each retrieved chunk is individually assessed by an LLM judge for relevance to the question. The grader returns a binary decision: relevant or not relevant.

The grading prompt is deliberately simple — we're not asking the LLM to score on a scale, just to make a yes/no decision. This reduces judge hallucination and speeds up evaluation.

### 3. Route decision

Based on grading results, the pipeline makes one of three decisions:

- **All relevant** → proceed to generation with full context
- **Some relevant** → proceed to generation with filtered context (irrelevant chunks removed)
- **None relevant** → fall back to web search or rewrite the query

### 4. Web search (fallback)

When local retrieval fails, the pipeline queries an external search engine. Web results are merged with any remaining relevant documents to form a combined context.

### 5. Query rewrite (retry)

If web search is unavailable or also fails, the pipeline rewrites the original question. The rewriter LLM reformulates the query to be more specific or use different terminology, then the pipeline loops back to retrieval with the improved query.

A maximum retry count prevents infinite loops.

### 6. Generate

The LLM generates an answer using only the graded-relevant context. The generation prompt explicitly instructs the model to answer only from the provided context and to admit when information is insufficient.

### 7. Hallucination check

After generation, a separate LLM call evaluates whether the answer is grounded in the context. This catches cases where the generator added information not present in the retrieved documents.

### 8. Relevancy check

A final check ensures the answer actually addresses the original question. This catches cases where the answer is factually grounded but off-topic.

If either check fails and retries remain, the pipeline loops back to query rewrite.

## When to use Corrective RAG

CRAG adds latency (multiple LLM calls per query) but significantly improves reliability. It's most valuable when:

- **Accuracy matters more than speed** — legal, medical, technical domains
- **Your knowledge base is noisy** — mixed document quality, outdated content
- **Users ask diverse questions** — queries that don't always match your indexed content
- **You need auditability** — the node trace shows exactly what happened

## When NOT to use it

- **High-throughput chatbots** where sub-second latency is required
- **Simple FAQ systems** where retrieval is nearly always correct
- **Cost-sensitive applications** — each query makes 4-6 LLM calls minimum
