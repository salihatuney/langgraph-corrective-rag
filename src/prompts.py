"""Prompt templates for all graph nodes."""

RELEVANCE_GRADING_PROMPT = """You are a relevance grader. Assess whether a retrieved document is relevant to the user's question.

Respond with ONLY a JSON object:
{{"score": "yes" or "no", "reason": "brief explanation"}}

Retrieved document:
{document}

User question:
{question}

JSON response:"""


QUERY_REWRITE_PROMPT = """You are a query rewriter. Your task is to reformulate the question to improve retrieval results.

The original question did not retrieve relevant documents. Rewrite it to be more specific, use different terminology, or break it into sub-questions.

Original question: {question}

Rewritten question:"""


GENERATION_PROMPT = """You are a helpful assistant. Answer the question based ONLY on the provided context.

If the context does not contain enough information to answer the question, say "I don't have enough information to answer this question."

Do not make up information. Do not add details not present in the context.

Context:
{context}

Question: {question}

Answer:"""


HALLUCINATION_CHECK_PROMPT = """You are a hallucination checker. Determine whether the answer is grounded in the provided context.

A grounded answer only contains claims that can be directly supported by the context. Any fabricated or unsupported claims indicate hallucination.

Context:
{context}

Answer:
{answer}

Respond with ONLY a JSON object:
{{"score": float between 0.0 and 1.0, "is_grounded": true or false, "reason": "brief explanation"}}

JSON response:"""


RELEVANCY_CHECK_PROMPT = """You are a relevancy checker. Determine whether the answer actually addresses the question.

A relevant answer directly responds to what was asked. An irrelevant answer may be factually correct but does not address the question.

Question: {question}

Answer: {answer}

Respond with ONLY a JSON object:
{{"score": float between 0.0 and 1.0, "is_relevant": true or false, "reason": "brief explanation"}}

JSON response:"""
