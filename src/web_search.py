from typing import Optional
"""Web search fallback providers."""

import os
from abc import ABC, abstractmethod


class BaseSearchProvider(ABC):
    @abstractmethod
    def search(self, query: str, max_results: int = 3) -> list[str]:
        ...


class TavilySearch(BaseSearchProvider):
    """Tavily AI search — best for RAG use cases."""

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("TAVILY_API_KEY")
        if not self.api_key:
            raise ValueError("TAVILY_API_KEY not set")

    def search(self, query: str, max_results: int = 3) -> list[str]:
        from tavily import TavilyClient

        client = TavilyClient(api_key=self.api_key)
        response = client.search(query, max_results=max_results)
        return [r["content"] for r in response.get("results", [])]


class DuckDuckGoSearch(BaseSearchProvider):
    """DuckDuckGo search — no API key required."""

    def search(self, query: str, max_results: int = 3) -> list[str]:
        from duckduckgo_search import DDGS

        results = []
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=max_results):
                results.append(r.get("body", ""))
        return results


def build_search_provider(provider: str, api_key: Optional[str] = None) -> BaseSearchProvider:
    """Factory for search providers."""
    if provider == "tavily":
        return TavilySearch(api_key)
    elif provider == "duckduckgo":
        return DuckDuckGoSearch()
    else:
        raise ValueError(f"Unsupported search provider: {provider}. Use: tavily, duckduckgo")
