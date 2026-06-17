from typing import Optional
"""LLM provider abstraction — supports OpenAI, Anthropic, vLLM, Ollama."""

from dataclasses import dataclass
import os

from langchain_core.language_models import BaseChatModel


@dataclass
class LLMConfig:
    provider: str = "openai"
    model: str = "gpt-4o-mini"
    base_url: Optional[str] = None
    api_key: Optional[str] = None
    temperature: float = 0.1


def build_llm(config: LLMConfig) -> BaseChatModel:
    """Build a LangChain chat model from config."""

    if config.provider in ("openai", "vllm", "ollama"):
        from langchain_openai import ChatOpenAI

        api_key = config.api_key or os.getenv("OPENAI_API_KEY", "not-needed")
        kwargs = {
            "model": config.model,
            "temperature": config.temperature,
            "api_key": api_key,
        }
        if config.base_url:
            kwargs["base_url"] = config.base_url

        return ChatOpenAI(**kwargs)

    elif config.provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        api_key = config.api_key or os.getenv("ANTHROPIC_API_KEY")
        return ChatAnthropic(
            model=config.model,
            temperature=config.temperature,
            api_key=api_key,
        )

    else:
        raise ValueError(
            f"Unsupported LLM provider: {config.provider}. "
            f"Supported: openai, anthropic, vllm, ollama"
        )
