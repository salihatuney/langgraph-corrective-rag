from typing import Optional
"""Langfuse tracing integration for the CRAG pipeline."""

import os
from dataclasses import dataclass


@dataclass
class LangfuseConfig:
    enabled: bool = False
    host: str = "https://cloud.langfuse.com"
    public_key: Optional[str] = None
    secret_key: Optional[str] = None


def get_langfuse_callback(config: Optional[LangfuseConfig] = None):
    """Get a Langfuse callback handler for LangChain/LangGraph."""
    if config and not config.enabled:
        return None

    try:
        from langfuse.callback import CallbackHandler

        public_key = (config.public_key if config else None) or os.getenv("LANGFUSE_PUBLIC_KEY")
        secret_key = (config.secret_key if config else None) or os.getenv("LANGFUSE_SECRET_KEY")
        host = (config.host if config else None) or os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")

        if not public_key or not secret_key:
            return None

        return CallbackHandler(
            public_key=public_key,
            secret_key=secret_key,
            host=host,
        )
    except ImportError:
        return None
