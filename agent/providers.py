"""
Provider configuration for the measurement rig.

OpenAI-compatible endpoints only (llama-swap / llama.cpp / vLLM / OpenRouter).
The pydantic-ai layer of the upstream demo is not part of the ingest
measurement, so this module exposes just what ingestion/ imports:
get_embedding_client, get_embedding_model, get_ingestion_model.
"""

import os

import openai
from dotenv import load_dotenv

load_dotenv()


def get_embedding_client() -> openai.AsyncOpenAI:
    """Async OpenAI-compatible client for the embedding endpoint."""
    return openai.AsyncOpenAI(
        base_url=os.getenv("EMBEDDING_BASE_URL", "https://api.openai.com/v1"),
        api_key=os.getenv("EMBEDDING_API_KEY", "ollama"),
    )


def get_embedding_model() -> str:
    """Embedding model name for the embedder."""
    return os.getenv("EMBEDDING_MODEL", "nomic-embed-text")


def get_ingestion_model():
    """
    OpenAI-compatible client for the ingestion LLM (entity extraction).

    Returns an openai.AsyncOpenAI client — callers from the upstream demo used
    pydantic-ai's OpenAIModel; graph_builder only uses it for chunk-boundary
    prompts, which go through the plain chat-completions API here.
    """
    return openai.AsyncOpenAI(
        base_url=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1"),
        api_key=os.getenv("LLM_API_KEY", "ollama"),
    )


def get_ingestion_model_name() -> str:
    """Model name used by the ingestion LLM (falls back to LLM_CHOICE)."""
    return os.getenv("INGESTION_LLM_CHOICE") or os.getenv("LLM_CHOICE", "gpt-4.1-mini")
