"""Strands llama.cpp model configuration."""

from strands.models.llamacpp import LlamaCppModel

from core.config import Settings


def create_model(settings: Settings) -> LlamaCppModel:
    """Create Strands' native client for the local llama.cpp server."""
    return LlamaCppModel(
        base_url=settings.server_base_url,
        model_id=settings.llama_cpp_model,
        timeout=settings.llm_timeout_seconds,
        params={
            "temperature": settings.llm_temperature,
            "max_tokens": settings.llm_max_tokens,
            "seed": settings.llm_seed,
            "cache_prompt": True,
        },
    )
