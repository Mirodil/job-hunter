"""Defines the models used in the job graph framework."""

from langchain_openai import ChatOpenAI
from core.config import Settings
from core.config import Settings


def create_chat_model(settings: Settings) -> ChatOpenAI:
    return ChatOpenAI(
        model=settings.llama_cpp_model,
        base_url=settings.api_base_url,
        api_key=settings.llama_cpp_api_key,
        temperature=settings.llm_temperature,
        seed=settings.llm_seed,
        max_tokens=settings.llm_max_tokens,
        timeout=settings.llm_timeout_seconds,
        max_retries=0,
        extra_body={
            "chat_template_kwargs": {
                "enable_thinking": settings.llm_enable_thinking,
            },
        },
    )