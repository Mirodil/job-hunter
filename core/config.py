"""Environment-backed application settings."""

from functools import cached_property, lru_cache
from pathlib import Path

from pydantic import AnyHttpUrl, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configuration shared as values, not as a model-client abstraction."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llama_cpp_base_url: AnyHttpUrl = AnyHttpUrl("http://localhost:9931")
    llama_cpp_model: str = Field(
        default="unsloth/Qwen3.8-27B-GGUF:IQ4_XS",
        min_length=1,
    )
    llama_cpp_api_key: str = "local"
    llm_temperature: float = Field(default=0, ge=0, le=2)
    llm_seed: int = 42
    llm_enable_thinking: bool = False
    llm_max_tokens: int = Field(default=4096, gt=0)
    llm_timeout_seconds: float = Field(default=120, gt=0)
    llm_max_retries: int = Field(default=2, ge=0)
    embedding_model: str = Field(
        default="Qwen/Qwen3-Embedding-0.6B",
        min_length=1,
    )
    data_dir: Path = Path("data")
    results_dir: Path = Path("evaluation/results")
    index_dir: Path = Path("storage/indexes/llamaindex")

    @cached_property
    def server_base_url(self) -> str:
        """Return the llama.cpp server root without an API-version suffix."""
        url = str(self.llama_cpp_base_url).rstrip("/")
        return url.removesuffix("/v1")

    @cached_property
    def api_base_url(self) -> str:
        """Return the OpenAI-compatible v1 API root."""
        return f"{self.server_base_url}/v1"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load and cache settings for a CLI process."""
    return Settings()
