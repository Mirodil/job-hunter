"""Tests for environment-backed configuration."""

from core.config import Settings


def test_api_urls_are_normalized_from_server_root() -> None:
    settings = Settings.model_validate({"llama_cpp_base_url": "http://localhost:9931/"})

    assert settings.server_base_url == "http://localhost:9931"
    assert settings.api_base_url == "http://localhost:9931/v1"


def test_api_urls_accept_existing_v1_suffix() -> None:
    settings = Settings.model_validate({"llama_cpp_base_url": "http://localhost:9931/v1"})

    assert settings.server_base_url == "http://localhost:9931"
    assert settings.api_base_url == "http://localhost:9931/v1"
