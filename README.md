# Local AI Job Hunter

A local AI-powered job-search assistant used to compare LangChain, LlamaIndex,
CrewAI, LangGraph, and Strands Agents against the same llama.cpp model.

## Bootstrap

```shell
uv sync
uv run job-hunter --help
```

Framework dependencies are isolated in optional groups:

```shell
uv sync --group langchain
uv sync --group llamaindex
uv sync --group crewai
uv sync --group langgraph
uv sync --group strands
```

Copy `.env.example` to `.env` when local model configuration is added. Real
resume, profile, and job files belong under `data/` and are ignored by Git.

## Development checks

```shell
uv run ruff format --check .
uv run ruff check .
uv run mypy
uv run pytest
```
