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

Verify the configured llama.cpp server before running a framework:

```shell
uv run job-hunter doctor
```

The command checks server health, model visibility, chat completions,
schema-constrained JSON, and required tool calling.

## Local application data

The application uses private local files as the shared input set for framework
runs and comparisons:

```text
data/
├── resume/
│   └── <resume>.md
├── profile/
│   └── <optional-linkedin-profile>.md
└── jobs/
    ├── 1.md
    ├── 2.md
    └── ...
```

Use one job description per Markdown file. Resume and optional profile files
may contain normal Markdown headings and free-form text. Keep source content
unchanged so every framework receives the same inputs.

Everything inside these directories is ignored except `.gitkeep`. Do not force
add private files to version control. Unit tests do not read or depend on these
files.

Scan and inspect the local inputs without calling an LLM:

```shell
uv run job-hunter profile ingest
uv run job-hunter jobs ingest
uv run job-hunter jobs list
uv run job-hunter jobs show 1
```

The ingest commands write content-free manifests under
`evaluation/results/inputs/`. Full document text remains in `data/`.

Run the direct llama.cpp baseline before adding framework integrations:

```shell
# Smoke-test the complete workflow on one job
uv run job-hunter baseline run --limit 1

# Process every saved job
uv run job-hunter baseline run
```

Each run writes validated models and raw llama.cpp responses to a new,
timestamped directory under `evaluation/results/baseline/`.

## Development checks

```shell
uv run ruff format --check .
uv run ruff check .
uv run mypy
uv run pytest
```
