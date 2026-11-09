"""Command-line entry point for the local AI job hunter."""

from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from core.config import get_settings
from evaluation.baseline import BaselineError, run_baseline
from storage.artifacts import write_json_artifact
from tools.doctor import run_doctor
from tools.job_search import find_job, load_job_documents
from tools.profile import load_profile_documents

app = typer.Typer(
    name="job-hunter",
    help="Run the local AI job-search assistant.",
    no_args_is_help=True,
)
profile_app = typer.Typer(help="Load local resume and profile documents.")
jobs_app = typer.Typer(help="Load and inspect saved job descriptions.")
baseline_app = typer.Typer(help="Run the direct llama.cpp comparison baseline.")
langchain_app = typer.Typer(help="Run the LangChain implementation and experiments.")
app.add_typer(profile_app, name="profile")
app.add_typer(jobs_app, name="jobs")
app.add_typer(baseline_app, name="baseline")
app.add_typer(langchain_app, name="langchain")
console = Console()


@app.callback()
def main() -> None:
    """Run the local AI job-search assistant."""


@app.command()
def version() -> None:
    """Print the application version."""
    typer.echo("job-hunter 0.1.0")


@app.command()
def doctor() -> None:
    """Verify required capabilities of the configured llama.cpp server."""
    report = run_doctor(get_settings())
    table = Table(title=f"llama.cpp doctor — {report.model}")
    table.add_column("Capability")
    table.add_column("Status")
    table.add_column("Detail")

    for check in report.checks:
        status = "[green]PASS[/green]" if check.passed else "[red]FAIL[/red]"
        table.add_row(check.name, status, check.detail)

    console.print(table)
    if not report.passed:
        raise typer.Exit(code=1)


@profile_app.command("ingest")
def profile_ingest() -> None:
    """Scan candidate documents and write a private input manifest."""
    settings = get_settings()
    result = load_profile_documents(settings.data_dir)
    output = settings.results_dir / "inputs/profile_manifest.json"
    write_json_artifact(
        output,
        {
            "documents": [
                document.model_dump(exclude={"content"}) for document in result.documents
            ],
            "issues": [issue.model_dump() for issue in result.issues],
        },
    )
    console.print(
        f"Loaded {len(result.documents)} candidate document(s); "
        f"{len(result.issues)} issue(s). Manifest: {output}"
    )
    if not result.documents:
        raise typer.Exit(code=1)


@jobs_app.command("ingest")
def jobs_ingest() -> None:
    """Scan, deduplicate, and record saved job descriptions."""
    settings = get_settings()
    result = load_job_documents(settings.data_dir / "jobs")
    output = settings.results_dir / "inputs/jobs_manifest.json"
    write_json_artifact(
        output,
        {
            "jobs": [job.model_dump(exclude={"content"}) for job in result.jobs],
            "duplicates": result.duplicates,
            "issues": [issue.model_dump() for issue in result.issues],
        },
    )
    console.print(
        f"Loaded {len(result.jobs)} unique job(s); {len(result.duplicates)} duplicate(s); "
        f"{len(result.issues)} issue(s). Manifest: {output}"
    )
    if not result.jobs:
        raise typer.Exit(code=1)


@jobs_app.command("list")
def jobs_list() -> None:
    """List saved jobs without invoking an LLM."""
    settings = get_settings()
    result = load_job_documents(settings.data_dir / "jobs")
    table = Table(title="Saved jobs")
    table.add_column("ID")
    table.add_column("Source")
    table.add_column("Title")
    table.add_column("Location")
    for job in result.jobs:
        table.add_row(job.job_id, job.source, job.title_hint, job.location_hint or "")
    console.print(table)


@jobs_app.command("show")
def jobs_show(identifier: str = typer.Argument(help="Filename, stem, or job ID")) -> None:
    """Print one saved job description."""
    settings = get_settings()
    result = load_job_documents(settings.data_dir / "jobs")
    job = find_job(result, identifier)
    if job is None:
        console.print(f"[red]No unique job matches {identifier!r}.[/red]")
        raise typer.Exit(code=1)
    typer.echo(job.content)


@baseline_app.command("run")
def baseline_run(
    limit: Annotated[
        int | None,
        typer.Option(min=1, help="Process only the first N jobs."),
    ] = None,
) -> None:
    """Generate candidate, job-analysis, and match outputs without a framework."""
    try:
        summary = run_baseline(
            get_settings(),
            limit=limit,
            progress=lambda message: console.print(message),
        )
    except (BaselineError, ValueError) as error:
        console.print(f"[red]Baseline failed:[/red] {error}")
        raise typer.Exit(code=1) from error

    console.print(
        f"Completed {summary.completed_jobs} job(s); "
        f"{summary.failed_jobs} failed. Results: {summary.run_dir}"
    )
    if summary.failed_jobs:
        raise typer.Exit(code=1)


@langchain_app.command("run")
def langchain_run(
    limit: Annotated[
        int | None,
        typer.Option(min=1, help="Process only the first N jobs."),
    ] = None,
) -> None:
    """Run the deterministic LangChain workflow over saved jobs."""
    from importlib import import_module

    run_langchain_batch = import_module("frameworks.langchain.batch").run_langchain_batch

    try:
        summary = run_langchain_batch(
            get_settings(),
            limit=limit,
            progress=lambda message: console.print(message),
        )
    except Exception as error:
        console.print(f"[red]LangChain run failed:[/red] {error}")
        raise typer.Exit(code=1) from error

    console.print(
        f"Completed {summary.completed_jobs} job(s); "
        f"{summary.failed_jobs} failed. Results: {summary.run_dir}"
    )
    if summary.failed_jobs:
        raise typer.Exit(code=1)


@langchain_app.command("agent")
def langchain_agent(
    question: Annotated[
        str | None,
        typer.Argument(help="Question about locally saved jobs."),
    ] = None,
) -> None:
    """Ask the experimental LangChain tool-using agent about saved jobs."""
    from importlib import import_module

    agent_module = import_module("frameworks.langchain.agent")
    runner_module = import_module("frameworks.langchain.runner")

    settings = get_settings()
    prompt = question or typer.prompt("Question")
    agent = agent_module.create_job_agent(
        runner_module.create_chat_model(settings),
        settings,
    )

    try:
        result = agent.invoke(
            {"messages": [{"role": "user", "content": prompt}]},
            config={"recursion_limit": 6},
        )
    except Exception as error:
        console.print(f"[red]LangChain agent failed:[/red] {error}")
        raise typer.Exit(code=1) from error

    messages = result.get("messages", [])
    if not messages:
        console.print("[red]LangChain agent returned no messages.[/red]")
        raise typer.Exit(code=1)
    console.print(messages[-1].content)


if __name__ == "__main__":
    app()
