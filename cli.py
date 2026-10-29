"""Command-line entry point for the local AI job hunter."""

import typer
from rich.console import Console
from rich.table import Table

from core.config import get_settings
from tools.doctor import run_doctor

app = typer.Typer(
    name="job-hunter",
    help="Run the local AI job-search assistant.",
    no_args_is_help=True,
)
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


if __name__ == "__main__":
    app()
