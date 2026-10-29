"""Command-line entry point for the local AI job hunter."""

import typer

app = typer.Typer(
    name="job-hunter",
    help="Run the local AI job-search assistant.",
    no_args_is_help=True,
)


@app.callback()
def main() -> None:
    """Run the local AI job-search assistant."""


@app.command()
def version() -> None:
    """Print the application version."""
    typer.echo("job-hunter 0.1.0")


if __name__ == "__main__":
    app()
