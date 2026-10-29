"""Tests for the bootstrap command-line interface."""

from typer.testing import CliRunner

from cli import app

runner = CliRunner()


def test_help_lists_application_description() -> None:
    result = runner.invoke(app, ["--help"])

    assert result.exit_code == 0
    assert "local AI job-search assistant" in result.stdout


def test_version() -> None:
    result = runner.invoke(app, ["version"])

    assert result.exit_code == 0
    assert result.stdout.strip() == "job-hunter 0.1.0"
