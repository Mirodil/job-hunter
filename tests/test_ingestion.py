"""Unit tests for file-based application input loading."""

import json
from pathlib import Path

from storage.artifacts import write_json_artifact
from tools.job_search import find_job, load_job_documents
from tools.profile import load_profile_documents


def test_profile_loader_reads_resume_and_optional_profile(tmp_path: Path) -> None:
    (tmp_path / "resume").mkdir()
    (tmp_path / "profile").mkdir()
    (tmp_path / "resume/resume.md").write_text("Experienced engineer", encoding="utf-8")
    (tmp_path / "profile/linkedin.txt").write_text("Additional history", encoding="utf-8")

    result = load_profile_documents(tmp_path)

    assert [document.kind for document in result.documents] == ["resume", "profile"]
    assert [document.source for document in result.documents] == [
        "resume/resume.md",
        "profile/linkedin.txt",
    ]
    assert not result.issues


def test_profile_loader_records_empty_documents_as_issues(tmp_path: Path) -> None:
    (tmp_path / "resume").mkdir()
    (tmp_path / "resume/empty.md").write_text("", encoding="utf-8")

    result = load_profile_documents(tmp_path)

    assert not result.documents
    assert result.issues[0].source == "resume/empty.md"
    assert result.issues[0].error == "document is empty"


def test_job_loader_extracts_hints_and_deduplicates_content(tmp_path: Path) -> None:
    content = "Staff Engineer\nSeattle, WA\n\nBuild reliable systems."
    (tmp_path / "1.md").write_text(content, encoding="utf-8")
    (tmp_path / "2.md").write_text(content, encoding="utf-8")
    (tmp_path / "3.md").write_text(
        "Senior Engineer\nRemote\n\nDesign APIs.",
        encoding="utf-8",
    )

    result = load_job_documents(tmp_path)

    assert len(result.jobs) == 2
    assert result.duplicates == ["2.md"]
    assert result.jobs[0].title_hint == "Staff Engineer"
    assert result.jobs[0].location_hint == "Seattle, WA"
    assert find_job(result, "1") == result.jobs[0]
    assert find_job(result, result.jobs[0].job_id[:8]) == result.jobs[0]


def test_json_artifact_writer_creates_parent_and_replaces_content(tmp_path: Path) -> None:
    output = tmp_path / "nested/artifact.json"

    write_json_artifact(output, {"count": 1})
    write_json_artifact(output, {"count": 2})

    assert json.loads(output.read_text(encoding="utf-8")) == {"count": 2}
    assert not output.with_suffix(".json.tmp").exists()
