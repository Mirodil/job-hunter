"""Load and deduplicate saved job descriptions."""

from pathlib import Path

from pydantic import Field

from core.models.common import DomainModel
from tools.files import document_paths, hash_content, read_document
from tools.profile import DocumentIssue


class JobDocument(DomainModel):
    """One raw job document awaiting LLM analysis."""

    job_id: str
    source: str
    title_hint: str
    location_hint: str | None = None
    content_hash: str
    content: str = Field(min_length=1)


class JobLoadResult(DomainModel):
    """Unique jobs and nonfatal loading issues."""

    jobs: list[JobDocument] = Field(default_factory=list)
    issues: list[DocumentIssue] = Field(default_factory=list)
    duplicates: list[str] = Field(default_factory=list)


def _metadata_hints(content: str) -> tuple[str, str | None]:
    lines = [line.strip() for line in content.splitlines() if line.strip()]
    title = lines[0] if lines else "Untitled job"
    location = lines[1] if len(lines) > 1 else None
    return title, location


def load_job_documents(jobs_dir: Path) -> JobLoadResult:
    """Load each saved job once, deduplicating exact content."""
    jobs: list[JobDocument] = []
    issues: list[DocumentIssue] = []
    duplicates: list[str] = []
    seen_hashes: set[str] = set()

    for path in document_paths(jobs_dir):
        source = path.name
        try:
            content = read_document(path)
            content_hash = hash_content(content)
            if content_hash in seen_hashes:
                duplicates.append(source)
                continue

            title, location = _metadata_hints(content)
            jobs.append(
                JobDocument(
                    job_id=content_hash[:16],
                    source=source,
                    title_hint=title,
                    location_hint=location,
                    content_hash=content_hash,
                    content=content,
                )
            )
            seen_hashes.add(content_hash)
        except (OSError, ValueError) as error:
            issues.append(DocumentIssue(source=source, error=str(error)))

    return JobLoadResult(jobs=jobs, issues=issues, duplicates=duplicates)


def find_job(result: JobLoadResult, identifier: str) -> JobDocument | None:
    """Find a job by filename, stem, full ID, or unique ID prefix."""
    matches = [
        job
        for job in result.jobs
        if identifier in {job.source, Path(job.source).stem, job.job_id}
        or job.job_id.startswith(identifier)
    ]
    return matches[0] if len(matches) == 1 else None
