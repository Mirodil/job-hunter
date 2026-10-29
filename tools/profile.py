"""Load resume and optional profile documents from local storage."""

from pathlib import Path
from typing import Literal

from pydantic import Field

from core.models.common import DomainModel
from tools.files import document_paths, hash_content, read_document


class DocumentIssue(DomainModel):
    """A document that could not be loaded."""

    source: str
    error: str


class ProfileDocument(DomainModel):
    """One raw candidate-owned source document."""

    kind: Literal["resume", "profile"]
    source: str
    content_hash: str
    content: str = Field(min_length=1)


class ProfileLoadResult(DomainModel):
    """Candidate documents and nonfatal loading issues."""

    documents: list[ProfileDocument] = Field(default_factory=list)
    issues: list[DocumentIssue] = Field(default_factory=list)


def load_profile_documents(data_dir: Path) -> ProfileLoadResult:
    """Load resume and profile files without interpreting their contents."""
    documents: list[ProfileDocument] = []
    issues: list[DocumentIssue] = []

    for kind in ("resume", "profile"):
        directory = data_dir / kind
        for path in document_paths(directory):
            source = path.relative_to(data_dir).as_posix()
            try:
                content = read_document(path)
                documents.append(
                    ProfileDocument(
                        kind=kind,
                        source=source,
                        content_hash=hash_content(content),
                        content=content,
                    )
                )
            except (OSError, ValueError) as error:
                issues.append(DocumentIssue(source=source, error=str(error)))

    return ProfileLoadResult(documents=documents, issues=issues)
