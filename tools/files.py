"""File-reading helpers for local candidate and job documents."""

from hashlib import sha256
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PyPdfError

SUPPORTED_DOCUMENT_SUFFIXES = {".csv", ".html", ".json", ".md", ".pdf", ".txt"}


def read_document(path: Path) -> str:
    """Read a supported local document and return nonempty text."""
    suffix = path.suffix.casefold()
    if suffix not in SUPPORTED_DOCUMENT_SUFFIXES:
        raise ValueError(f"unsupported document type: {suffix or '<none>'}")

    if suffix == ".pdf":
        try:
            content = "\n\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
        except PyPdfError as error:
            raise ValueError(f"could not read PDF: {error}") from error
    else:
        content = path.read_text(encoding="utf-8")

    content = content.strip()
    if not content:
        raise ValueError("document is empty")
    return content


def hash_content(content: str) -> str:
    """Return a stable hash for exact normalized document content."""
    normalized = content.replace("\r\n", "\n").strip()
    return sha256(normalized.encode("utf-8")).hexdigest()


def document_paths(directory: Path) -> list[Path]:
    """Return supported files in stable filename order."""
    if not directory.exists():
        return []
    return sorted(
        (
            path
            for path in directory.iterdir()
            if path.is_file() and path.suffix.casefold() in SUPPORTED_DOCUMENT_SUFFIXES
        ),
        key=lambda path: (len(path.stem), path.name.casefold()),
    )
