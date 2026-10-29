"""Shared validation primitives for domain models."""

from collections.abc import Iterable

from pydantic import BaseModel, ConfigDict, Field


class DomainModel(BaseModel):
    """Strict base model used at application and LLM boundaries."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )


class EvidenceRef(DomainModel):
    """A traceable excerpt from a candidate-owned source document."""

    source: str = Field(min_length=1)
    excerpt: str = Field(min_length=1)
    section: str | None = None


def normalize_terms(values: Iterable[str]) -> list[str]:
    """Strip and case-insensitively deduplicate terms while preserving order."""
    normalized: list[str] = []
    seen: set[str] = set()

    for value in values:
        term = value.strip()
        if not term:
            raise ValueError("list entries must not be blank")
        key = term.casefold()
        if key not in seen:
            normalized.append(term)
            seen.add(key)

    return normalized
