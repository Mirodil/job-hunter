"""Candidate profile domain models."""

from pydantic import Field, field_validator

from core.models.common import DomainModel, EvidenceRef, normalize_terms


class Experience(DomainModel):
    """One role or project from the candidate's documented history."""

    title: str = Field(min_length=1)
    company: str | None = None
    start_date: str | None = None
    end_date: str | None = None
    responsibilities: list[str] = Field(default_factory=list)
    achievements: list[str] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)
    evidence: list[EvidenceRef] = Field(default_factory=list)

    @field_validator("responsibilities", "achievements", "skills")
    @classmethod
    def normalize_lists(cls, values: list[str]) -> list[str]:
        return normalize_terms(values)


class CandidateProfile(DomainModel):
    """Structured candidate information extracted from owned documents."""

    target_roles: list[str] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)
    domains: list[str] = Field(default_factory=list)
    experience: list[Experience] = Field(default_factory=list)
    evidence: list[EvidenceRef] = Field(default_factory=list)

    @field_validator("target_roles", "skills", "domains")
    @classmethod
    def normalize_lists(cls, values: list[str]) -> list[str]:
        return normalize_terms(values)
