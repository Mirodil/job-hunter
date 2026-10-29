"""Job description and analysis domain models."""

from hashlib import sha256
from typing import Self

from pydantic import Field, field_validator, model_validator

from core.models.common import DomainModel, normalize_terms


class Job(DomainModel):
    """A normalized job description."""

    company: str = Field(min_length=1)
    title: str = Field(min_length=1)
    location: str | None = None
    description: str = Field(min_length=1)
    source: str | None = None
    job_id: str | None = None

    @model_validator(mode="after")
    def assign_stable_id(self) -> Self:
        if self.job_id is None:
            canonical = "\x1f".join(
                (
                    self.company.casefold(),
                    self.title.casefold(),
                    (self.location or "").casefold(),
                    self.description,
                )
            )
            object.__setattr__(self, "job_id", sha256(canonical.encode()).hexdigest()[:16])
        return self


class RequirementEvidence(DomainModel):
    """Text from the job description supporting an analyzed requirement."""

    requirement: str = Field(min_length=1)
    excerpt: str = Field(min_length=1)


class JobAnalysis(DomainModel):
    """Structured requirements extracted from a job description."""

    job_id: str | None = None
    required_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)
    responsibilities: list[str] = Field(default_factory=list)
    experience_requirements: list[str] = Field(default_factory=list)
    leadership_expectations: list[str] = Field(default_factory=list)
    evidence: list[RequirementEvidence] = Field(default_factory=list)

    @field_validator(
        "required_skills",
        "preferred_skills",
        "responsibilities",
        "experience_requirements",
        "leadership_expectations",
    )
    @classmethod
    def normalize_lists(cls, values: list[str]) -> list[str]:
        return normalize_terms(values)
