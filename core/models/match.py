"""Candidate-to-job match domain models."""

from enum import StrEnum
from typing import Self

from pydantic import Field, field_validator, model_validator

from core.models.common import DomainModel, EvidenceRef, normalize_terms


class Recommendation(StrEnum):
    """Allowed job-match decisions."""

    APPLY = "APPLY"
    MAYBE = "MAYBE"
    SKIP = "SKIP"


class SupportedClaim(DomainModel):
    """A match claim grounded in candidate-owned evidence."""

    claim: str = Field(min_length=1)
    evidence: list[EvidenceRef] = Field(min_length=1)


class MatchResult(DomainModel):
    """A validated assessment of a candidate against one job."""

    job_id: str | None = None
    score: int = Field(ge=0, le=100)
    matching_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    strengths: list[str] = Field(default_factory=list)
    concerns: list[str] = Field(default_factory=list)
    reason: str = Field(min_length=1)
    recommendation: Recommendation
    supported_claims: list[SupportedClaim] = Field(default_factory=list)

    @field_validator("matching_skills", "missing_skills", "strengths", "concerns")
    @classmethod
    def normalize_lists(cls, values: list[str]) -> list[str]:
        return normalize_terms(values)

    @model_validator(mode="after")
    def require_evidence_for_positive_claims(self) -> Self:
        positive_claims = {claim.casefold() for claim in (*self.matching_skills, *self.strengths)}
        supported = {item.claim.casefold() for item in self.supported_claims}
        unsupported = positive_claims - supported
        if unsupported:
            claims = ", ".join(sorted(unsupported))
            raise ValueError(f"positive claims lack candidate evidence: {claims}")
        return self
