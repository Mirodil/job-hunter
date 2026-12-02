"""Strands-specific structured output models."""

from typing import Self

from pydantic import Field, field_validator, model_validator

from core.models.common import DomainModel, normalize_terms
from core.models.match import Recommendation, SupportedClaim


class MatchAssessment(DomainModel):
    """Evidence-backed skill comparison produced by the matching agent."""

    job_id: str = Field(min_length=1)
    matching_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    strengths: list[str] = Field(default_factory=list)
    concerns: list[str] = Field(default_factory=list)
    supported_claims: list[SupportedClaim] = Field(default_factory=list)

    @field_validator("matching_skills", "missing_skills", "strengths", "concerns")
    @classmethod
    def normalize_lists(cls, values: list[str]) -> list[str]:
        return normalize_terms(values)

    @model_validator(mode="after")
    def require_evidence_for_matching_skills(self) -> Self:
        matching = {skill.casefold() for skill in self.matching_skills}
        supported = {claim.claim.casefold() for claim in self.supported_claims}
        missing_evidence = matching - supported
        if missing_evidence:
            claims = ", ".join(sorted(missing_evidence))
            raise ValueError(f"matching skills lack candidate evidence: {claims}")
        return self


class RecommendationDecision(DomainModel):
    """Final score and recommendation produced by the advisor agent."""

    score: int = Field(ge=0, le=100)
    reason: str = Field(min_length=1)
    recommendation: Recommendation
