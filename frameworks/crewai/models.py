"""CrewAI-specific intermediate workflow models."""

from typing import Self

from pydantic import Field, field_validator, model_validator

from core.models.common import DomainModel, normalize_terms
from core.models.match import SupportedClaim


class MatchAssessment(DomainModel):
    """Evidence-backed comparison produced before the final recommendation."""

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
        positive_claims = {claim.casefold() for claim in self.matching_skills}
        supported = {item.claim.casefold() for item in self.supported_claims}
        unsupported = positive_claims - supported
        if unsupported:
            claims = ", ".join(sorted(unsupported))
            raise ValueError(f"matching skills lack candidate evidence: {claims}")
        return self
