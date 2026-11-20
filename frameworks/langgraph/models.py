"""LangGraph model module."""

from typing import Literal
from pydantic import Field, model_validator
from core.models.common import DomainModel
from core.models.match import SupportedClaim
from core.models.candidate import CandidateProfile
from core.models.job import JobAnalysis
from core.models.match import Recommendation

class MatchAssessment(DomainModel):
    job_id: str
    matching_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    strengths: list[str] = Field(default_factory=list)
    concerns: list[str] = Field(default_factory=list)
    supported_claims: list[SupportedClaim] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate(self):
        if len(self.matching_skills) != len(set(self.matching_skills)):
            raise ValueError("Every analyzed matching skill must appear exactly once.")
        if len(self.missing_skills) != len(set(self.missing_skills)):
                    raise ValueError("Every analyzed missing skill must appear exactly once.")

        return self
        

class HumanReview(DomainModel):
    decision: Literal["approve", "reject", "needs_more_info"]
    notes: str = ""

class RecommendationDecision(DomainModel):
    score: int = Field(ge=0, le=100)
    reason: str = Field(min_length=1)
    recommendation: Recommendation


def _key(value: str) -> str:
    return " ".join(value.casefold().split())


def validate_assessment(
    assessment: MatchAssessment,
    candidate: CandidateProfile,
    analysis: JobAnalysis,
) -> None:
    
    if assessment.job_id != analysis.job_id:
        raise ValueError("Job ID in assessment does not match job ID in analysis")

    expected = {
        _key(skill)
        for skill in (*analysis.required_skills, *analysis.preferred_skills)
    }

    matching_list = [_key(skill) for skill in assessment.matching_skills]
    missing_list = [_key(skill) for skill in assessment.missing_skills]

    # No duplicates
    if len(matching_list) != len(set(matching_list)):
        raise ValueError("matching_skills contains duplicates")
    if len(missing_list) != len(set(missing_list)):
        raise ValueError("missing_skills contains duplicates")

    matching = set(matching_list)
    missing = set(missing_list)

    # No overlap
    overlap = matching & missing
    if overlap:
        raise ValueError(f"Skills classified twice: {sorted(overlap)}")

    # No unknown skills
    unknown = (matching | missing) - expected
    if unknown:
        raise ValueError(f"Unknown classified skills: {sorted(unknown)}")

    # Every analyzed skill appears once
    unclassified = expected - matching - missing
    if unclassified:
        raise ValueError(f"Unclassified skills: {sorted(unclassified)}")

    # Every matching skill has exactly one SupportedClaim
    claim_keys = [_key(item.claim) for item in assessment.supported_claims]
    if len(claim_keys) != len(set(claim_keys)):
        raise ValueError("supported_claims contains duplicate claims")

    if set(claim_keys) != matching:
        raise ValueError("SupportedClaim entries must exactly match matching_skills")

    # Build valid candidate evidence references
    valid_evidence = {
        (evidence.source, _key(evidence.excerpt))
        for evidence in candidate.evidence
    }

    for experience in candidate.experience:
        sources = {evidence.source for evidence in experience.evidence}

        valid_evidence.update(
            (evidence.source, _key(evidence.excerpt))
            for evidence in experience.evidence
        )

        # Responsibilities and achievements are also candidate-profile facts.
        valid_evidence.update(
            (source, _key(statement))
            for source in sources
            for statement in (
                *experience.responsibilities,
                *experience.achievements,
            )
        )

    for claim in assessment.supported_claims:
        for evidence in claim.evidence:
            reference = (evidence.source, _key(evidence.excerpt))
            if reference not in valid_evidence:
                raise ValueError(
                    f"Evidence for {claim.claim!r} does not exist "
                    "in the candidate profile"
                )