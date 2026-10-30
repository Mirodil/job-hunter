"""Tests for baseline grounding rules."""

import pytest

from core.models.candidate import CandidateProfile, Experience
from core.models.common import EvidenceRef
from core.models.job import JobAnalysis, RequirementEvidence
from core.models.match import MatchResult, Recommendation, SupportedClaim
from evaluation.baseline import (
    validate_candidate_grounding,
    validate_job_grounding,
    validate_match_grounding,
)
from tools.job_search import JobDocument
from tools.profile import ProfileDocument

RESUME_EVIDENCE = EvidenceRef(
    source="resume/resume.md",
    excerpt="Built event-driven services with Kafka.",
)


def candidate_document() -> ProfileDocument:
    return ProfileDocument(
        kind="resume",
        source="resume/resume.md",
        content_hash="candidate-hash",
        content="Senior Engineer\nBuilt event-driven services with Kafka.",
    )


def candidate_profile() -> CandidateProfile:
    return CandidateProfile(
        target_roles=["Senior Engineer"],
        skills=["Kafka"],
        experience=[
            Experience(
                title="Senior Engineer",
                skills=["Kafka"],
                evidence=[RESUME_EVIDENCE],
            )
        ],
    )


def job_document() -> JobDocument:
    return JobDocument(
        job_id="job-1",
        source="1.md",
        title_hint="Staff Engineer",
        content_hash="job-hash",
        content="Staff Engineer\nKafka experience is required.",
    )


def job_analysis() -> JobAnalysis:
    return JobAnalysis(
        job_id="job-1",
        required_skills=["Kafka"],
        evidence=[
            RequirementEvidence(
                requirement="Kafka",
                excerpt="Kafka experience is required.",
            )
        ],
    )


def test_candidate_grounding_accepts_source_backed_profile() -> None:
    validate_candidate_grounding(candidate_profile(), [candidate_document()])


def test_candidate_grounding_rejects_skill_absent_from_sources() -> None:
    profile = candidate_profile().model_copy(update={"skills": ["Go"]})

    with pytest.raises(ValueError, match="candidate skill is absent"):
        validate_candidate_grounding(profile, [candidate_document()])


def test_job_grounding_requires_evidence_for_each_skill() -> None:
    analysis = job_analysis().model_copy(update={"evidence": []})

    with pytest.raises(ValueError, match="job skills lack evidence"):
        validate_job_grounding(analysis, job_document())


def test_match_grounding_accepts_carried_candidate_evidence() -> None:
    match = MatchResult(
        job_id="job-1",
        score=80,
        matching_skills=["Kafka"],
        reason="The candidate has directly relevant experience.",
        recommendation=Recommendation.APPLY,
        supported_claims=[SupportedClaim(claim="Kafka", evidence=[RESUME_EVIDENCE])],
    )

    validate_match_grounding(match, candidate_profile(), job_analysis())


def test_match_grounding_rejects_inconsistent_recommendation() -> None:
    match = MatchResult(
        job_id="job-1",
        score=80,
        reason="The score and recommendation disagree.",
        recommendation=Recommendation.SKIP,
    )

    with pytest.raises(ValueError, match="does not match score thresholds"):
        validate_match_grounding(match, candidate_profile(), job_analysis())


def test_match_grounding_requires_every_job_skill_to_be_classified() -> None:
    match = MatchResult(
        job_id="job-1",
        score=40,
        reason="No skills were classified.",
        recommendation=Recommendation.SKIP,
    )

    with pytest.raises(ValueError, match="job skills were not classified"):
        validate_match_grounding(match, candidate_profile(), job_analysis())
