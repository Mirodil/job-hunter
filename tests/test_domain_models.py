"""Unit tests for shared domain contracts."""

import pytest
from pydantic import ValidationError

from core.models.candidate import CandidateProfile, Experience
from core.models.common import EvidenceRef
from core.models.job import Job, JobAnalysis
from core.models.match import MatchResult, Recommendation, SupportedClaim


def test_candidate_profile_normalizes_repeated_terms() -> None:
    profile = CandidateProfile(
        target_roles=[" Staff Engineer ", "staff engineer"],
        skills=["Python", " python ", "Kafka"],
        domains=["Distributed Systems"],
        experience=[Experience(title="Senior Engineer", skills=["Kafka", "kafka"])],
    )

    assert profile.target_roles == ["Staff Engineer"]
    assert profile.skills == ["Python", "Kafka"]
    assert profile.experience[0].skills == ["Kafka"]


def test_blank_list_entries_are_rejected() -> None:
    with pytest.raises(ValidationError, match="must not be blank"):
        CandidateProfile(skills=["Python", " "])


def test_job_id_is_stable_for_identical_content() -> None:
    values = {
        "company": "Example",
        "title": "Staff Engineer",
        "location": "Remote",
        "description": "Design distributed systems.",
    }

    first = Job(**values)
    second = Job(**values)

    assert first.job_id == second.job_id
    assert first.job_id is not None


def test_job_analysis_normalizes_requirements() -> None:
    analysis = JobAnalysis(
        required_skills=["Kafka", " kafka "],
        responsibilities=["Lead architecture"],
    )

    assert analysis.required_skills == ["Kafka"]


def test_match_result_accepts_evidence_backed_claims() -> None:
    evidence = EvidenceRef(
        source="resume.md",
        section="Experience",
        excerpt="Designed event-driven systems using Kafka.",
    )

    result = MatchResult(
        score=85,
        matching_skills=["Kafka"],
        strengths=["Event-driven architecture"],
        reason="The candidate has directly relevant platform experience.",
        recommendation=Recommendation.APPLY,
        supported_claims=[
            SupportedClaim(claim="Kafka", evidence=[evidence]),
            SupportedClaim(claim="Event-driven architecture", evidence=[evidence]),
        ],
    )

    assert result.recommendation is Recommendation.APPLY


def test_match_result_rejects_unsupported_positive_claims() -> None:
    with pytest.raises(ValidationError, match="matching skills lack candidate evidence"):
        MatchResult(
            score=80,
            matching_skills=["Go"],
            reason="The candidate appears to know Go.",
            recommendation=Recommendation.APPLY,
        )


@pytest.mark.parametrize("score", [-1, 101])
def test_match_score_must_be_between_zero_and_one_hundred(score: int) -> None:
    with pytest.raises(ValidationError):
        MatchResult(
            score=score,
            reason="Out-of-range score.",
            recommendation=Recommendation.SKIP,
        )


def test_models_reject_unexpected_fields() -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        Job.model_validate(
            {
                "company": "Example",
                "title": "Engineer",
                "description": "Build systems.",
                "unexpected": True,
            }
        )
