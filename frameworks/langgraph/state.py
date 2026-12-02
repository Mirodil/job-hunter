"""Defines the state and context for the job graph framework."""

from dataclasses import dataclass
from typing import TypedDict

from langchain_openai import ChatOpenAI

from core.models.candidate import CandidateProfile
from core.models.job import JobAnalysis
from core.models.match import MatchResult
from frameworks.langgraph.models import HumanReview, MatchAssessment
from tools.job_search import JobDocument


class JobGraphState(TypedDict, total=False):
    candidate: CandidateProfile
    job: JobDocument
    analysis: JobAnalysis
    assessment: MatchAssessment
    result: MatchResult
    human_review: HumanReview
    revision_notes: str
    error: str


@dataclass(frozen=True)
class GraphContext:
    llm: ChatOpenAI
    max_retries: int
