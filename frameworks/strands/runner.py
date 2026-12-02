"""Strands job-search workflow runner."""

import asyncio
from dataclasses import dataclass

from strands import Agent
from strands.models.llamacpp import LlamaCppModel
from strands.types.exceptions import StructuredOutputException

from core.models.candidate import CandidateProfile
from core.models.job import JobAnalysis
from core.models.match import MatchResult
from core.prompts.candidate import SYSTEM_PROMPT as CANDIDATE_SYSTEM_PROMPT
from core.prompts.candidate import candidate_prompt
from core.prompts.job_analysis import SYSTEM_PROMPT as JOB_ANALYSIS_SYSTEM_PROMPT
from core.prompts.job_analysis import job_analysis_prompt
from core.prompts.matching import SYSTEM_PROMPT as MATCHING_SYSTEM_PROMPT
from core.prompts.matching import matching_prompt
from evaluation.baseline import (
    validate_candidate_grounding,
    validate_job_grounding,
    validate_match_grounding,
)
from tools.job_search import JobDocument
from tools.profile import ProfileDocument


@dataclass(frozen=True)
class StructuredResult[T]:
    """Validated value plus the native Strands result and metrics."""

    value: T
    raw: dict[str, object]
    metrics: dict[str, object]


@dataclass(frozen=True)
class StrandsJobRunResult:
    """Validated artifacts from analyzing and matching one job."""

    analysis: JobAnalysis
    matching: MatchResult
    analysis_raw: dict[str, object]
    matching_raw: dict[str, object]
    metrics: dict[str, object]


def extract_candidate(
    model: LlamaCppModel,
    documents: list[ProfileDocument],
    *,
    max_retries: int = 2,
) -> StructuredResult[CandidateProfile]:
    """Extract and validate a grounded candidate profile."""
    return asyncio.run(extract_candidate_async(model, documents, max_retries=max_retries))


async def extract_candidate_async(
    model: LlamaCppModel,
    documents: list[ProfileDocument],
    *,
    max_retries: int = 2,
) -> StructuredResult[CandidateProfile]:
    """Extract a candidate while keeping retries on one event loop."""
    correction: str | None = None
    last_error: Exception | None = None

    for _ in range(max_retries + 1):
        agent = Agent(
            model=model,
            system_prompt=CANDIDATE_SYSTEM_PROMPT,
            callback_handler=None,
        )
        prompt = f"{candidate_prompt(documents, correction=correction)}\n\n/no_think"

        try:
            result = await agent.invoke_async(
                prompt,
                structured_output_model=CandidateProfile,
                limits={
                    "turns": 4,
                    "structured_output_attempts": 2,
                },
            )
            profile = result.structured_output
            if not isinstance(profile, CandidateProfile):
                raise TypeError(
                    f"Strands did not return CandidateProfile (stop reason: {result.stop_reason})"
                )

            validate_candidate_grounding(profile, documents)
            return StructuredResult(
                value=profile,
                raw=result.to_dict(),
                metrics=result.metrics.get_summary(),
            )
        except (StructuredOutputException, TypeError, ValueError) as error:
            last_error = error
            correction = str(error)

    raise ValueError(
        f"Candidate extraction failed after {max_retries + 1} attempts"
    ) from last_error


def analyze_job(
    model: LlamaCppModel,
    job: JobDocument,
    *,
    max_retries: int = 2,
) -> StructuredResult[JobAnalysis]:
    """Analyze one saved job description and validate its grounded requirements."""
    return asyncio.run(analyze_job_async(model, job, max_retries=max_retries))


async def analyze_job_async(
    model: LlamaCppModel,
    job: JobDocument,
    *,
    max_retries: int = 2,
) -> StructuredResult[JobAnalysis]:
    """Analyze one job while keeping retries on one event loop."""
    correction: str | None = None
    last_error: Exception | None = None

    for _ in range(max_retries + 1):
        agent = Agent(
            model=model,
            system_prompt=JOB_ANALYSIS_SYSTEM_PROMPT,
            callback_handler=None,
        )
        prompt = f"{job_analysis_prompt(job, correction=correction)}\n\n/no_think"

        try:
            result = await agent.invoke_async(
                prompt,
                structured_output_model=JobAnalysis,
                limits={
                    "turns": 4,
                    "structured_output_attempts": 2,
                },
            )
            analysis = result.structured_output
            if not isinstance(analysis, JobAnalysis):
                raise TypeError(
                    f"Strands did not return JobAnalysis (stop reason: {result.stop_reason})"
                )

            validate_job_grounding(analysis, job)
            return StructuredResult(
                value=analysis,
                raw=result.to_dict(),
                metrics=result.metrics.get_summary(),
            )
        except (StructuredOutputException, TypeError, ValueError) as error:
            last_error = error
            correction = str(error)

    raise ValueError(f"Job analysis failed after {max_retries + 1} attempts") from last_error


def match_job(
    model: LlamaCppModel,
    candidate: CandidateProfile,
    analysis: JobAnalysis,
    *,
    max_retries: int = 2,
) -> StructuredResult[MatchResult]:
    """Compare a candidate with an analyzed job and validate the result."""
    return asyncio.run(match_job_async(model, candidate, analysis, max_retries=max_retries))


async def match_job_async(
    model: LlamaCppModel,
    candidate: CandidateProfile,
    analysis: JobAnalysis,
    *,
    max_retries: int = 2,
) -> StructuredResult[MatchResult]:
    """Match a candidate to one job while keeping retries on one event loop."""
    correction: str | None = None
    last_error: Exception | None = None

    for _ in range(max_retries + 1):
        agent = Agent(
            model=model,
            system_prompt=MATCHING_SYSTEM_PROMPT,
            callback_handler=None,
        )
        prompt = f"{matching_prompt(candidate, analysis, correction=correction)}\n\n/no_think"

        try:
            result = await agent.invoke_async(
                prompt,
                structured_output_model=MatchResult,
                limits={
                    "turns": 4,
                    "structured_output_attempts": 2,
                },
            )
            matching = result.structured_output
            if not isinstance(matching, MatchResult):
                raise TypeError(
                    f"Strands did not return MatchResult (stop reason: {result.stop_reason})"
                )

            validate_match_grounding(matching, candidate, analysis)
            return StructuredResult(
                value=matching,
                raw=result.to_dict(),
                metrics=result.metrics.get_summary(),
            )
        except (StructuredOutputException, TypeError, ValueError) as error:
            last_error = error
            correction = str(error)

    raise ValueError(f"Matching failed after {max_retries + 1} attempts") from last_error


def run_job(
    model: LlamaCppModel,
    candidate: CandidateProfile,
    job: JobDocument,
    *,
    max_retries: int = 2,
) -> StrandsJobRunResult:
    """Analyze and match one job without crossing event-loop boundaries."""
    return asyncio.run(run_job_async(model, candidate, job, max_retries=max_retries))


async def run_job_async(
    model: LlamaCppModel,
    candidate: CandidateProfile,
    job: JobDocument,
    *,
    max_retries: int = 2,
) -> StrandsJobRunResult:
    """Analyze then match one job in the same event loop."""
    analysis_result = await analyze_job_async(model, job, max_retries=max_retries)
    matching_result = await match_job_async(
        model,
        candidate,
        analysis_result.value,
        max_retries=max_retries,
    )
    return StrandsJobRunResult(
        analysis=analysis_result.value,
        matching=matching_result.value,
        analysis_raw=analysis_result.raw,
        matching_raw=matching_result.raw,
        metrics={
            "analysis": analysis_result.metrics,
            "matching": matching_result.metrics,
        },
    )
