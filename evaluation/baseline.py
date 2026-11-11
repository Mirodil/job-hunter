"""Direct llama.cpp baseline for the shared extraction and matching tasks."""

import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import httpx
from pydantic import BaseModel

from core.config import Settings
from core.models.candidate import CandidateProfile
from core.models.common import EvidenceRef
from core.models.job import JobAnalysis
from core.models.match import MatchResult, Recommendation
from core.prompts.candidate import (
    PROMPT_VERSION as CANDIDATE_PROMPT_VERSION,
)
from core.prompts.candidate import (
    SYSTEM_PROMPT as CANDIDATE_SYSTEM_PROMPT,
)
from core.prompts.candidate import candidate_prompt
from core.prompts.job_analysis import (
    PROMPT_VERSION as JOB_ANALYSIS_PROMPT_VERSION,
)
from core.prompts.job_analysis import (
    SYSTEM_PROMPT as JOB_ANALYSIS_SYSTEM_PROMPT,
)
from core.prompts.job_analysis import job_analysis_prompt
from core.prompts.matching import PROMPT_VERSION as MATCHING_PROMPT_VERSION
from core.prompts.matching import SYSTEM_PROMPT as MATCHING_SYSTEM_PROMPT
from core.prompts.matching import matching_prompt
from storage.artifacts import write_json_artifact
from tools.job_search import JobDocument, load_job_documents
from tools.profile import ProfileDocument, load_profile_documents


class BaselineError(RuntimeError):
    """Raised after all structured-output attempts fail."""

    def __init__(self, message: str, attempts: list[dict[str, object]]) -> None:
        super().__init__(message)
        self.attempts = attempts


@dataclass(frozen=True)
class StructuredCall[ModelT: BaseModel]:
    """Validated output plus raw attempts for local debugging."""

    value: ModelT
    attempts: list[dict[str, object]]


@dataclass(frozen=True)
class BaselineSummary:
    """Result of one baseline matrix run."""

    run_dir: Path
    completed_jobs: int
    failed_jobs: int


def _normalized_text(value: str) -> str:
    return re.sub(r"[\s._/‐‑‒–—-]+", "", value.casefold())


def _assert_excerpt(evidence: EvidenceRef, sources: dict[str, str]) -> None:
    content = sources.get(evidence.source)
    if content is None:
        raise ValueError(f"unknown evidence source: {evidence.source}")
    if _normalized_text(evidence.excerpt) not in _normalized_text(content):
        raise ValueError(f"evidence excerpt is absent from {evidence.source}")


def validate_candidate_grounding(
    profile: CandidateProfile,
    documents: list[ProfileDocument],
) -> None:
    """Ensure candidate facts remain traceable to local documents."""
    if not profile.experience:
        raise ValueError("candidate profile must include documented experience")

    sources = {document.source: document.content for document in documents}
    corpus = _normalized_text("\n".join(sources.values()))
    for skill in profile.skills:
        if _normalized_text(skill) not in corpus:
            raise ValueError(f"candidate skill is absent from source documents: {skill}")

    for evidence in profile.evidence:
        _assert_excerpt(evidence, sources)
    for experience in profile.experience:
        if not experience.evidence:
            raise ValueError(f"experience lacks evidence: {experience.title}")
        for evidence in experience.evidence:
            _assert_excerpt(evidence, sources)


def validate_job_grounding(analysis: JobAnalysis, job: JobDocument) -> None:
    """Ensure analyzed skills and excerpts originate in the job text."""
    if analysis.job_id != job.job_id:
        raise ValueError("job analysis changed the supplied job ID")

    supported = {item.requirement.casefold() for item in analysis.evidence}
    required = {
        skill.casefold() for skill in (*analysis.required_skills, *analysis.preferred_skills)
    }
    missing = required - supported
    if missing:
        raise ValueError(f"job skills lack evidence: {', '.join(sorted(missing))}")

    content = _normalized_text(job.content)
    for item in analysis.evidence:
        if _normalized_text(item.excerpt) not in content:
            raise ValueError(f"job evidence excerpt is absent: {item.requirement}")


def validate_match_grounding(
    match: MatchResult,
    profile: CandidateProfile,
    analysis: JobAnalysis,
) -> None:
    """Ensure match evidence was carried through the candidate profile."""
    if match.job_id != analysis.job_id:
        raise ValueError("match result changed the supplied job ID")

    expected_recommendation = (
        Recommendation.APPLY
        if match.score >= 75
        else Recommendation.MAYBE
        if match.score >= 50
        else Recommendation.SKIP
    )
    if match.recommendation is not expected_recommendation:
        raise ValueError("recommendation does not match score thresholds")

    analyzed_skills = {
        skill.casefold() for skill in (*analysis.required_skills, *analysis.preferred_skills)
    }
    matching_skills = {skill.casefold() for skill in match.matching_skills}
    missing_skills = {skill.casefold() for skill in match.missing_skills}
    overlap = matching_skills & missing_skills
    if overlap:
        raise ValueError(f"skills classified as both matching and missing: {sorted(overlap)}")
    unknown = (matching_skills | missing_skills) - analyzed_skills
    if unknown:
        raise ValueError(f"match classified unknown job skills: {sorted(unknown)}")
    unclassified = analyzed_skills - matching_skills - missing_skills
    if unclassified:
        raise ValueError(f"job skills were not classified: {sorted(unclassified)}")

    profile_evidence = {
        (evidence.source, _normalized_text(evidence.excerpt)) for evidence in profile.evidence
    }
    profile_evidence.update(
        (evidence.source, _normalized_text(evidence.excerpt))
        for experience in profile.experience
        for evidence in experience.evidence
    )
    profile_sources = {source for source, _ in profile_evidence}
    profile_evidence.update(
        (source, _normalized_text(skill)) for source in profile_sources for skill in profile.skills
    )
    for experience in profile.experience:
        experience_sources = {evidence.source for evidence in experience.evidence}
        profile_evidence.update(
            (source, _normalized_text(statement))
            for source in experience_sources
            for statement in (*experience.responsibilities, *experience.achievements)
        )
    for supported_claim in match.supported_claims:
        for evidence in supported_claim.evidence:
            key = (evidence.source, _normalized_text(evidence.excerpt))
            if key not in profile_evidence:
                raise ValueError(
                    f"match evidence was not carried through the profile: {supported_claim.claim}"
                )


def _response_content(payload: dict[str, Any]) -> str:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("response does not contain choices")
    choice = choices[0]
    if not isinstance(choice, dict):
        raise ValueError("response choice has an invalid shape")
    message = choice.get("message")
    if not isinstance(message, dict) or not isinstance(message.get("content"), str):
        raise ValueError("response does not contain text content")
    return cast(str, message["content"])


def _structured_call[ModelT: BaseModel](
    client: httpx.Client,
    settings: Settings,
    output_type: type[ModelT],
    system_prompt: str,
    prompt_builder: Callable[[str | None], str],
    validator: Callable[[ModelT], None],
    max_tokens: int,
) -> StructuredCall[ModelT]:
    attempts: list[dict[str, object]] = []
    correction: str | None = None

    for attempt_number in range(1, settings.llm_max_retries + 2):
        payload: dict[str, Any] | None = None
        try:
            response = client.post(
                f"{settings.api_base_url}/chat/completions",
                json={
                    "model": settings.llama_cpp_model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt_builder(correction)},
                    ],
                    "temperature": settings.llm_temperature,
                    "seed": settings.llm_seed,
                    "max_tokens": min(settings.llm_max_tokens, max_tokens),
                    "chat_template_kwargs": {"enable_thinking": settings.llm_enable_thinking},
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {
                            "name": output_type.__name__,
                            "strict": True,
                            "schema": output_type.model_json_schema(),
                        },
                    },
                },
            )
            response.raise_for_status()
            payload = cast(dict[str, Any], response.json())
            value = output_type.model_validate_json(_response_content(payload))
            validator(value)
            attempts.append({"attempt": attempt_number, "response": payload})
            return StructuredCall(value=value, attempts=attempts)
        except Exception as error:
            correction = str(error)[:2000]
            attempt_record: dict[str, object] = {
                "attempt": attempt_number,
                "error": correction,
            }
            if payload is not None:
                attempt_record["response"] = payload
            attempts.append(attempt_record)

    raise BaselineError(correction or "structured output failed", attempts)


def _headers(settings: Settings) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if settings.llama_cpp_api_key:
        headers["Authorization"] = f"Bearer {settings.llama_cpp_api_key}"
    return headers


def _write_call[ModelT: BaseModel](
    run_path: Path,
    name: str,
    call: StructuredCall[ModelT],
) -> None:
    write_json_artifact(
        run_path / f"{name}.json",
        call.value.model_dump(mode="json"),
    )
    write_json_artifact(run_path / f"{name}_raw.json", {"attempts": call.attempts})


def _new_run_dir(settings: Settings) -> Path:
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    return settings.results_dir / "baseline" / run_id


def run_baseline(
    settings: Settings,
    *,
    limit: int | None = None,
    progress: Callable[[str], None] | None = None,
) -> BaselineSummary:
    """Run the direct llama.cpp baseline over local candidate and job inputs."""
    profile_inputs = load_profile_documents(settings.data_dir)
    job_inputs = load_job_documents(settings.data_dir / "jobs")
    if not profile_inputs.documents:
        raise ValueError("no candidate documents were loaded")
    if not job_inputs.jobs:
        raise ValueError("no job documents were loaded")

    jobs = job_inputs.jobs[:limit] if limit is not None else job_inputs.jobs
    run_dir = _new_run_dir(settings)
    write_json_artifact(
        run_dir / "run.json",
        {
            "model": settings.llama_cpp_model,
            "prompt_versions": {
                "candidate": CANDIDATE_PROMPT_VERSION,
                "job_analysis": JOB_ANALYSIS_PROMPT_VERSION,
                "matching": MATCHING_PROMPT_VERSION,
            },
            "candidate_inputs": [
                document.model_dump(exclude={"content"}) for document in profile_inputs.documents
            ],
            "job_inputs": [job.model_dump(exclude={"content"}) for job in jobs],
        },
    )

    with httpx.Client(
        headers=_headers(settings),
        timeout=settings.llm_timeout_seconds,
    ) as client:
        if progress:
            progress("Extracting candidate profile")
        try:
            candidate_call = _structured_call(
                client,
                settings,
                CandidateProfile,
                CANDIDATE_SYSTEM_PROMPT,
                lambda correction: candidate_prompt(profile_inputs.documents, correction),
                lambda profile: validate_candidate_grounding(profile, profile_inputs.documents),
                3072,
            )
        except BaselineError as error:
            write_json_artifact(
                run_dir / "candidate_error.json",
                {"error": str(error), "attempts": error.attempts},
            )
            raise
        _write_call(run_dir, "candidate", candidate_call)
        candidate = candidate_call.value

        completed = 0
        failed = 0
        for index, job in enumerate(jobs, start=1):
            job_dir = run_dir / "jobs" / job.job_id
            if progress:
                progress(f"[{index}/{len(jobs)}] Analyzing {job.source}: {job.title_hint}")
            try:

                def build_job_prompt(
                    correction: str | None,
                    current_job: JobDocument = job,
                ) -> str:
                    return job_analysis_prompt(current_job, correction)

                def validate_analysis(
                    analysis: JobAnalysis,
                    current_job: JobDocument = job,
                ) -> None:
                    validate_job_grounding(analysis, current_job)

                analysis_call = _structured_call(
                    client,
                    settings,
                    JobAnalysis,
                    JOB_ANALYSIS_SYSTEM_PROMPT,
                    build_job_prompt,
                    validate_analysis,
                    1536,
                )
                _write_call(job_dir, "analysis", analysis_call)

                if progress:
                    progress(f"[{index}/{len(jobs)}] Matching {job.source}")
                analysis = analysis_call.value

                def build_match_prompt(
                    correction: str | None,
                    current_analysis: JobAnalysis = analysis,
                ) -> str:
                    return matching_prompt(candidate, current_analysis, correction)

                def validate_match(
                    match: MatchResult,
                    current_analysis: JobAnalysis = analysis,
                ) -> None:
                    validate_match_grounding(match, candidate, current_analysis)

                match_call = _structured_call(
                    client,
                    settings,
                    MatchResult,
                    MATCHING_SYSTEM_PROMPT,
                    build_match_prompt,
                    validate_match,
                    1536,
                )
                _write_call(job_dir, "match", match_call)
                completed += 1
            except BaselineError as error:
                failed += 1
                write_json_artifact(
                    job_dir / "error.json",
                    {"error": str(error), "attempts": error.attempts},
                )
                if progress:
                    progress(f"[{index}/{len(jobs)}] Failed {job.source}: {error}")

    write_json_artifact(
        run_dir / "summary.json",
        {"completed_jobs": completed, "failed_jobs": failed},
    )
    return BaselineSummary(
        run_dir=run_dir,
        completed_jobs=completed,
        failed_jobs=failed,
    )
