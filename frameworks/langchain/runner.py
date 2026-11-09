"""LangChain implementation for the job-search workflow."""

from dataclasses import dataclass

from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from langchain_openai import ChatOpenAI

from core.config import Settings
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
class JobRunResult:
    analysis: JobAnalysis
    matching: MatchResult
    analysis_raw: BaseMessage
    matching_raw: BaseMessage


def create_chat_model(settings: Settings) -> ChatOpenAI:
    llm = ChatOpenAI(
        model=settings.llama_cpp_model,
        base_url=settings.api_base_url,
        api_key=settings.llama_cpp_api_key,
        temperature=settings.llm_temperature,
        seed=settings.llm_seed,
        max_tokens=settings.llm_max_tokens,
        timeout=settings.llm_timeout_seconds,
        max_retries=0,
        extra_body={"chat_template_kwargs": {"enable_thinking": settings.llm_enable_thinking}},
    )
    return llm


def create_candidate_chain(llm: ChatOpenAI):
    prompt = ChatPromptTemplate.from_messages(
        [("system", CANDIDATE_SYSTEM_PROMPT), ("human", "{candidate_data}")]
    )

    structured_llm = llm.with_structured_output(
        schema=CandidateProfile, method="json_schema", strict=True, include_raw=True
    )

    candidate_chain = prompt | structured_llm

    return candidate_chain


def extract_candidate(
    llm: ChatOpenAI,
    documents: list[ProfileDocument],
    *,
    max_retries: int = 2,
) -> tuple[CandidateProfile, BaseMessage]:
    chain = create_candidate_chain(llm)

    correction: str | None = None
    last_error: Exception | None = None

    for _ in range(max_retries + 1):
        result = chain.invoke(
            {
                "candidate_data": candidate_prompt(
                    documents,
                    correction=correction,
                )
            }
        )
        try:
            parsing_error = result["parsing_error"]
            if parsing_error is not None:
                raise ValueError("Candidate output could not be parsed") from parsing_error
            profile = result["parsed"]
            if not isinstance(profile, CandidateProfile):
                raise TypeError("LangChain did not return CandidateProfile")
            validate_candidate_grounding(profile, documents)
            return profile, result["raw"]

        except (TypeError, ValueError) as error:
            last_error = error
            correction = str(error)
    raise ValueError(
        f"Candidate extraction failed after {max_retries + 1} attempts"
    ) from last_error


def create_job_chain(llm: ChatOpenAI) -> Runnable:
    """Create a LangChain job analysis chain."""
    prompt = ChatPromptTemplate.from_messages(
        [("system", JOB_ANALYSIS_SYSTEM_PROMPT), ("human", "{job_data}")]
    )

    structured_llm = llm.with_structured_output(
        schema=JobAnalysis, method="json_schema", strict=True, include_raw=True
    )

    job_chain = prompt | structured_llm

    return job_chain


def extract_job_analysis(
    llm: ChatOpenAI, document: JobDocument, *, max_retries: int = 2
) -> tuple[JobAnalysis, BaseMessage]:
    """Extract job analysis from job data using the LangChain chain."""
    chain = create_job_chain(llm)
    correction: str | None = None
    last_error: Exception | None = None

    for _ in range(max_retries + 1):
        result = chain.invoke(
            {
                "job_data": job_analysis_prompt(
                    document,
                    correction=correction,
                )
            }
        )

        try:
            if result["parsing_error"] is not None:
                raise ValueError("Job analysis output could not be parsed") from result[
                    "parsing_error"
                ]

            analysis = result["parsed"]
            if not isinstance(analysis, JobAnalysis):
                raise TypeError("LangChain did not return JobAnalysis")

            validate_job_grounding(analysis, document)

            return analysis, result["raw"]

        except (TypeError, ValueError) as error:
            last_error = error
            correction = str(error)

    raise ValueError(f"Job analysis failed after {max_retries + 1} attempts") from last_error


def create_matching_chain(llm: ChatOpenAI) -> Runnable:
    """Create a LangChain matching chain."""
    prompt = ChatPromptTemplate.from_messages(
        [("system", MATCHING_SYSTEM_PROMPT), ("human", "{matching_data}")]
    )

    structured_llm = llm.with_structured_output(
        schema=MatchResult, method="json_schema", strict=True, include_raw=True
    )

    matching_chain = prompt | structured_llm

    return matching_chain


def extract_matching(
    llm: ChatOpenAI, candidate: CandidateProfile, analysis: JobAnalysis, *, max_retries: int = 2
) -> tuple[MatchResult, BaseMessage]:
    """Extract matching result between candidate and job using the LangChain chain."""
    chain = create_matching_chain(llm)
    correction: str | None = None
    last_error: Exception | None = None

    for _ in range(max_retries + 1):
        result = chain.invoke(
            {
                "matching_data": matching_prompt(
                    candidate,
                    analysis,
                    correction=correction,
                )
            }
        )

        try:
            if result["parsing_error"] is not None:
                raise ValueError("Matching output could not be parsed") from result["parsing_error"]

            match_result = result["parsed"]
            if not isinstance(match_result, MatchResult):
                raise TypeError("LangChain did not return MatchResult")

            validate_match_grounding(match_result, candidate, analysis)

            return match_result, result["raw"]
        except (ValueError, TypeError) as error:
            last_error = error
            correction = str(error)

    raise ValueError(f"Matching failed after {max_retries + 1} attempts") from last_error


def run_job(
    llm: ChatOpenAI,
    candidate: CandidateProfile,
    job: JobDocument,
    max_retries: int = 2,
) -> JobRunResult:
    analysis, analysis_raw = extract_job_analysis(llm, job, max_retries=max_retries)
    matching, matching_raw = extract_matching(llm, candidate, analysis, max_retries=max_retries)

    return JobRunResult(
        analysis=analysis,
        matching=matching,
        analysis_raw=analysis_raw,
        matching_raw=matching_raw,
    )
