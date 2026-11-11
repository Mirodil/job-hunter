"""Runner module for creating and configuring LlamaIndex LLM instances."""

import json
from dataclasses import asdict, dataclass

from llama_index.core import VectorStoreIndex
from llama_index.core.llms import ChatMessage, ChatResponse, MessageRole
from llama_index.llms.openai_like import OpenAILike

from core.config import Settings
from core.models.candidate import CandidateProfile
from core.models.common import EvidenceRef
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
from frameworks.llamaindex.retrieval import JobEvidence, retrieve_job_evidence
from tools.job_search import JobDocument
from tools.profile import ProfileDocument


def create_llm(settings: Settings) -> OpenAILike:
    """Create an OpenAILike LLM instance configured with the given settings."""
    return OpenAILike(
        model=settings.llama_cpp_model,
        api_base=settings.api_base_url,
        api_key=settings.llama_cpp_api_key,
        context_window=16384,
        is_chat_model=True,
        is_function_calling_model=True,
        should_use_structured_outputs=True,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        timeout=settings.llm_timeout_seconds,
        max_retries=0,
        additional_kwargs={
            "seed": settings.llm_seed,
            "extra_body": {
                "chat_template_kwargs": {
                    "enable_thinking": settings.llm_enable_thinking,
                },
            },
        },
    )


def extract_candidate(
    llm: OpenAILike, documents: list[ProfileDocument], max_retries: int = 2
) -> tuple[CandidateProfile, ChatResponse]:
    """Extract candidate profile from the given documents using the LLM."""
    last_error: Exception | None = None
    correction: str | None = None
    structured_llm = llm.as_structured_llm(CandidateProfile)

    for _ in range(max_retries + 1):
        try:
            response = structured_llm.chat(
                [
                    ChatMessage(role=MessageRole.SYSTEM, content=CANDIDATE_SYSTEM_PROMPT),
                    ChatMessage(
                        role=MessageRole.USER,
                        content=candidate_prompt(documents, correction=correction),
                    ),
                ]
            )

            profile = response.raw
            if not isinstance(profile, CandidateProfile):
                raise ValueError("Failed to extract candidate profile from LLM response.")

            validate_candidate_grounding(profile, documents)

            return profile, response
        except (ValueError, TypeError) as error:
            last_error = error
            correction = str(error)

    raise ValueError(
        f"Candidate extraction failed after {max_retries + 1} attempts"
    ) from last_error


def extract_job_analysis(
    llm: OpenAILike, document: JobDocument, max_retries: int = 2
) -> tuple[JobAnalysis, ChatResponse]:
    """Extract job analysis from job data using the LLM."""
    correction: str | None = None
    last_error: Exception | None = None
    structured_llm = llm.as_structured_llm(JobAnalysis)

    for _ in range(max_retries + 1):
        result = structured_llm.chat(
            [
                ChatMessage(role=MessageRole.SYSTEM, content=JOB_ANALYSIS_SYSTEM_PROMPT),
                ChatMessage(
                    role=MessageRole.USER,
                    content=job_analysis_prompt(document, correction=correction),
                ),
            ]
        )

        try:
            analysis = result.raw
            if not isinstance(analysis, JobAnalysis):
                raise TypeError("LangChain did not return JobAnalysis")

            validate_job_grounding(analysis, document)

            return analysis, result

        except (TypeError, ValueError) as error:
            last_error = error
            correction = str(error)

    raise ValueError(f"Job analysis failed after {max_retries + 1} attempts") from last_error


RAG_MATCHING_SYSTEM_PROMPT = f"""\
{MATCHING_SYSTEM_PROMPT}

Additional retrieval rules:
- Retrieved chunks are possible evidence, not proof.
- A similarity score does not prove that the candidate meets a requirement.
- Mark a requirement as matching only when its retrieved text directly
  supports the candidate's experience.
- If retrieved evidence is absent, unrelated, or ambiguous, classify the
  requirement as missing.
- Supported claims may cite retrieved candidate evidence.
- Copy the source and excerpt exactly from the supplied evidence.
"""


def rag_matching_prompt(
    candidate: CandidateProfile,
    job_analysis: JobAnalysis,
    job_evidence: JobEvidence,
    correction: str | None = None,
) -> str:
    """Build a matching prompt grounded in retrieved candidate evidence."""
    base_prompt = matching_prompt(candidate, job_analysis)

    retry = (
        f"\n\nCorrect this validation problem from the prior attempt:\n{correction}"
        if correction
        else ""
    )

    return f"""\
{base_prompt}
<retrieved_candidate_evidence>
{json.dumps(asdict(job_evidence), indent=2)}
</retrieved_candidate_evidence>
Use only evidence associated with each requirement. Do not treat retrieval
similarity as evidence that the requirement is satisfied.{retry}
"""


def add_retrieved_evidence(
    candidate: CandidateProfile,
    job_evidence: JobEvidence,
) -> CandidateProfile:
    """Add retrieved evidence to the candidate profile."""
    evidence = list(candidate.evidence)
    seen = {(item.source, item.excerpt) for item in evidence}

    for record in job_evidence.evidence.values():
        key = (record.source, record.excerpt)
        if key not in seen:
            evidence.append(
                EvidenceRef(
                    source=record.source,
                    excerpt=record.excerpt,
                )
            )
            seen.add(key)

    return CandidateProfile.model_validate(
        {
            **candidate.model_dump(mode="python"),
            "evidence": evidence,
        }
    )


def extract_rag_match(
    llm: OpenAILike,
    candidate: CandidateProfile,
    analysis: JobAnalysis,
    job_evidence: JobEvidence,
    max_retries: int = 2,
) -> tuple[MatchResult, ChatResponse]:
    """Extract a RAG match result for the given candidate and job analysis."""
    grounded_profile = add_retrieved_evidence(candidate, job_evidence)
    structured_llm = llm.as_structured_llm(MatchResult)

    correction: str | None = None
    last_error: Exception | None = None

    for _ in range(max_retries + 1):
        try:
            response = structured_llm.chat(
                [
                    ChatMessage(
                        role=MessageRole.SYSTEM,
                        content=RAG_MATCHING_SYSTEM_PROMPT,
                    ),
                    ChatMessage(
                        role=MessageRole.USER,
                        content=rag_matching_prompt(
                            candidate,
                            analysis,
                            job_evidence,
                            correction=correction,
                        ),
                    ),
                ]
            )
            match = response.raw

            if not isinstance(match, MatchResult):
                raise TypeError("LlamaIndex did not return MatchResult")

            validate_match_grounding(
                match,
                grounded_profile,
                analysis,
            )

            return match, response

        except (TypeError, ValueError) as error:
            last_error = error
            correction = str(error)

    raise ValueError(f"RAG matching failed after {max_retries + 1} attempts") from last_error


@dataclass(frozen=True)
class JobRunResult:
    analysis: JobAnalysis
    evidence: JobEvidence
    matching: MatchResult
    analysis_raw: ChatResponse
    matching_raw: ChatResponse


def run_job(
    llm: OpenAILike,
    index: VectorStoreIndex,
    candidate: CandidateProfile,
    job: JobDocument,
    max_retries: int = 2,
) -> JobRunResult:
    """Run the job for the given candidate and job document."""

    analysis, analysis_raw = extract_job_analysis(
        llm,
        job,
        max_retries=max_retries,
    )

    evidence = retrieve_job_evidence(index, analysis)

    matching, matching_raw = extract_rag_match(
        llm,
        candidate,
        analysis,
        evidence,
        max_retries=max_retries,
    )

    return JobRunResult(
        analysis=analysis,
        evidence=evidence,
        matching=matching,
        analysis_raw=analysis_raw,
        matching_raw=matching_raw,
    )
