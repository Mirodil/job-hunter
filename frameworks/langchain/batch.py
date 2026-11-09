"""Batch processing utilities for LangChain job runner."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from core.config import Settings
from frameworks.langchain.runner import create_chat_model, extract_candidate, run_job
from storage.artifacts import write_json_artifact
from tools.job_search import load_job_documents
from tools.profile import load_profile_documents


@dataclass(frozen=True)
class LangChainBatchSummary:
    run_dir: Path
    completed_jobs: int
    failed_jobs: int


def _new_run_dir(settings: Settings) -> Path:
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    return settings.results_dir / "langchain" / run_id


def run_langchain_batch(
    settings: Settings,
    *,
    limit: int | None = None,
    progress: Callable[[str], None] | None = None,
) -> LangChainBatchSummary:

    def report(message: str) -> None:
        if progress is not None:
            progress(message)

    run_dir = _new_run_dir(settings)
    documents = load_profile_documents(settings.data_dir).documents
    job_documents = load_job_documents(settings.data_dir / "jobs").jobs

    if not documents:
        raise ValueError("no candidate documents were loaded")
    if not job_documents:
        raise ValueError("no job documents were loaded")

    if limit is not None:
        job_documents = job_documents[:limit]

    write_json_artifact(
        run_dir / "run.json",
        {
            "framework": "langchain",
            "model": settings.llama_cpp_model,
            "candidate_inputs": [
                document.model_dump(exclude={"content"}) for document in documents
            ],
            "job_inputs": [job.model_dump(exclude={"content"}) for job in job_documents],
        },
    )

    llm = create_chat_model(settings)

    report("Extracting candidate...")
    candidate, candidate_raw = extract_candidate(
        llm, documents, max_retries=settings.llm_max_retries
    )
    report("Candidate extraction completed. Saving artifacts...")
    write_json_artifact(run_dir / "candidate.json", candidate.model_dump(mode="json"))
    write_json_artifact(run_dir / "candidate_raw.json", candidate_raw.model_dump(mode="json"))

    completed_jobs = 0
    failed_jobs = 0
    for job in job_documents:
        job_dir = run_dir / "jobs" / job.job_id
        try:
            report(f"Extracting job analysis and Matching for job {job.job_id}...")
            job_run_result = run_job(llm, candidate, job, max_retries=settings.llm_max_retries)

            progress(
                f"Job analysis and Matching for job {job.job_id} completed. Saving artifacts..."
            )
            write_json_artifact(
                job_dir / "analysis.json", job_run_result.analysis.model_dump(mode="json")
            )
            write_json_artifact(
                job_dir / "analysis_raw.json", job_run_result.analysis_raw.model_dump(mode="json")
            )
            write_json_artifact(
                job_dir / "matching.json", job_run_result.matching.model_dump(mode="json")
            )
            write_json_artifact(
                job_dir / "matching_raw.json", job_run_result.matching_raw.model_dump(mode="json")
            )

            completed_jobs += 1
        except Exception as error:
            report(f"Failed to process job {job.job_id}")
            write_json_artifact(
                job_dir / "error.json",
                {
                    "job_id": job.job_id,
                    "source": job.source,
                    "error_type": type(error).__name__,
                    "error": str(error),
                },
            )
            failed_jobs += 1

    write_json_artifact(
        run_dir / "summary.json",
        {
            "completed_jobs": completed_jobs,
            "failed_jobs": failed_jobs,
        },
    )
    return LangChainBatchSummary(
        run_dir=run_dir,
        completed_jobs=completed_jobs,
        failed_jobs=failed_jobs,
    )
