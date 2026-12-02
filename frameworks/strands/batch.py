"""Batch processing for Strands job evaluations."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from core.config import Settings
from core.models.candidate import CandidateProfile
from frameworks.strands.model import create_model
from frameworks.strands.runner import run_job
from storage.artifacts import write_json_artifact
from tools.job_search import load_job_documents


@dataclass(frozen=True)
class StrandsBatchSummary:
    """Summary and artifact location for one deterministic Strands batch."""

    run_dir: Path
    completed_jobs: int
    failed_jobs: int


def _new_run_dir(settings: Settings) -> Path:
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    return settings.results_dir / "strands" / run_id


def run_strands_batch(
    settings: Settings,
    candidate: CandidateProfile,
    *,
    limit: int | None = None,
    progress: Callable[[str], None] | None = None,
) -> StrandsBatchSummary:
    """Run the deterministic Strands workflow over locally saved jobs."""

    def report(message: str) -> None:
        if progress is not None:
            progress(message)

    jobs = load_job_documents(settings.data_dir / "jobs").jobs
    if not jobs:
        raise ValueError("no job documents were loaded")
    if limit is not None:
        jobs = jobs[:limit]

    run_dir = _new_run_dir(settings)
    write_json_artifact(
        run_dir / "run.json",
        {
            "framework": "strands",
            "model": settings.llama_cpp_model,
            "job_inputs": [job.model_dump(exclude={"content"}) for job in jobs],
        },
    )
    write_json_artifact(
        run_dir / "candidate_input.json",
        candidate.model_dump(mode="json"),
    )

    completed_jobs = 0
    failed_jobs = 0
    for index, job in enumerate(jobs, start=1):
        job_dir = run_dir / "jobs" / job.job_id
        try:
            report(f"[{index}/{len(jobs)}] Processing {job.source}")
            # LlamaCppModel owns an async HTTP client. A separate provider keeps
            # each synchronous run isolated from the preceding event loop.
            result = run_job(
                create_model(settings),
                candidate,
                job,
                max_retries=settings.llm_max_retries,
            )
            write_json_artifact(
                job_dir / "analysis.json",
                result.analysis.model_dump(mode="json"),
            )
            write_json_artifact(job_dir / "analysis_raw.json", result.analysis_raw)
            write_json_artifact(
                job_dir / "match.json",
                result.matching.model_dump(mode="json"),
            )
            write_json_artifact(job_dir / "match_raw.json", result.matching_raw)
            write_json_artifact(job_dir / "metrics.json", result.metrics)
            completed_jobs += 1
        except Exception as error:
            failed_jobs += 1
            write_json_artifact(
                job_dir / "error.json",
                {
                    "job_id": job.job_id,
                    "source": job.source,
                    "error_type": type(error).__name__,
                    "error": str(error),
                },
            )
            report(f"[{index}/{len(jobs)}] Failed {job.source}: {error}")

    write_json_artifact(
        run_dir / "summary.json",
        {
            "completed_jobs": completed_jobs,
            "failed_jobs": failed_jobs,
        },
    )
    report(f"Completed {completed_jobs} job(s); {failed_jobs} failed. Results: {run_dir}")
    return StrandsBatchSummary(
        run_dir=run_dir,
        completed_jobs=completed_jobs,
        failed_jobs=failed_jobs,
    )
