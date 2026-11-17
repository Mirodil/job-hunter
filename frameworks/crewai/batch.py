"""Scaffold for running the CrewAI workflow over saved jobs."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from core.config import Settings
from core.models.candidate import CandidateProfile
from frameworks.crewai.runner import CrewAIJobRunResult, create_llm, run_job
from storage.artifacts import write_json_artifact
from tools.job_search import load_job_documents


@dataclass(frozen=True)
class CrewAIBatchSummary:
    """Outputs and failures from one CrewAI batch run."""

    run_dir: Path
    candidate: CandidateProfile
    job_results: dict[str, CrewAIJobRunResult]
    errors: dict[str, str]

    @property
    def completed_jobs(self) -> int:
        return len(self.job_results)

    @property
    def failed_jobs(self) -> int:
        return len(self.errors)


def load_candidate_profile(path: Path) -> CandidateProfile:
    """Load the shared candidate profile used for the CrewAI comparison."""
    return CandidateProfile.model_validate_json(path.read_text(encoding="utf-8"))


def _new_run_dir(settings: Settings) -> Path:
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    return settings.results_dir / "crewai" / run_id


def run_crewai_batch(
    settings: Settings,
    candidate: CandidateProfile,
    *,
    limit: int | None = None,
    allow_delegation: bool = False,
    progress: Callable[[str], None] | None = None,
) -> CrewAIBatchSummary:
    """Run the three-agent crew over saved jobs and persist comparison artifacts."""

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
        run_dir / "candidate_input.json",
        candidate.model_dump(mode="json"),
    )
    write_json_artifact(
        run_dir / "run.json",
        {
            "framework": "crewai",
            "model": settings.llama_cpp_model,
            "allow_delegation": allow_delegation,
            "job_inputs": [job.model_dump(exclude={"content"}) for job in jobs],
        },
    )

    llm = create_llm(settings)
    job_results: dict[str, CrewAIJobRunResult] = {}
    errors: dict[str, str] = {}

    for job in jobs:
        job_dir = run_dir / "jobs" / job.job_id
        try:
            report(f"Processing job {job.job_id}...")
            result = run_job(
                llm,
                candidate,
                job,
                max_retries=settings.llm_max_retries,
                allow_delegation=allow_delegation,
            )
            write_json_artifact(
                job_dir / "analysis.json",
                result.analysis.model_dump(mode="json"),
            )
            write_json_artifact(
                job_dir / "assessment.json",
                result.assessment.model_dump(mode="json"),
            )
            write_json_artifact(
                job_dir / "match.json",
                result.matching.model_dump(mode="json"),
            )
            write_json_artifact(
                job_dir / "raw.json",
                {
                    "task_outputs": result.raw_outputs,
                    "usage_metrics": result.usage_metrics,
                },
            )
            job_results[job.job_id] = result
        except Exception as error:
            errors[job.job_id] = f"{type(error).__name__}: {error}"
            write_json_artifact(
                job_dir / "error.json",
                {
                    "job_id": job.job_id,
                    "source": job.source,
                    "error_type": type(error).__name__,
                    "error": str(error),
                },
            )
            report(f"Failed to process job {job.job_id}: {error}")

    write_json_artifact(
        run_dir / "summary.json",
        {
            "completed_jobs": len(job_results),
            "failed_jobs": len(errors),
        },
    )
    report(f"Completed {len(job_results)} job(s); {len(errors)} failed. Results: {run_dir}")

    return CrewAIBatchSummary(
        run_dir=run_dir,
        candidate=candidate,
        job_results=job_results,
        errors=errors,
    )
