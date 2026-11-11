"""Batch execution for the deterministic LlamaIndex workflow."""

from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from llama_index.core import StorageContext, VectorStoreIndex, load_index_from_storage

from core.config import Settings
from core.models.candidate import CandidateProfile
from frameworks.llamaindex.index import (
    create_embedding,
    create_profile_document,
    create_sentence_splitter,
    create_vector_store_index,
)
from frameworks.llamaindex.runner import (
    JobRunResult,
    create_llm,
    extract_candidate,
    run_job,
)
from storage.artifacts import write_json_artifact
from tools.job_search import load_job_documents
from tools.profile import ProfileDocument, load_profile_documents


@dataclass(frozen=True)
class LlamaIndexBatchSummary:
    """Results from processing saved jobs with LlamaIndex."""

    run_dir: Path
    candidate: CandidateProfile
    job_results: dict[str, JobRunResult]
    errors: dict[str, str]

    @property
    def completed_jobs(self) -> int:
        return len(self.job_results)

    @property
    def failed_jobs(self) -> int:
        return len(self.errors)


def _new_run_dir(settings: Settings) -> Path:
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    return settings.results_dir / "llamaindex" / run_id


def _load_or_build_index(
    settings: Settings,
    documents: list[ProfileDocument],
) -> tuple[VectorStoreIndex, str]:
    embed_model = create_embedding(settings)
    index_dir = settings.index_dir / "candidate"

    if index_dir.exists():
        storage_context = StorageContext.from_defaults(persist_dir=str(index_dir))
        index = load_index_from_storage(
            storage_context,
            embed_model=embed_model,
        )
        if not isinstance(index, VectorStoreIndex):
            raise TypeError("persisted candidate index is not a VectorStoreIndex")
        return index, "loaded"

    llamaindex_documents = create_profile_document(documents)
    nodes = create_sentence_splitter(llamaindex_documents)
    return (
        create_vector_store_index(
            settings,
            nodes,
            embed_model=embed_model,
        ),
        "built",
    )


def run_llamaindex_batch(
    settings: Settings,
    *,
    limit: int | None = None,
    progress: Callable[[str], None] | None = None,
) -> LlamaIndexBatchSummary:
    """Process saved jobs using one candidate profile and one vector index."""

    def report(message: str) -> None:
        if progress is not None:
            progress(message)

    documents = load_profile_documents(settings.data_dir).documents
    jobs = load_job_documents(settings.data_dir / "jobs").jobs

    if not documents:
        raise ValueError("no candidate documents were loaded")
    if not jobs:
        raise ValueError("no job documents were loaded")

    if limit is not None:
        jobs = jobs[:limit]

    run_dir = _new_run_dir(settings)
    write_json_artifact(
        run_dir / "run.json",
        {
            "framework": "llamaindex",
            "model": settings.llama_cpp_model,
            "embedding_model": settings.embedding_model,
            "candidate_inputs": [
                document.model_dump(exclude={"content"}) for document in documents
            ],
            "job_inputs": [job.model_dump(exclude={"content"}) for job in jobs],
        },
    )

    llm = create_llm(settings)

    report("Extracting candidate profile...")
    candidate, candidate_raw = extract_candidate(
        llm,
        documents,
        max_retries=settings.llm_max_retries,
    )
    write_json_artifact(
        run_dir / "candidate.json",
        candidate.model_dump(mode="json"),
    )
    write_json_artifact(
        run_dir / "candidate_raw.json",
        candidate_raw.model_dump(mode="json"),
    )

    report("Loading candidate index...")
    index, index_action = _load_or_build_index(settings, documents)
    write_json_artifact(
        run_dir / "index_manifest.json",
        {
            "embedding_model": settings.embedding_model,
            "chunk_size": 512,
            "chunk_overlap": 64,
            "candidate_content_hashes": [document.content_hash for document in documents],
            "index_action": index_action,
            "recorded_at": datetime.now(UTC).isoformat(),
        },
    )

    job_results: dict[str, JobRunResult] = {}
    errors: dict[str, str] = {}

    for job in jobs:
        job_dir = run_dir / "jobs" / job.job_id
        try:
            report(f"Processing job {job.job_id}...")
            result = run_job(
                llm,
                index,
                candidate,
                job,
                max_retries=settings.llm_max_retries,
            )
            write_json_artifact(
                job_dir / "analysis.json",
                result.analysis.model_dump(mode="json"),
            )
            write_json_artifact(
                job_dir / "analysis_raw.json",
                result.analysis_raw.model_dump(mode="json"),
            )
            write_json_artifact(
                job_dir / "retrieval.json",
                asdict(result.evidence),
            )
            write_json_artifact(
                job_dir / "matching.json",
                result.matching.model_dump(mode="json"),
            )
            write_json_artifact(
                job_dir / "matching_raw.json",
                result.matching_raw.model_dump(mode="json"),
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

    return LlamaIndexBatchSummary(
        run_dir=run_dir,
        candidate=candidate,
        job_results=job_results,
        errors=errors,
    )
