"""Tools exposed to Strands agents."""

import json

from strands import Agent, tool
from strands.models.llamacpp import LlamaCppModel

from core.config import get_settings
from tools.job_search import find_job, load_job_documents


@tool
def load_saved_job(identifier: str) -> str:
    """Load one saved job by filename, stem, full job ID, or unique ID prefix."""
    settings = get_settings()
    jobs = load_job_documents(settings.data_dir / "jobs")
    job = find_job(jobs, identifier)
    if job is None:
        raise ValueError(f"No unique saved job matches {identifier!r}")

    return json.dumps(
        {
            "job_id": job.job_id,
            "source": job.source,
            "title": job.title_hint,
            "location": job.location_hint,
            "description": job.content,
        },
        indent=2,
    )


def create_job_lookup_agent(model: LlamaCppModel) -> Agent:
    """Create an agent that must load saved jobs before answering about them."""
    return Agent(
        model=model,
        tools=[load_saved_job],
        system_prompt=(
            "Answer questions about locally saved jobs. "
            "Always call load_saved_job before answering about a specific job. "
            "Do not infer job details that are absent from the tool result."
        ),
        callback_handler=None,
    )
