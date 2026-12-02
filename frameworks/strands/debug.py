"""Debugging helpers for the Strands implementation."""

from typing import Literal

from pydantic import BaseModel
from strands import Agent

from core.config import Settings
from frameworks.strands.model import create_model
from frameworks.strands.runner import analyze_job, extract_candidate, match_job
from tools.job_search import load_job_documents
from tools.profile import load_profile_documents


class StructuredOutputSmokeTest(BaseModel):
    """Minimal schema used to verify Strands structured output."""

    reply: Literal["OK"]


settings = Settings()
model = create_model(settings)
agent = Agent(model=model, callback_handler=None)

result = agent(
    'Return a JSON object whose "reply" field is exactly "OK". /no_think',
    structured_output_model=StructuredOutputSmokeTest,
    limits={
        "turns": 4,
        "structured_output_attempts": 2,
    },
)

output = result.structured_output
if not isinstance(output, StructuredOutputSmokeTest):
    raise TypeError("Strands did not return the expected structured output")

print(output.model_dump_json(indent=2))
print(result.metrics.get_summary())

# check candidate profile extraction
model = create_model(settings)  # recreate model, cannot be reused
docs = load_profile_documents(settings.data_dir).documents
candidate_profile = extract_candidate(model, docs)
print(candidate_profile)

# Check job analysis with a new provider instance, bound to its own event loop.
model = create_model(settings)
jobs = load_job_documents(settings.data_dir / "jobs").jobs
job_analysis = analyze_job(model, jobs[0])
print(job_analysis)

# Check matching with another provider instance, bound to its own event loop.
model = create_model(settings)
match_result = match_job(
    model,
    candidate_profile.value,
    job_analysis.value,
)
print(match_result)
