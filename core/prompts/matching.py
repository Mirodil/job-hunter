"""Prompt for grounded candidate-to-job matching."""

import json

from core.models.candidate import CandidateProfile
from core.models.job import JobAnalysis

PROMPT_VERSION = "1.0.1"

SYSTEM_PROMPT = """\
You compare a candidate profile with a job analysis.

Rules:
- Use only candidate evidence included in the candidate profile.
- Never invent or assume candidate experience.
- A missing candidate fact is a gap, not a probable match.
- Classify every required and preferred skill from the job analysis exactly
  once, using its exact text in either matching_skills or missing_skills.
- Every matching skill must have a SupportedClaim whose claim text exactly
  matches the corresponding list item. Strengths are optional concise summaries
  of those evidence-backed matching skills.
- Every SupportedClaim must use a source already named by the relevant
  experience and copy an evidence excerpt, responsibility, or achievement
  exactly as it appears in the candidate profile.
- Score from 0 to 100. Recommend APPLY for 75-100, MAYBE for 50-74, and SKIP
  for 0-49.
- Use the job ID unchanged.
- Return every field required by the response schema.
"""


def matching_prompt(
    candidate: CandidateProfile,
    job_analysis: JobAnalysis,
    correction: str | None = None,
) -> str:
    """Build the matching request from already validated models."""
    retry = (
        f"\n\nCorrect this validation problem from the prior attempt:\n{correction}"
        if correction
        else ""
    )
    return f"""\
Compare this candidate with this job.

<candidate_profile>
{json.dumps(candidate.model_dump(mode="json"), indent=2)}
</candidate_profile>

<job_analysis>
{json.dumps(job_analysis.model_dump(mode="json"), indent=2)}
</job_analysis>{retry}
"""
