"""Scaffold for focused, one-job CrewAI learning experiments."""

from core.config import Settings
from core.models.job import JobAnalysis
from core.models.match import MatchResult
from evaluation.baseline import (
    validate_job_grounding,
    validate_match_grounding,
)
from frameworks.crewai.models import MatchAssessment
from frameworks.crewai.runner import (
    create_advisor_task,
    create_candidate_profile,
    create_career_advisor,
    create_crew,
    create_job_matcher,
    create_job_researcher,
    create_llm,
    create_matching_task,
    create_research_task,
)
from tools.job_search import load_job_documents
from tools.profile import load_profile_documents

settings = Settings()

documents = load_profile_documents(settings.data_dir).documents
jobs = load_job_documents(settings.data_dir / "jobs").jobs

llm = create_llm(settings)

response = llm.call("Hello, world!")
print(response)

# extract candidate profile
candidate, candidate_file = create_candidate_profile(settings)

researcher = create_job_researcher(llm)
research_task = create_research_task(researcher, job=jobs[0])

matcher = create_job_matcher(llm)
matching_task = create_matching_task(matcher, candidate=candidate, research_task=research_task)

advisor = create_career_advisor(llm)
advisor_task = create_advisor_task(
    advisor, research_task=research_task, matching_task=matching_task
)

crew = create_crew(
    researcher=researcher,
    matcher=matcher,
    advisor=advisor,
    research_task=research_task,
    matching_task=matching_task,
    advisor_task=advisor_task,
)

result = crew.kickoff()

analysis = result.tasks_output[0].pydantic
assessment = result.tasks_output[1].pydantic
match_result = result.pydantic

assert isinstance(analysis, JobAnalysis)
assert isinstance(assessment, MatchAssessment)
assert isinstance(match_result, MatchResult)

validate_job_grounding(analysis, jobs[0])
validate_match_grounding(match_result, candidate, analysis)
