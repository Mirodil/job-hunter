"""Scaffold for the three-agent CrewAI job-matching workflow."""

from dataclasses import dataclass

from crewai import LLM, Agent, Crew, Process, Task
from crewai.crews.crew_output import CrewOutput
from crewai.tools import tool

from core.config import Settings
from core.models.candidate import CandidateProfile
from core.models.job import JobAnalysis
from core.models.match import MatchResult
from core.prompts.candidate import (
    SYSTEM_PROMPT as CANDIDATE_PROFILE_SYSTEM_PROMPT,
)
from core.prompts.candidate import (
    candidate_prompt,
)
from core.prompts.job_analysis import (
    SYSTEM_PROMPT as JOB_ANALYSIS_SYSTEM_PROMPT,
)
from core.prompts.job_analysis import (
    job_analysis_prompt,
)
from frameworks.crewai.models import MatchAssessment
from tools.job_search import JobDocument
from tools.profile import load_profile_documents


@dataclass(frozen=True)
class CrewAIJobRunResult:
    """Validated outputs and raw task text from one crew execution."""

    analysis: JobAnalysis
    assessment: MatchAssessment
    matching: MatchResult
    raw_outputs: list[str]
    usage_metrics: dict[str, object]


def create_llm(settings: Settings) -> LLM:
    """Create CrewAI's native client for the OpenAI-compatible llama.cpp endpoint."""
    return LLM(
        model=settings.llama_cpp_model,
        custom_openai=True,
        base_url=settings.api_base_url,
        api_key=settings.llama_cpp_api_key,
        temperature=settings.llm_temperature,
        seed=settings.llm_seed,
        max_tokens=settings.llm_max_tokens,
        timeout=settings.llm_timeout_seconds,
        max_retries=0,
    )


def create_candidate_profiler(
    llm: LLM,
    *,
    allow_delegation: bool = False,
) -> Agent:
    """Create the agent responsible for profiling candidates."""
    return Agent(
        role="Candidate Profiler",
        goal="Extract accurate, evidence-backed candidate qualifications.",
        backstory=CANDIDATE_PROFILE_SYSTEM_PROMPT,
        llm=llm,
        allow_delegation=allow_delegation,
        max_iter=3,
        verbose=True,
    )


def create_job_researcher(
    llm: LLM,
    *,
    allow_delegation: bool = False,
) -> Agent:
    """Create the agent responsible only for job analysis."""
    return Agent(
        role="Job Researcher",
        goal="Extract accurate, evidence-backed job requirements.",
        backstory="You specialize in separating required and preferred qualifications.",
        llm=llm,
        allow_delegation=allow_delegation,
        max_iter=3,
        verbose=True,
    )


def create_job_matcher(
    llm: LLM,
    *,
    allow_delegation: bool = False,
) -> Agent:
    """Create the agent that compares a candidate with analyzed requirements."""
    return Agent(
        role="Job Matcher",
        goal="Compare a candidate profile with analyzed job requirements.",
        backstory="You specialize in evaluating candidate-job fit based on evidence.",
        llm=llm,
        allow_delegation=allow_delegation,
        max_iter=3,
        verbose=True,
    )


def create_career_advisor(
    llm: LLM,
    *,
    allow_delegation: bool = False,
) -> Agent:
    """Create the agent that assigns the final score and recommendation."""
    return Agent(
        role="Career Advisor",
        goal="Assign the final score and recommendation for a candidate-job match.",
        backstory="You specialize in providing evidence-backed career advice.",
        llm=llm,
        allow_delegation=allow_delegation,
        max_iter=3,
        verbose=True,
    )


def create_candidate_profile_extractor_task(
    profiler: Agent,
    candidate: CandidateProfile,
    *,
    correction: str | None = None,
) -> Task:
    """Create the task for extracting candidate profile information."""

    prompt = f"""
{candidate_prompt(candidate, correction)}

 /no_think
"""

    return Task(
        description=prompt,
        expected_output=(
            "A CandidateProfile containing all relevant qualifications. "
            "For each qualification, include exactly one evidence item whose requirement "
            "exactly matches the qualification string and whose excerpt is copied verbatim "
            "from the candidate profile."
        ),
        agent=profiler,
        output_pydantic=CandidateProfile,
    )


def create_research_task(
    researcher: Agent,
    job: JobDocument,
    *,
    correction: str | None = None,
) -> Task:
    """Create the JobAnalysis task for one saved job."""

    prompt = f"""
{JOB_ANALYSIS_SYSTEM_PROMPT}

{job_analysis_prompt(job, correction)}

 /no_think
"""

    return Task(
        description=prompt,
        expected_output=(
            "A JobAnalysis containing every required and preferred skill. "
            "For each skill, include exactly one evidence item whose requirement "
            "exactly matches the skill string and whose excerpt is copied verbatim "
            "from the job description."
        ),
        agent=researcher,
        output_pydantic=JobAnalysis,
    )


def create_matching_task(
    matcher: Agent,
    candidate: CandidateProfile,
    research_task: Task,
    *,
    correction: str | None = None,
) -> Task:
    """Create the evidence-backed MatchAssessment task."""
    retry = f"\nCorrect this validation problem:\n{correction}" if correction else ""
    prompt = f"""
Compare the candidate profile below with the JobAnalysis supplied in the
research task context.
Rules:
- Include exactly one strongest EvidenceRef per SupportedClaim.
- Limit strengths and concerns to five concise items each.
- Do not repeat evidence.
- Return only the requested structured output.
- Classify every required_skills and preferred_skills item exactly once.
- Copy each skill character-for-character into either matching_skills or missing_skills.
- Never omit, summarize, split, combine, or rephrase a skill.
- If candidate evidence is insufficient, place the skill in missing_skills.

<candidate_profile>
{candidate.model_dump_json(indent=2)}
</candidate_profile>
{retry}

/no_think
"""
    return Task(
        description=prompt,
        expected_output=(
            "A MatchAssessment classifying every analyzed skill exactly once. "
            "Every matching_skills item must have one SupportedClaim whose claim "
            "is identical to that skill and whose evidence is copied exactly from "
            "the candidate profile."
        ),
        agent=matcher,
        context=[research_task],
        output_pydantic=MatchAssessment,
    )


def create_advisor_task(
    advisor: Agent,
    research_task: Task,
    matching_task: Task,
    *,
    correction: str | None = None,
) -> Task:
    """Create the final MatchResult task."""
    retry = f"\nCorrect this validation problem:\n{correction}" if correction else ""
    prompt = f"""
Review the JobAnalysis and MatchAssessment supplied in context.

Rules:
- Preserve job_id, matching_skills, missing_skills, strengths, concerns,
  and supported_claims exactly as provided by MatchAssessment.
- Do not add, remove, or reclassify skills.
- Never change a missing skill into a matching skill.
- Add only the score, reason, and recommendation.
- APPLY requires a score from 75 through 100.
- MAYBE requires a score from 50 through 74.
- SKIP requires a score from 0 through 49.
- Base the reason only on the supplied analysis and assessment.
- Return only the requested structured output.
{retry}

/no_think
"""
    return Task(
        description=prompt,
        expected_output=(
            "A MatchResult preserving the complete MatchAssessment, with a 0-100 "
            "score, concise evidence-based reason, and recommendation consistent "
            "with the defined score thresholds."
        ),
        agent=advisor,
        context=[research_task, matching_task],
        output_pydantic=MatchResult,
    )


def create_crew(
    *,
    researcher: Agent,
    matcher: Agent,
    advisor: Agent,
    research_task: Task,
    matching_task: Task,
    advisor_task: Task,
) -> Crew:
    """Assemble the agents and tasks using Process.sequential."""
    return Crew(
        agents=[researcher, matcher, advisor],
        tasks=[research_task, matching_task, advisor_task],
        process=Process.sequential,
        verbose=True,
        memory=False,
        cache=False,
    )


def parse_crew_output(
    output: CrewOutput,
    candidate: CandidateProfile,
    job: JobDocument,
) -> CrewAIJobRunResult:
    """Extract typed task outputs and apply shared grounding validation."""
    return CrewAIJobRunResult(
        candidate=candidate,
        job=job,
        research_task_output=output.tasks[0].pydantic,
        matching_task_output=output.tasks[1].pydantic,
        advisor_task_output=output.tasks[2].pydantic,
    )


def run_job(
    llm: LLM,
    candidate: CandidateProfile,
    job: JobDocument,
    *,
    max_retries: int = 2,
    allow_delegation: bool = False,
) -> CrewAIJobRunResult:
    """Run the three-agent workflow for one job with bounded validation retries."""
    researcher = create_job_researcher(llm, allow_delegation=allow_delegation)
    research_task = create_research_task(researcher, job=job)

    matcher = create_job_matcher(llm, allow_delegation=allow_delegation)
    matching_task = create_matching_task(matcher, candidate=candidate, research_task=research_task)

    advisor = create_career_advisor(llm, allow_delegation=allow_delegation)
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

    output = crew.kickoff()
    return parse_crew_output(output, candidate=candidate, job=job)


@tool("load_saved_job")
def load_saved_job(identifier: str) -> str:
    """Load a saved job by its identifier."""
    raise NotImplementedError("Loading saved job is not implemented yet.")


def create_candidate_profile(settings: Settings) -> CandidateProfile:

    documents = load_profile_documents(settings.data_dir).documents

    llm = create_llm(settings)

    profiler = create_candidate_profiler(llm)
    task = create_candidate_profile_extractor_task(profiler, documents)

    crew = Crew(
        agents=[profiler],
        tasks=[task],
        process=Process.sequential,
    )
    output = crew.kickoff()

    candidate = output.pydantic
    assert isinstance(candidate, CandidateProfile)
    # validate_candidate_grounding(candidate, documents)

    candidate_file = settings.results_dir / "shared/candidate.json"
    candidate_file.parent.mkdir(parents=True, exist_ok=True)
    candidate_file.write_text(candidate.model_dump_json(indent=2))
    return candidate, candidate_file
