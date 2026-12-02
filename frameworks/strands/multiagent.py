"""Strands multi-agent workflow experiments."""

import json
from dataclasses import dataclass

from strands import Agent
from strands.agent.agent_result import AgentResult
from strands.models.llamacpp import LlamaCppModel
from strands.multiagent import GraphBuilder
from strands.multiagent.graph import Graph, GraphResult

from core.models.candidate import CandidateProfile
from core.models.job import JobAnalysis
from core.models.match import MatchResult
from core.prompts.job_analysis import SYSTEM_PROMPT as JOB_ANALYSIS_SYSTEM_PROMPT
from evaluation.baseline import validate_job_grounding, validate_match_grounding
from frameworks.strands.models import MatchAssessment, RecommendationDecision
from tools.job_search import JobDocument

MATCHER_SYSTEM_PROMPT = """\
You compare a candidate profile with a job analysis.

Rules:
- Use only candidate evidence included in the candidate profile.
- Never invent or assume candidate experience.
- Classify every required and preferred skill exactly once, using its exact
  text in either matching_skills or missing_skills.
- Every matching skill must have a SupportedClaim whose claim exactly matches
  that skill and whose evidence is copied from the candidate profile.
- Use the supplied job ID unchanged.
"""

ADVISOR_SYSTEM_PROMPT = """\
You provide a final recommendation from the prior job analysis and match assessment.

Rules:
- Do not add, remove, or reclassify skills.
- Score from 0 to 100.
- Recommend APPLY for 75-100, MAYBE for 50-74, and SKIP for 0-49.
- Explain the recommendation concisely using the supplied assessment.
"""


@dataclass(frozen=True)
class StrandsGraphRunResult:
    """Typed outputs and native result from one three-agent graph run."""

    analysis: JobAnalysis
    assessment: MatchAssessment
    matching: MatchResult
    graph_result: GraphResult


def create_researcher(model: LlamaCppModel) -> Agent:
    """Create the graph agent that extracts one job analysis."""
    return Agent(
        model=model,
        system_prompt=JOB_ANALYSIS_SYSTEM_PROMPT,
        structured_output_model=JobAnalysis,
        callback_handler=None,
    )


def create_matcher(model: LlamaCppModel) -> Agent:
    """Create the graph agent that classifies candidate-job fit."""
    return Agent(
        model=model,
        system_prompt=MATCHER_SYSTEM_PROMPT,
        structured_output_model=MatchAssessment,
        callback_handler=None,
    )


def create_advisor(model: LlamaCppModel) -> Agent:
    """Create the graph agent that scores a completed assessment."""
    return Agent(
        model=model,
        system_prompt=ADVISOR_SYSTEM_PROMPT,
        structured_output_model=RecommendationDecision,
        callback_handler=None,
    )


def build_job_graph(model: LlamaCppModel) -> Graph:
    """Build the linear researcher, matcher, and advisor graph."""
    builder = GraphBuilder()
    builder.set_max_node_executions(3)
    builder.add_node(create_researcher(model), "researcher")
    builder.add_node(create_matcher(model), "matcher")
    builder.add_node(create_advisor(model), "advisor")
    builder.add_edge("researcher", "matcher")
    builder.add_edge("matcher", "advisor")
    builder.set_entry_point("researcher")
    return builder.build()


def run_job_graph(
    model: LlamaCppModel,
    candidate: CandidateProfile,
    job: JobDocument,
) -> StrandsGraphRunResult:
    """Run the multi-agent graph and assemble the final match deterministically."""
    graph_result = build_job_graph(model)(_graph_task(candidate, job))

    analysis = _node_output(graph_result, "researcher", JobAnalysis)
    assessment = _node_output(graph_result, "matcher", MatchAssessment)
    decision = _node_output(graph_result, "advisor", RecommendationDecision)

    validate_job_grounding(analysis, job)
    matching = MatchResult(
        job_id=assessment.job_id,
        score=decision.score,
        matching_skills=assessment.matching_skills,
        missing_skills=assessment.missing_skills,
        strengths=assessment.strengths,
        concerns=assessment.concerns,
        reason=decision.reason,
        recommendation=decision.recommendation,
        supported_claims=assessment.supported_claims,
    )
    validate_match_grounding(matching, candidate, analysis)

    return StrandsGraphRunResult(
        analysis=analysis,
        assessment=assessment,
        matching=matching,
        graph_result=graph_result,
    )


def _graph_task(candidate: CandidateProfile, job: JobDocument) -> str:
    """Build the shared graph input; downstream nodes also receive prior outputs."""
    return f"""\
Analyze and assess this job for the candidate. /no_think

<candidate_profile>
{json.dumps(candidate.model_dump(mode="json"), indent=2)}
</candidate_profile>

<job>
Job ID: {job.job_id}
Source: {job.source}

{job.content}
</job>
"""


def _node_output[T](graph_result: GraphResult, node_id: str, expected_type: type[T]) -> T:
    """Return a node's typed structured output or raise a useful graph error."""
    node_result = graph_result.results.get(node_id)
    if node_result is None:
        raise ValueError(f"Graph did not return a result for {node_id}")
    if not isinstance(node_result.result, AgentResult):
        raise TypeError(f"Graph node {node_id} did not return an AgentResult")

    output = node_result.result.structured_output
    if not isinstance(output, expected_type):
        raise TypeError(
            f"Graph node {node_id} did not return {expected_type.__name__} "
            f"(stop reason: {node_result.result.stop_reason})"
        )
    return output
