"""Defines the nodes used in the job graph framework."""
from typing import Literal
from langgraph.runtime import Runtime
from langchain_core.prompts import ChatPromptTemplate
from core.models.job import JobAnalysis
from core.models.match import MatchResult
from core.prompts.job_analysis import SYSTEM_PROMPT as JOB_ANALYSIS_SYSTEM_PROMPT, job_analysis_prompt
from core.prompts.matching import matching_prompt
from evaluation.baseline import validate_job_grounding, validate_match_grounding
from frameworks.langgraph.state import (
    GraphContext,
    JobGraphState
)
from frameworks.langgraph.models import MatchAssessment, validate_assessment, HumanReview, RecommendationDecision
from langgraph.types import interrupt


def analyze_job(
    state: JobGraphState,
    runtime: Runtime[GraphContext],
) -> dict[str, object]:
    """Analyzes a job and returns the analysis results."""
    llm = runtime.context.llm
    job = state["job"]

    prompt = ChatPromptTemplate.from_messages([
        ("system", JOB_ANALYSIS_SYSTEM_PROMPT),
        ("user", "{job_data}"),
    ])
    structured_llm = llm.with_structured_output(
        JobAnalysis,
        method="json_schema",
        strict=True,
        include_raw=True,
    )
    chain = prompt | structured_llm

    last_error: Exception | None = None
    correction: str | None = None

    for _ in range(runtime.context.max_retries+1):
        result = chain.invoke({
            "job_data": job_analysis_prompt(job, correction)
        })

        try:

            if result["parsing_error"]:
                raise ValueError(str(result["parsing_error"]))

            analysis = result["parsed"]
            if not isinstance(analysis, JobAnalysis):
                raise TypeError("Analysis is not of type JobAnalysis")

            validate_job_grounding(analysis, job)
            
            return {"analysis": analysis}
        except (ValueError, TypeError) as error:
            last_error = error
            correction = str(error)
            continue

    raise RuntimeError("Failed to analyze job") from last_error


def assess_match(
    state: JobGraphState,
    runtime: Runtime[GraphContext],
) -> dict[str, object]:
    """Assesses the match between a job and a candidate."""

    llm = runtime.context.llm

    candidate = state["candidate"]
    analysis = state["analysis"]

    system_prompt = """
    You are an expert in matching candidates to jobs.
    Assess the match based on the provided candidate and job analysis.
    Provide a structured assessment according to the MatchAssessment schema.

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
    - Return every field required by the response schema.
    - Use the job ID unchanged.
    """

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("user", "{matching_data}"),
    ])
    structured_llm = llm.with_structured_output(
        MatchAssessment,
        method="json_schema",
        strict=True,
        include_raw=True,
    )
    chain = prompt | structured_llm

    last_error: Exception | None = None
    correction: str | None = None

    for _ in range(runtime.context.max_retries+1):
        retry = (
            f"\nCorrect this validation problem from the prior attempt:\n{correction}"
            if correction
            else ""
        )
        allowed_skills = [
            *analysis.required_skills,
            *analysis.preferred_skills,
        ]
        allowed_skills_text = "\n".join(f"- {skill}" for skill in allowed_skills)
        matching_data_prompt = f"""
Classify only the following job skills:

<allowed_skills>
{allowed_skills_text}
</allowed_skills>

Strict rules:
- Use only exact strings from allowed_skills.
- Classify every allowed skill exactly once.
- Put each skill in either matching_skills or missing_skills.
- Do not copy unrelated skills from CandidateProfile.
- Do not add synonyms or inferred skills.

<candidate_profile>
{candidate.model_dump_json(indent=2)}
</candidate_profile>

<job_analysis>
{analysis.model_dump_json(indent=2)}
</job_analysis>

{retry}
"""

        result = chain.invoke({
            "matching_data": matching_data_prompt
        })

        try:
            if result["parsing_error"]:
                raise ValueError(f"Parsing error: {result['parsing_error']}")
            
            assessment = result["parsed"]
            if not isinstance(assessment, MatchAssessment):
                    raise TypeError("Assessment is not of type MatchAssessment")
            
            # validate_assessment(assessment, candidate, analysis)

            return {"assessment": assessment}
        except (ValueError, TypeError) as error:
            last_error = error
            correction = (
                f"{error}\n"
                "Regenerate the assessment using only the exact entries in "
                "allowed_skills. Do not copy the candidate's complete skills list."
            )

    raise RuntimeError(f"Failed after {runtime.context.max_retries+1} attempts. Last error: {last_error}")


def recommend(
    state: JobGraphState,
    runtime: Runtime[GraphContext],
) -> dict[str, object]:
    """Generates a recommendation based on the job and candidate analysis."""
    llm = runtime.context.llm

    analysis = state["analysis"]
    assessment = state["assessment"]

    system_prompt = f"""
    Review the Analysis and Assessment supplied in context.
    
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
    """

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("user", "{recommendation_data}"),
    ])
    structured_llm = llm.with_structured_output(
        RecommendationDecision,
        method="json_schema",
        strict=True,
        include_raw=True,
    )
    chain = prompt | structured_llm

    last_error: Exception | None = None
    correction: str | None = None
    for _ in range(runtime.context.max_retries+1):
        retry = (
            f"\nCorrect this validation problem from the prior attempt:\n{correction}"
            if correction
            else ""
        )

        recommendation_data_prompt = f"""
            <analysis>
            {analysis.model_dump_json(indent=2)}
            </analysis>

            <assessment>
            {assessment.model_dump_json(indent=2)}
            </assessment>

            {retry}
            """ 
        result = chain.invoke({
            "recommendation_data":  recommendation_data_prompt
        })
        try:
            if result["parsing_error"]:
                raise ValueError(f"Parsing error: {result['parsing_error']}")
            
            decision = result["parsed"]
            if not isinstance(decision, RecommendationDecision):
                raise TypeError("Result is not of type RecommendationDecision")

            match_result = MatchResult(
                job_id=assessment.job_id,
                matching_skills=assessment.matching_skills,
                missing_skills=assessment.missing_skills,
                strengths=assessment.strengths,
                concerns=assessment.concerns,
                supported_claims=assessment.supported_claims,
                score=decision.score,
                reason=decision.reason,
                recommendation=decision.recommendation,
            )
            
            # validate_match_grounding(match_result, state["candidate"], analysis)

            return {"result": match_result}
        except (ValueError, TypeError) as error:
            last_error = error
            correction = str(error)
            continue

    raise RuntimeError(f"Failed after {runtime.context.max_retries+1} attempts") from last_error


def human_review(state: JobGraphState) -> dict[str, object]:
    """Perform human review of the recommendation."""
    result = state["result"]

    decision = interrupt(
        {
            "job_id": result.job_id,
            "score": result.score,
            "recommendation": result.recommendation,
            "reason": result.reason
        },
        response_schema=HumanReview,
    ) 

    return {"human_review": decision}


def revise_recommendation(
    state: JobGraphState,
    runtime: Runtime[GraphContext],
) -> dict[str, object]:
    """Revise the recommendation based on human review."""

    llm = runtime.context.llm

    analysis = state["analysis"]
    assessment = state["assessment"]
    match_result = state["result"]
    human_review_notes = state["human_review"].notes
    decision = state["human_review"].decision

    if decision != "needs_more_info" or not human_review_notes.strip():
        raise ValueError("Human review indicates more information is needed, but no notes were provided.")

    system_prompt = (
        "Revised match result based on notes, analysis, and assessment.\n"
        "Rules:\n"
        "1. Incorporate human review notes into the revised match result.\n"
        "2. Ensure consistency with the original analysis and assessment.\n"
        "3. Maintain the structure and type of MatchResult.\n"
        "4. Provide clear reasoning for any changes made.\n"
        "5. Only score, reason, and recommendation may change\n"
        "6. Human notes cannot introduce new candidate experience.\n"
    )
    user_prompt = (
        "Compare match result based on notes, analysis, and assessment."
        "\n<match_result>{match_result}</match_result>\n"
        "\n<analysis>{analysis}</analysis>\n"
        "\n<assessment>{assessment}</assessment>\n"
        "\n<human_review_notes>{human_review_notes}</human_review_notes>\n"
    )

    structured_llm = llm.with_structured_output(
        MatchResult,
        method="json_schema", 
        include_raw=True, 
        strict=True,
    )

    messages = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("user", user_prompt)
    ])

    chain = messages | structured_llm

    result = chain.invoke(
        {
            "analysis": analysis.model_dump_json(indent=2),
            "assessment": assessment.model_dump_json(indent=2),
            "match_result": match_result.model_dump_json(indent=2),
            "human_review_notes": human_review_notes,
        }
    )

    if result["parsing_error"]:
        raise ValueError(f"Parsing error: {result['parsing_error']}")
    
    revised_result = result["parsed"]
    if not isinstance(revised_result, MatchResult):
        raise TypeError("Result is not of type MatchResult")

    validate_match_grounding(revised_result, state["candidate"], analysis)
    
    return {
        "result": revised_result,
        "revision_notes": human_review_notes,
    }


def route_after_recommendation(
    state: JobGraphState
) -> Literal["review", "finish"]:
    """Determine the next step after a recommendation."""
    result = state["result"]
    return "finish" if result.score < 50 else "review"


def route_after_human_review(
    state: JobGraphState
) -> Literal["revise", "finish"]:
    """Determine the next step after a human review."""
    decision = state["human_review"].decision
    return "revise" if decision == "needs_more_info" else "finish"