"""Graph configuration for LangGraph nodes."""
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, END, StateGraph
from langgraph.types import RetryPolicy
from openai import APIConnectionError, APITimeoutError, InternalServerError
from core.models.candidate import CandidateProfile
from core.models.job import JobAnalysis
from core.models.match import MatchResult, Recommendation
from frameworks.langgraph.models import HumanReview, MatchAssessment
from frameworks.langgraph.state import (
    GraphContext,
    JobGraphState
)
from frameworks.langgraph.nodes import analyze_job, assess_match, human_review, recommend, revise_recommendation, route_after_human_review, route_after_recommendation
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from tools.job_search import JobDocument


def is_transient(error: Exception) -> bool:
    return isinstance(
        error,
        (APIConnectionError, APITimeoutError, InternalServerError),
    )

def build_graph(max_attempts: int):
    builder = StateGraph(JobGraphState, context_schema=GraphContext)

    retry_policy = RetryPolicy(
        max_attempts = max_attempts,
        initial_interval=1.0,
        backoff_factor=2.0,
        retry_on=is_transient,
    )

    # define nodes
    builder.add_node("analyze_job", analyze_job, retry_policy=retry_policy)
    builder.add_node("assess_match", assess_match, retry_policy=retry_policy)
    builder.add_node("recommend", recommend, retry_policy=retry_policy)
    builder.add_node("human_review", human_review)
    builder.add_node("revise_recommendation", revise_recommendation, retry_policy=retry_policy)
    
    # build graph
    builder.add_edge(START, "analyze_job")
    builder.add_edge("analyze_job", "assess_match")
    builder.add_edge("assess_match", "recommend")
    builder.add_conditional_edges(
        "recommend",
        route_after_recommendation,
        {
            "finish": END,
            "review": "human_review"
        }
    )
    builder.add_conditional_edges(
        "human_review",
        route_after_human_review,
        {
            "finish": END,
            "revise": "revise_recommendation"
        }
    )
    builder.add_edge("revise_recommendation", "human_review")

    serde = JsonPlusSerializer(
        allowed_msgpack_modules=[
            (CandidateProfile.__module__, CandidateProfile.__qualname__),
            (JobDocument.__module__, JobDocument.__qualname__),
            (JobAnalysis.__module__, JobAnalysis.__qualname__),
            (MatchAssessment.__module__, MatchAssessment.__qualname__),
            (MatchResult.__module__, MatchResult.__qualname__),
            (HumanReview.__module__, HumanReview.__qualname__),
            (Recommendation.__module__, Recommendation.__qualname__),
        ]
    )

    checkpointer = InMemorySaver(serde=serde)
    app = builder.compile(checkpointer=checkpointer)

    return app
