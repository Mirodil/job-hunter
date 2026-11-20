

from core.models.candidate import CandidateProfile
from frameworks.langgraph.models import HumanReview
from frameworks.langgraph.state import GraphContext
from tools.job_search import JobDocument
from langgraph.types import Command


def start_job(
    graph,
    context: GraphContext,
    candidate: CandidateProfile,
    job: JobDocument,
    thread_id: str,
) -> dict[str, object]:

    config = {
        "configurable": {
            "thread_id": thread_id,
        },
    }
    return graph.invoke(        
        {
            "candidate": candidate,
            "job": job,
        },
        config=config,
        context=context,
    )


def resume_job(
    graph,
    context: GraphContext,
    thread_id: str,
    review: HumanReview,
) -> dict[str, object]:
    config = {
        "configurable": {
            "thread_id": thread_id,
        },
    }
    return graph.invoke(
        Command(resume=review.model_dump()),
        config=config,
        context=context,
    )