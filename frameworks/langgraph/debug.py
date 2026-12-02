from core.config import Settings
from frameworks.langchain.runner import extract_candidate
from frameworks.langgraph.graph import build_graph
from frameworks.langgraph.model import create_chat_model
from frameworks.langgraph.models import HumanReview
from frameworks.langgraph.runner import resume_job, start_job
from frameworks.langgraph.state import GraphContext
from tools.job_search import load_job_documents
from tools.profile import load_profile_documents

settings = Settings()

docs = load_profile_documents(settings.data_dir).documents
jobs = load_job_documents(settings.data_dir / "jobs").jobs

llm = create_chat_model(settings)

candidate, _ = extract_candidate(llm, docs)

max_attempts = 2
graph = build_graph(max_attempts=max_attempts + 1)
context = GraphContext(llm, max_attempts)

thread_id = "thread_1"
result = start_job(graph, context, candidate, jobs[0], thread_id)

assert "__interrupt__" in result
print(result["__interrupt__"])

human_review = HumanReview(decision="approve", notes="")
resume_result = resume_job(graph, context, thread_id, human_review)

assert "__interrupt__" not in resume_result
print(resume_result["result"])
