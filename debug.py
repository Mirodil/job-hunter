
# ## 2. Test candidate extraction
# from core.config import get_settings
# from frameworks.langchain.runner import create_chat_model, extract_candidate
# from tools.profile import load_profile_documents

# settings = get_settings()
# documents = load_profile_documents(settings.data_dir).documents
# llm = create_chat_model(settings)

# profile, raw = extract_candidate(llm, documents)

# print(profile.model_dump_json(indent=2))
# print("Usage:", raw.usage_metadata)
# print("Metadata:", raw.response_metadata)


# ## 3. Test job analysis
# from core.config import get_settings
# from frameworks.langchain.runner import create_chat_model, extract_job_analysis
# from tools.job_search import load_job_documents

# settings = get_settings()
# jobs = load_job_documents(settings.data_dir / "jobs").jobs
# llm = create_chat_model(settings)

# analysis, raw = extract_job_analysis(llm, jobs[0])

# print(analysis.model_dump_json(indent=2))
# print("Usage:", raw.usage_metadata)
# print("Metadata:", raw.response_metadata)


# # 5. Test Implement matching
# from core.config import get_settings
# from frameworks.langchain.runner import (
#     create_chat_model, 
#     extract_candidate,
#     extract_job_analysis,
#     extract_matching,    
# )
# from tools.job_search import load_job_documents
# from tools.profile import load_profile_documents

# settings = get_settings()
# documents = load_profile_documents(settings.data_dir).documents
# jobs = load_job_documents(settings.data_dir / "jobs").jobs

# llm = create_chat_model(settings)

# print("Extracting candidate...")
# candidate, _ = extract_candidate(
#     llm, 
#     documents, 
#     max_retries=settings.llm_max_retries,
# )

# print("Extracting job analysis...")
# analysis, _ = extract_job_analysis(llm, jobs[0])

# print("Extracting matching...")
# matching, raw = extract_matching(llm, candidate, analysis)

# print(matching.model_dump_json(indent=2))
# print("Usage:", raw.usage_metadata)
# print("Metadata:", raw.response_metadata)


# # 5. Test Implement matching
# from core.config import get_settings
# from frameworks.langchain.runner import (
#     create_chat_model, 
#     extract_candidate,
#     run_job,
# )
# from tools.job_search import load_job_documents
# from tools.profile import load_profile_documents

# settings = get_settings()
# documents = load_profile_documents(settings.data_dir).documents
# jobs = load_job_documents(settings.data_dir / "jobs").jobs

# llm = create_chat_model(settings)

# print("Extracting candidate...")
# candidate, _ = extract_candidate(
#     llm, 
#     documents, 
#     max_retries=settings.llm_max_retries,
# )

# for job in jobs:
#     analysis, matching = run_job(llm, candidate, job)
#     print(matching.model_dump_json(indent=2))

# # 8. Add a LangChain tool experiment
# from core.config import get_settings
# from frameworks.langchain.agent import create_job_agent
# from frameworks.langchain.runner import create_chat_model

# settings = get_settings()
# llm = create_chat_model(settings)
# agent = create_job_agent(llm, settings)

# result = agent.invoke(
#     {
#         "messages": [
#             {
#                 "role": "user",
#                 "content": (
#                     "Find saved jobs mentioning TypeScript "
#                     "and summarize the best three."
#                 ),
#             },
#         ]
#     },
#     config={"recursion_limit": 6},
# )

# print(result["messages"][-1].content)

# 9. Add batch processing and artifacts
from core.config import get_settings
from frameworks.langchain.batch import run_langchain_batch

summary = run_langchain_batch(
    get_settings(),
    limit=1,
    progress=print,
)

print(summary)