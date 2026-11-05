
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