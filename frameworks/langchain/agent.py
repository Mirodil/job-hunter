""" 
Experimental agent module for LangChain integration.
"""

from langchain.agents import create_agent
from langchain_openai import ChatOpenAI

from core.config import Settings
from frameworks.langchain.tools import create_job_search_tool

def create_job_agent(
        llm: ChatOpenAI,
        setttings: Settings,
):
    job_search_tool = create_job_search_tool(setttings)

    return create_agent(
        model=llm,
        tools=[job_search_tool],
        system_prompt=(
            "You inspect locally saved job descriptions. "
            "Always use search_saved_jobs before answering. "
            "Only discuss jobs returned by the tool. "
            "Never invent jobs or claim that an application was submitted."
        )
    )
