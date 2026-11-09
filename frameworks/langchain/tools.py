"""
This module contains utility functions and classes for working with LangChain tools.
"""

import json

from langchain_core.tools import BaseTool, tool

from core.config import Settings
from tools.job_search import load_job_documents


def create_job_search_tool(settings: Settings) -> BaseTool:

    @tool
    def search_saved_jobs(query: str) -> str:
        """Search saved job documents based on the query."""
        jobs = load_job_documents(settings.data_dir / "jobs").jobs

        normalized_query = query.casefold()
        matches = []

        for job in jobs:
            searchable_text = "\n".join(
                [
                    job.title_hint,
                    job.location_hint or "",
                    job.content,
                ]
            ).casefold()

            if normalized_query in searchable_text:
                matches.append(
                    {
                        "job_id": job.job_id,
                        "source": job.source,
                        "title": job.title_hint,
                        "location": job.location_hint,
                        "excerpt": job.content[:500],
                    }
                )

        return json.dumps(matches[:5], indent=2)

    return search_saved_jobs
