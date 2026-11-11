"""Agent tools for LlamaIndex, such as creating query engine tools for candidate experience."""

from llama_index.core import VectorStoreIndex
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.core.tools import QueryEngineTool
from llama_index.llms.openai_like import OpenAILike


def create_experience_tool(
    llm: OpenAILike,
    index: VectorStoreIndex,
    similarity_top_k: int = 4,
) -> QueryEngineTool:
    """Create a query engine tool for searching candidate experience."""
    query_engine = index.as_query_engine(llm=llm, similarity_top_k=similarity_top_k, verbose=True)
    experience_tool = QueryEngineTool.from_defaults(
        query_engine=query_engine,
        name="search_candidate_experience",
        description=(
            "Search candidate-owned documents for evidence relevant to a job requirement."
        ),
    )
    return experience_tool


def create_function_agent(
    llm: OpenAILike,
    index: VectorStoreIndex,
    similarity_top_k: int = 4,
) -> FunctionAgent:
    """Create a function agent for candidate experience search."""

    experience_tool = create_experience_tool(
        llm=llm,
        index=index,
        similarity_top_k=similarity_top_k,
    )

    agent = FunctionAgent(
        tools=[experience_tool],
        llm=llm,
        system_prompt=(
            "Always search candidate documents before answering. "
            "Cite the source and never invent candidate experience."
        ),
    )
    return agent
