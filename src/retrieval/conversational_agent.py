"""Conversational retrieval agent with token-buffered memory using OpenRouter."""

from typing import Any

from langchain.agents.agent_toolkits import (
    create_conversational_retrieval_agent,
    create_retriever_tool,
)
from langchain.agents.openai_functions_agent.agent_token_buffer_memory import (
    AgentTokenBufferMemory,
)
from langchain.agents.openai_functions_agent.base import OpenAIFunctionsAgent
from langchain.prompts import MessagesPlaceholder
from langchain.schema.messages import SystemMessage
from langchain_community.vectorstores import LanceDB
from langchain_openai import ChatOpenAI

from src.config.settings import settings

DEFAULT_AGENT_SYSTEM_MESSAGE = (
    "Do your best to answer the questions. "
    "If there are more than one argument for the single-input tool, "
    "reason step by step and treat them as single input. "
    "Relevant information, only if necessary."
)


def build_conversational_agent(
    docsearch: LanceDB,
    model_name: str = settings.llm_model,
    temperature: float = 0.0,
    verbose: bool = True,
    api_key: str | None = None,
    base_url: str = settings.openrouter_base_url,
) -> Any:
    """Create a conversational retrieval agent backed by OpenRouter and LanceDB."""
    resolved_key = api_key or settings.get_openrouter_api_key()
    llm = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        api_key=resolved_key,
        base_url=base_url,
    )

    retriever_tool = create_retriever_tool(
        docsearch.as_retriever(),
        name="search_movies",
        description=(
            "Searches and returns movie titles, overviews, genres, and ratings "
            "matching the user's preferences."
        ),
    )

    system_message = SystemMessage(content=DEFAULT_AGENT_SYSTEM_MESSAGE)
    memory_key = "history"
    memory = AgentTokenBufferMemory(memory_key=memory_key, llm=llm)
    prompt = OpenAIFunctionsAgent.create_prompt(
        system_message=system_message,
        extra_prompt_messages=[MessagesPlaceholder(variable_name=memory_key)],
    )

    return create_conversational_retrieval_agent(
        llm=llm,
        tools=[retriever_tool],
        prompt=prompt,
        memory=memory,
        verbose=verbose,
    )


def run_conversational_query(agent_executor: Any, query: str) -> dict[str, Any]:
    """Execute a natural-language query against the conversational retrieval agent."""
    return agent_executor.invoke({"input": query})
