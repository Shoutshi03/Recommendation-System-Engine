"""Retrieval, filtered search, and conversational agent module."""

from src.retrieval.conversational_agent import (
    DEFAULT_AGENT_SYSTEM_MESSAGE,
    build_conversational_agent,
    run_conversational_query,
)
from src.retrieval.qa_retriever import (
    build_retrieval_qa,
    filter_movies_by_genre,
    query_recommendations,
    similarity_search,
)

__all__ = [
    "DEFAULT_AGENT_SYSTEM_MESSAGE",
    "build_conversational_agent",
    "build_retrieval_qa",
    "filter_movies_by_genre",
    "query_recommendations",
    "run_conversational_query",
    "similarity_search",
]
