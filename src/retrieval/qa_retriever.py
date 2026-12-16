"""Similarity search and RetrievalQA recommendation chains using OpenRouter."""

from typing import Any

from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_community.vectorstores import LanceDB
from langchain_openai import ChatOpenAI
import pandas as pd

from src.config.settings import settings


def similarity_search(
    docsearch: LanceDB,
    query: str,
    k: int = 4,
) -> list[Any]:
    """Perform semantic similarity search against the LanceDB vector store."""
    return docsearch.similarity_search(query, k=k)


def filter_movies_by_genre(df: pd.DataFrame, genre: str) -> pd.DataFrame:
    """Filter a movies DataFrame to entries containing the target genre."""
    target = genre.strip().lower()
    return df[
        df["genres"].apply(lambda genres: any(g.lower() == target for g in genres))
    ].reset_index(drop=True)


def build_retrieval_qa(
    docsearch: LanceDB,
    prompt: PromptTemplate | None = None,
    search_kwargs: dict[str, Any] | None = None,
    api_key: str | None = None,
    model_name: str = settings.llm_model,
    base_url: str = settings.openrouter_base_url,
) -> RetrievalQA:
    """Build a LangChain RetrievalQA chain backed by OpenRouter ChatOpenAI."""
    resolved_key = api_key or settings.get_openrouter_api_key()
    llm = ChatOpenAI(
        model=model_name,
        temperature=0.0,
        api_key=resolved_key,
        base_url=base_url,
    )
    retriever = docsearch.as_retriever(search_kwargs=search_kwargs or {})
    chain_type_kwargs = {"prompt": prompt} if prompt is not None else {}

    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs=chain_type_kwargs,
    )


def query_recommendations(
    docsearch: LanceDB,
    query: str,
    prompt: PromptTemplate | None = None,
    search_kwargs: dict[str, Any] | None = None,
    api_key: str | None = None,
    model_name: str = settings.llm_model,
) -> dict[str, Any]:
    """Run a RetrievalQA query and return the answer with source documents."""
    qa_chain = build_retrieval_qa(
        docsearch=docsearch,
        prompt=prompt,
        search_kwargs=search_kwargs,
        api_key=api_key,
        model_name=model_name,
    )
    return qa_chain.invoke({"query": query})
