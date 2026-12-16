"""LanceDB connection, table creation, and LangChain vector store wrapper."""

from pathlib import Path
from typing import Any

from langchain_community.vectorstores import LanceDB
from langchain_openai import OpenAIEmbeddings
import lancedb
import pandas as pd

from src.config.settings import settings


def load_movies_pickle(pkl_path: str | Path = settings.movies_pkl_path) -> pd.DataFrame:
    """Load the precomputed movies DataFrame containing vectors and text."""
    path = Path(pkl_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Embeddings pickle not found at '{path}'. "
            "Run the embeddings stage first to generate movies.pkl."
        )
    return pd.read_pickle(path)


def connect_lancedb(uri: str = settings.lancedb_uri) -> lancedb.DBConnection:
    """Connect to (or create) a local LanceDB database."""
    Path(uri).parent.mkdir(parents=True, exist_ok=True)
    return lancedb.connect(uri)


def create_movies_table(
    df: pd.DataFrame,
    uri: str = settings.lancedb_uri,
    table_name: str = settings.lancedb_table_name,
    mode: str = "overwrite",
) -> Any:
    """Create or overwrite a LanceDB table from the embedded movies DataFrame."""
    db = connect_lancedb(uri)
    return db.create_table(table_name, df, mode=mode)


def get_langchain_vectorstore(
    uri: str = settings.lancedb_uri,
    table_name: str = settings.lancedb_table_name,
    api_key: str | None = None,
    embedding_model: str = settings.embedding_model,
    base_url: str = settings.openrouter_base_url,
) -> LanceDB:
    """Return a LangChain LanceDB vector store backed by OpenRouter embeddings."""
    resolved_key = api_key or settings.get_openrouter_api_key()
    db = connect_lancedb(uri)
    table = db.open_table(table_name)
    embeddings = OpenAIEmbeddings(
        model=embedding_model,
        api_key=resolved_key,
        base_url=base_url,
    )
    return LanceDB(connection=table, embedding=embeddings)
