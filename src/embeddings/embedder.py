"""Token-length filtering and OpenRouter embedding generation for movie records."""

from pathlib import Path

from openai import OpenAI
import pandas as pd
import tiktoken

from src.config.settings import settings


def create_openrouter_client(
    api_key: str | None = None,
    base_url: str = settings.openrouter_base_url,
) -> OpenAI:
    """Create an OpenAI-compatible client configured for OpenRouter."""
    resolved_key = api_key or settings.get_openrouter_api_key()
    return OpenAI(api_key=resolved_key, base_url=base_url)


def count_tokens(text: str, encoding_name: str = settings.embedding_encoding) -> int:
    """Count the number of tokens in a text string using tiktoken."""
    encoding = tiktoken.get_encoding(encoding_name)
    return len(encoding.encode(text))


def filter_by_token_limit(
    df: pd.DataFrame,
    text_column: str = "combined_info",
    max_tokens: int = settings.max_embedding_tokens,
    encoding_name: str = settings.embedding_encoding,
) -> pd.DataFrame:
    """Filter out rows whose text exceeds the embedding model token limit."""
    encoding = tiktoken.get_encoding(encoding_name)
    filtered = df.copy()
    filtered["n_tokens"] = filtered[text_column].apply(lambda x: len(encoding.encode(str(x))))
    return filtered[filtered["n_tokens"] <= max_tokens].reset_index(drop=True)


def get_openrouter_embedding(
    text: str,
    client: OpenAI | None = None,
    model: str = settings.embedding_model,
) -> list[float]:
    """Generate a single embedding vector using the OpenRouter Embeddings API."""
    if client is None:
        client = create_openrouter_client()
    cleaned = str(text).replace("\n", " ")
    response = client.embeddings.create(input=[cleaned], model=model)
    return response.data[0].embedding


def generate_embeddings(
    df: pd.DataFrame,
    source_column: str = "overview",
    text_column: str = "combined_info",
    model: str = settings.embedding_model,
    max_tokens: int = settings.max_embedding_tokens,
    encoding_name: str = settings.embedding_encoding,
    client: OpenAI | None = None,
) -> pd.DataFrame:
    """Filter by token limit, compute embeddings via OpenRouter, and normalize columns."""
    if client is None:
        client = create_openrouter_client()

    result = filter_by_token_limit(
        df,
        text_column=text_column,
        max_tokens=max_tokens,
        encoding_name=encoding_name,
    )
    result["vector"] = result[source_column].apply(
        lambda x: get_openrouter_embedding(str(x), client=client, model=model)
    )
    if text_column != "text":
        result = result.rename(columns={text_column: "text"})
    return result


def save_embeddings_pickle(df: pd.DataFrame, output_path: str | Path) -> Path:
    """Persist the embedded movie DataFrame to a pickle file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_pickle(path)
    return path
