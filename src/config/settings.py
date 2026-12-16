"""Centralized configuration for the Recommendation System Engine."""

from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables with defaults."""

    movies_csv_path: Path = Path(
        os.getenv("MOVIES_CSV_PATH", str(DATA_DIR / "movies_metadata.csv"))
    )
    movies_pkl_path: Path = Path(
        os.getenv("MOVIES_PKL_PATH", str(DATA_DIR / "movies.pkl"))
    )
    lancedb_uri: str = os.getenv("LANCEDB_URI", str(DATA_DIR / "sample-lancedb"))
    lancedb_table_name: str = os.getenv("LANCEDB_TABLE_NAME", "movies")

    openrouter_base_url: str = os.getenv(
        "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"
    )
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL", "openai/text-embedding-ada-002"
    )
    llm_model: str = os.getenv("LLM_MODEL", "openai/gpt-3.5-turbo")
    embedding_encoding: str = os.getenv("EMBEDDING_ENCODING", "cl100k_base")
    max_embedding_tokens: int = int(os.getenv("MAX_EMBEDDING_TOKENS", "8000"))

    @staticmethod
    def get_openrouter_api_key() -> str:
        """Return the OpenRouter API key or raise a clear error if missing."""
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "OPENROUTER_API_KEY environment variable is not set. "
                "Copy .env.example to .env and provide your OpenRouter API key."
            )
        return api_key


settings = Settings()
