"""Preprocess raw TMDB/IMDb movie metadata into clean text and weighted ratings."""

import ast
from pathlib import Path
from typing import Any

import pandas as pd


def calculate_weighted_rate(
    vote_average: float,
    vote_count: float,
    min_vote_count: float = 10.0,
    mean_vote: float = 5.0,
) -> float:
    """Compute the IMDb-style weighted rating for a movie.

    Formula: (v / (v + m)) * R + (m / (v + m)) * C
    """
    total = vote_count + min_vote_count
    if total == 0:
        return mean_vote
    return (vote_count / total) * vote_average + (min_vote_count / total) * mean_vote


def parse_genres(raw_genres: Any) -> list[str]:
    """Convert a stringified list of genre dicts into a list of genre names."""
    if isinstance(raw_genres, list):
        return [
            item["name"] if isinstance(item, dict) and "name" in item else str(item)
            for item in raw_genres
        ]
    if pd.isna(raw_genres) or not isinstance(raw_genres, str):
        return []
    parsed = ast.literal_eval(raw_genres)
    return [genre["name"] for genre in parsed if isinstance(genre, dict) and "name" in genre]


def build_combined_info(row: pd.Series) -> str:
    """Format title, overview, genres, and weighted rating into a single text record."""
    genres_str = ", ".join(row["genres"])
    return (
        f"Title: {row['title']}. "
        f"Overview: {row['overview']} "
        f"Genres: {genres_str}. "
        f"Rating: {row['weighted_rate']}"
    )


def load_raw_metadata(csv_path: str | Path) -> pd.DataFrame:
    """Load the raw movies metadata CSV file."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Metadata CSV not found at '{path}'. "
            "Place movies_metadata.csv in the data/ directory."
        )
    return pd.read_csv(path, low_memory=False)


def preprocess_movies(
    df: pd.DataFrame,
    vote_quantile: float = 0.95,
) -> pd.DataFrame:
    """Clean movie metadata, compute weighted ratings, and build combined text."""
    md = df.copy()
    md["genres"] = md["genres"].apply(parse_genres)

    valid_votes = md[md["vote_count"].notnull()]["vote_count"].astype(int)
    min_vote_count = float(valid_votes.quantile(vote_quantile)) if len(valid_votes) else 10.0

    md["weighted_rate"] = md.apply(
        lambda row: calculate_weighted_rate(
            float(row["vote_average"]),
            float(row["vote_count"]),
            min_vote_count=min_vote_count,
        )
        if pd.notnull(row["vote_average"]) and pd.notnull(row["vote_count"])
        else None,
        axis=1,
    )

    md = md.dropna(subset=["genres", "title", "overview", "weighted_rate"])
    md_final = md[["genres", "title", "overview", "weighted_rate"]].reset_index(drop=True)
    md_final["combined_info"] = md_final.apply(build_combined_info, axis=1)
    return md_final
