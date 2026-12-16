"""Content-based recommender using user demographics and watch-history ratings."""

from typing import Any

from langchain.prompts import PromptTemplate
from langchain_community.vectorstores import LanceDB
import pandas as pd

from src.prompt_engineering.prompts import TEMPLATE_PREFIX, TEMPLATE_SUFFIX
from src.retrieval.qa_retriever import query_recommendations

DEFAULT_USER_PROFILES: dict[str, Any] = {
    "username": ["Alice", "Bob"],
    "age": [25, 32],
    "gender": ["F", "M"],
    "movies": [
        [("Transformers: The Last Knight", 7), ("Pokémon: Spell of the Unknown", 5)],
        [("Bon Cop Bad Cop 2", 8), ("Goon: Last of the Enforcers", 9)],
    ],
}

USER_HISTORY_INFO_TEMPLATE = """This is what we know about the user, and you can use this information to better tune your research:
Age: {age}
Gender: {gender}
Movies already seen alongside with rating: {movies}"""


def build_user_profile_dataframe(
    raw_profiles: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Build a user profile DataFrame with movie-rating dictionaries."""
    source = raw_profiles if raw_profiles is not None else DEFAULT_USER_PROFILES
    data = {
        "username": list(source["username"]),
        "age": list(source["age"]),
        "gender": list(source["gender"]),
        "movies": [
            dict(row_movies) if not isinstance(row_movies, dict) else dict(row_movies)
            for row_movies in source["movies"]
        ],
    }
    return pd.DataFrame(data)


def format_watched_movies(movies_ratings: dict[str, int | float]) -> str:
    """Format a user's watched movies and ratings into prompt-ready lines."""
    lines = [f"Movie: {movie}, Rating: {rating}" for movie, rating in movies_ratings.items()]
    return "\n".join(lines) + ("\n" if lines else "")


def build_user_profile_prompt(
    df_users: pd.DataFrame,
    username: str,
) -> PromptTemplate:
    """Construct a personalized PromptTemplate for a given username."""
    user_rows = df_users.loc[df_users["username"] == username]
    if user_rows.empty:
        raise ValueError(f"User '{username}' not found in user profiles.")

    row = user_rows.iloc[0]
    movies_str = format_watched_movies(row["movies"])
    user_info = USER_HISTORY_INFO_TEMPLATE.format(
        age=row["age"],
        gender=row["gender"],
        movies=movies_str,
    )
    combined_template = f"{TEMPLATE_PREFIX}\n{user_info}\n{TEMPLATE_SUFFIX}"
    return PromptTemplate(
        template=combined_template,
        input_variables=["context", "question"],
    )


def recommend_for_user(
    docsearch: LanceDB,
    df_users: pd.DataFrame,
    username: str,
    query: str = "Can you suggest me some action movie based on my background?",
    api_key: str | None = None,
    model_name: str | None = None,
) -> dict[str, Any]:
    """Generate personalized movie recommendations for a user profile."""
    prompt = build_user_profile_prompt(df_users=df_users, username=username)
    kwargs: dict[str, Any] = {
        "docsearch": docsearch,
        "query": query,
        "prompt": prompt,
        "api_key": api_key,
    }
    if model_name:
        kwargs["model_name"] = model_name
    return query_recommendations(**kwargs)
