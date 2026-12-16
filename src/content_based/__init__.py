"""Content-based personalized movie recommendation module."""

from src.content_based.user_recommender import (
    DEFAULT_USER_PROFILES,
    USER_HISTORY_INFO_TEMPLATE,
    build_user_profile_dataframe,
    build_user_profile_prompt,
    format_watched_movies,
    recommend_for_user,
)

__all__ = [
    "DEFAULT_USER_PROFILES",
    "USER_HISTORY_INFO_TEMPLATE",
    "build_user_profile_dataframe",
    "build_user_profile_prompt",
    "format_watched_movies",
    "recommend_for_user",
]
