"""Prompt engineering templates and builders."""

from src.prompt_engineering.prompts import (
    DEMOGRAPHIC_USER_INFO_TEMPLATE,
    STRUCTURED_RECOMMENDATION_TEMPLATE,
    TEMPLATE_PREFIX,
    TEMPLATE_SUFFIX,
    build_demographic_prompt,
    build_structured_prompt,
)

__all__ = [
    "DEMOGRAPHIC_USER_INFO_TEMPLATE",
    "STRUCTURED_RECOMMENDATION_TEMPLATE",
    "TEMPLATE_PREFIX",
    "TEMPLATE_SUFFIX",
    "build_demographic_prompt",
    "build_structured_prompt",
]
