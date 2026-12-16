"""Prompt templates for structured and demographic-aware movie recommendations."""

from langchain.prompts import PromptTemplate

STRUCTURED_RECOMMENDATION_TEMPLATE = """You are a movie recommender system that helps users find movies that match their preferences.
Use the following pieces of context to answer the question at the end.
For each question, suggest three movies, with a short description of the plot and the reason why the user might like it.
If you don't know the answer, just say that you don't know, don't try to make up an answer.

{context}

Question: {question}
Your response:"""

TEMPLATE_PREFIX = """You are a movie recommender system that helps users find movies that match their preferences.
Use the following pieces of context to answer the question at the end.
If you don't know the answer, just say that you don't know, don't try to make up an answer.

{context}"""

DEMOGRAPHIC_USER_INFO_TEMPLATE = """This is what we know about the user, and you can use this information to better tune your research:
Age: {age}
Gender: {gender}"""

TEMPLATE_SUFFIX = """Question: {question}
Your response:"""


def build_structured_prompt() -> PromptTemplate:
    """Create a PromptTemplate that returns three movies with plot and rationale."""
    return PromptTemplate(
        template=STRUCTURED_RECOMMENDATION_TEMPLATE,
        input_variables=["context", "question"],
    )


def build_demographic_prompt(age: int, gender: str) -> PromptTemplate:
    """Create a PromptTemplate enriched with user age and gender."""
    user_info = DEMOGRAPHIC_USER_INFO_TEMPLATE.format(age=age, gender=gender)
    combined_template = f"{TEMPLATE_PREFIX}\n{user_info}\n{TEMPLATE_SUFFIX}"
    return PromptTemplate(
        template=combined_template,
        input_variables=["context", "question"],
    )
