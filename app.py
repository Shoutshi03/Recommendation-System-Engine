"""Streamlit web interface for the LLM-powered Movie Recommendation System Engine."""

import os
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config.settings import settings
from src.content_based.user_recommender import (
    build_user_profile_dataframe,
    recommend_for_user,
)
from src.data_preprocessing.preprocessor import load_raw_metadata, preprocess_movies
from src.embeddings.embedder import (
    create_openrouter_client,
    generate_embeddings,
    save_embeddings_pickle,
)
from src.prompt_engineering.prompts import (
    build_demographic_prompt,
    build_structured_prompt,
)
from src.retrieval.conversational_agent import (
    build_conversational_agent,
    run_conversational_query,
)
from src.retrieval.qa_retriever import query_recommendations, similarity_search
from src.vector_store.lancedb_store import (
    create_movies_table,
    get_langchain_vectorstore,
    load_movies_pickle,
)

st.set_page_config(
    page_title="Movie Recommendation Engine",
    page_icon="🎬",
    layout="wide",
)


@st.cache_resource(show_spinner=False)
def load_vectorstore(uri: str, table_name: str, api_key: str, embedding_model: str):
    """Cache the LanceDB LangChain vector store resource."""
    return get_langchain_vectorstore(
        uri=uri,
        table_name=table_name,
        api_key=api_key,
        embedding_model=embedding_model,
    )


def init_session_state() -> None:
    """Initialize Streamlit session state defaults."""
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "user_profiles" not in st.session_state:
        st.session_state.user_profiles = build_user_profile_dataframe()


def render_source_documents(docs: list) -> None:
    """Display retrieved LanceDB source documents in expandable cards."""
    if not docs:
        return
    with st.expander(f"Retrieved Source Movies ({len(docs)})", expanded=False):
        for idx, doc in enumerate(docs, start=1):
            st.markdown(f"**{idx}.** {doc.page_content}")


def render_recommendations_tab(
    mode: str,
    api_key: str,
    llm_model: str,
    embedding_model: str,
    lancedb_uri: str,
    table_name: str,
    top_k: int,
    age: int,
    gender: str,
    selected_user: str,
) -> None:
    """Render the interactive recommendation and chat tab."""
    if not api_key:
        st.warning("Enter your OpenRouter API key in the sidebar to run recommendations.")
        return

    try:
        docsearch = load_vectorstore(lancedb_uri, table_name, api_key, embedding_model)
    except Exception as exc:
        st.info(
            "LanceDB index not found or could not be opened. "
            "Use the **Pipeline & Indexing** tab to preprocess, embed, and index your dataset first.\n\n"
            f"Details: `{exc}`"
        )
        return

    if mode == "Conversational Agent":
        st.subheader("Conversational Movie Recommender")
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        if user_prompt := st.chat_input(
            "Ask for movie recommendations (e.g., 'I liked Kung Fu Panda 1 and 2...')"
        ):
            st.session_state.chat_history.append({"role": "user", "content": user_prompt})
            with st.chat_message("user"):
                st.markdown(user_prompt)

            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    if "agent_executor" not in st.session_state:
                        st.session_state.agent_executor = build_conversational_agent(
                            docsearch=docsearch,
                            model_name=llm_model,
                            verbose=False,
                            api_key=api_key,
                        )
                    response = run_conversational_query(
                        st.session_state.agent_executor, user_prompt
                    )
                    answer = response.get("output", "")
                    st.markdown(answer)
            st.session_state.chat_history.append({"role": "assistant", "content": answer})

        if st.session_state.chat_history and st.button("Clear Chat History"):
            st.session_state.chat_history = []
            st.session_state.pop("agent_executor", None)
            st.rerun()
        return

    st.subheader(f"Mode: {mode}")
    default_queries = {
        "Structured (3 Movies + Rationale)": "I'm looking for a funny action movie, any suggestion?",
        "Semantic Similarity Search": "I'm looking for an animated action movie. What could you suggest to me?",
        "Basic RetrievalQA": "I'm looking for an animated action movie. What could you suggest to me?",
        "Demographic-Aware": "Can you suggest me some action movie?",
        "Content-Based (User Profile)": "Can you suggest me some action movie based on my background?",
    }
    query = st.text_area(
        "What kind of movie are you looking for?",
        value=default_queries.get(mode, ""),
        height=90,
    )

    if st.button("Get Recommendations", type="primary"):
        if not query.strip():
            st.warning("Please enter a query.")
            return

        with st.spinner("Searching movies and generating recommendations..."):
            if mode == "Semantic Similarity Search":
                docs = similarity_search(docsearch, query, k=top_k)
                st.markdown("### Top Similar Movies")
                for i, doc in enumerate(docs, start=1):
                    st.markdown(f"**{i}.** {doc.page_content}")
            elif mode == "Basic RetrievalQA":
                result = query_recommendations(
                    docsearch, query, api_key=api_key, model_name=llm_model
                )
                st.markdown("### Recommendation")
                st.markdown(result["result"])
                render_source_documents(result.get("source_documents", []))
            elif mode == "Structured (3 Movies + Rationale)":
                prompt = build_structured_prompt()
                result = query_recommendations(
                    docsearch,
                    query,
                    prompt=prompt,
                    api_key=api_key,
                    model_name=llm_model,
                )
                st.markdown("### Recommended Movies")
                st.markdown(result["result"])
                render_source_documents(result.get("source_documents", []))
            elif mode == "Demographic-Aware":
                prompt = build_demographic_prompt(age=age, gender=gender)
                result = query_recommendations(
                    docsearch,
                    query,
                    prompt=prompt,
                    api_key=api_key,
                    model_name=llm_model,
                )
                st.markdown("### Demographic-Tailored Recommendations")
                st.markdown(result["result"])
                render_source_documents(result.get("source_documents", []))
            elif mode == "Content-Based (User Profile)":
                result = recommend_for_user(
                    docsearch=docsearch,
                    df_users=st.session_state.user_profiles,
                    username=selected_user,
                    query=query,
                    api_key=api_key,
                    model_name=llm_model,
                )
                st.markdown(f"### Personalized Recommendations for {selected_user}")
                st.markdown(result["result"])
                render_source_documents(result.get("source_documents", []))


def render_pipeline_tab(
    api_key: str,
    embedding_model: str,
    lancedb_uri: str,
    table_name: str,
) -> None:
    """Render the data preprocessing, embedding, and LanceDB indexing pipeline tab."""
    st.subheader("Data Preprocessing, Embeddings & Vector Indexing")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("#### 1. Preprocess CSV")
        csv_path = st.text_input("CSV path", value=str(settings.movies_csv_path))
        if st.button("Run Preprocessing"):
            try:
                with st.spinner("Preprocessing movie metadata..."):
                    raw_df = load_raw_metadata(csv_path)
                    processed = preprocess_movies(raw_df)
                    out_path = Path("data/movies_preprocessed.pkl")
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    processed.to_pickle(out_path)
                st.success(f"Preprocessed {len(processed)} movies -> {out_path}")
                st.dataframe(processed.head(5), use_container_width=True)
            except Exception as exc:
                st.error(f"Preprocessing failed: {exc}")

    with col2:
        st.markdown("#### 2. Generate Embeddings")
        pkl_out = st.text_input("Output pickle path", value=str(settings.movies_pkl_path))
        if st.button("Generate OpenRouter Embeddings"):
            if not api_key:
                st.warning("OpenRouter API key is required to generate embeddings.")
            else:
                try:
                    with st.spinner("Computing embeddings via OpenRouter..."):
                        raw_df = load_raw_metadata(csv_path)
                        processed = preprocess_movies(raw_df)
                        client = create_openrouter_client(api_key=api_key)
                        embedded = generate_embeddings(
                            processed, model=embedding_model, client=client
                        )
                        saved_path = save_embeddings_pickle(embedded, pkl_out)
                    st.success(f"Saved {len(embedded)} embeddings -> {saved_path}")
                except Exception as exc:
                    st.error(f"Embedding generation failed: {exc}")

    with col3:
        st.markdown("#### 3. Index in LanceDB")
        pkl_in = st.text_input("Input pickle path", value=str(settings.movies_pkl_path))
        if st.button("Build LanceDB Index"):
            try:
                with st.spinner("Indexing vectors into LanceDB..."):
                    df_emb = load_movies_pickle(pkl_in)
                    create_movies_table(df_emb, uri=lancedb_uri, table_name=table_name)
                    load_vectorstore.clear()
                st.success(
                    f"Indexed {len(df_emb)} movies into '{table_name}' at {lancedb_uri}"
                )
            except Exception as exc:
                st.error(f"Indexing failed: {exc}")


def render_profiles_tab() -> None:
    """Render and allow editing of content-based user profiles."""
    st.subheader("User Profiles & Watch History")
    df_users: pd.DataFrame = st.session_state.user_profiles

    for _, row in df_users.iterrows():
        with st.container(border=True):
            st.markdown(f"**{row['username']}** — Age: `{row['age']}` | Gender: `{row['gender']}`")
            movies_df = pd.DataFrame(
                list(row["movies"].items()), columns=["Movie", "Rating"]
            )
            st.table(movies_df)

    with st.expander("Add Movie Rating to a User"):
        target_user = st.selectbox("User", options=df_users["username"].tolist())
        movie_title = st.text_input("Movie Title")
        movie_rating = st.slider("Rating", min_value=1, max_value=10, value=8)
        if st.button("Add Rating"):
            if movie_title.strip():
                idx = df_users.index[df_users["username"] == target_user][0]
                df_users.at[idx, "movies"][movie_title.strip()] = movie_rating
                st.success(f"Added '{movie_title.strip()}' ({movie_rating}/10) to {target_user}.")
                st.rerun()
            else:
                st.warning("Please enter a movie title.")


def main() -> None:
    """Run the Streamlit application."""
    init_session_state()

    st.title("🎬 LLM-Powered Movie Recommendation Engine")
    st.caption("Built with OpenRouter API, LanceDB, LangChain, and Streamlit")

    with st.sidebar:
        st.header("OpenRouter Configuration")
        default_key = os.getenv("OPENROUTER_API_KEY", "")
        api_key = st.text_input(
            "OpenRouter API Key",
            value=default_key,
            type="password",
            help="Loaded from OPENROUTER_API_KEY if set in .env.",
        )
        llm_model = st.text_input("LLM Model", value=settings.llm_model)
        embedding_model = st.text_input(
            "Embedding Model", value=settings.embedding_model
        )

        lancedb_uri = st.text_input("LanceDB URI", value=settings.lancedb_uri)
        table_name = st.text_input("LanceDB Table", value=settings.lancedb_table_name)

        st.divider()
        st.header("Recommendation Settings")
        mode = st.selectbox(
            "Mode",
            options=[
                "Structured (3 Movies + Rationale)",
                "Semantic Similarity Search",
                "Basic RetrievalQA",
                "Demographic-Aware",
                "Content-Based (User Profile)",
                "Conversational Agent",
            ],
        )

        top_k = st.slider("Top-K results (Similarity)", min_value=1, max_value=10, value=4)
        age = st.number_input("User Age (Demographic)", min_value=10, max_value=100, value=18)
        gender = st.selectbox("User Gender (Demographic)", options=["female", "male", "other"])
        selected_user = st.selectbox(
            "Profile (Content-Based)",
            options=st.session_state.user_profiles["username"].tolist(),
        )

    tab_rec, tab_pipe, tab_prof = st.tabs(
        ["🎬 Recommendations", "⚙️ Pipeline & Indexing", "👤 User Profiles"]
    )

    with tab_rec:
        render_recommendations_tab(
            mode=mode,
            api_key=api_key,
            llm_model=llm_model,
            embedding_model=embedding_model,
            lancedb_uri=lancedb_uri,
            table_name=table_name,
            top_k=top_k,
            age=int(age),
            gender=gender,
            selected_user=selected_user,
        )

    with tab_pipe:
        render_pipeline_tab(
            api_key=api_key,
            embedding_model=embedding_model,
            lancedb_uri=lancedb_uri,
            table_name=table_name,
        )

    with tab_prof:
        render_profiles_tab()


if __name__ == "__main__":
    main()
