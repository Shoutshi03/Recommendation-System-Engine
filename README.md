# Recommendation System Engine (LLM-Powered)

An end-to-end, modular movie recommendation engine powered by **OpenRouter API**, **LanceDB**, **LangChain**, and **Streamlit**. This project transforms an exploratory notebook (`recommendation-systems-with-LLMs.ipynb`) into a production-ready Python application organized by task.

---

## Features

- **Data Preprocessing (`src/data_preprocessing/`)**: Parses stringified genre metadata, computes IMDb-style weighted ratings (using the 95th percentile vote-count threshold), cleans missing records, and builds unified text descriptions.
- **Embeddings Generation (`src/embeddings/`)**: Filters records against token limits via `tiktoken` (`cl100k_base`) and generates dense vector representations using OpenRouter (`openai/text-embedding-ada-002` by default).
- **Vector Store (`src/vector_store/`)**: Persists and indexes embedded movie records in a local **LanceDB** database wrapped with LangChain's `LanceDB` vector store.
- **Retrieval & Conversational Agent (`src/retrieval/`)**: Supports semantic similarity search, `RetrievalQA` chains, genre/metadata filtering, and a conversational retrieval agent with token-buffered memory powered by OpenRouter models.
- **Prompt Engineering (`src/prompt_engineering/`)**: Provides structured recommendation prompts (returning 3 movies with plot summaries and rationale) and demographic-aware prompts (age and gender).
- **Content-Based Personalization (`src/content_based/`)**: Incorporates user profiles, watch history, and historical movie ratings into the LLM retrieval context.
- **Streamlit Web UI (`app.py`)**: Interactive dashboard for running the preprocessing/embedding/indexing pipeline, querying all 6 recommendation modes, and managing user profiles.

---

## Project Structure

```text
Recommendation-System-Engine/
├── .env.example                           # Environment variable template
├── .gitignore                             # Git ignore rules
├── .streamlit/
│   └── config.toml                        # Streamlit dark theme configuration
├── app.py                                 # Streamlit web UI
├── pyproject.toml                         # Project metadata and pytest config
├── requirements.txt                       # Python dependencies
├── recommendation-systems-with-LLMs.ipynb # Original exploratory notebook
├── data/
│   └── .gitkeep                           # Place movies_metadata.csv here
├── src/
│   ├── __init__.py
│   ├── config/
│   │   ├── __init__.py
│   │   └── settings.py                    # Centralized paths, OpenRouter models, and API key config
│   ├── data_preprocessing/
│   │   ├── __init__.py
│   │   └── preprocessor.py                # Genre parsing, weighted rating, text formatting
│   ├── embeddings/
│   │   ├── __init__.py
│   │   └── embedder.py                    # Token counting, filtering, OpenRouter embeddings
│   ├── vector_store/
│   │   ├── __init__.py
│   │   └── lancedb_store.py               # LanceDB connection, table creation, LangChain wrapper
│   ├── retrieval/
│   │   ├── __init__.py
│   │   ├── qa_retriever.py                # Similarity search, RetrievalQA, genre filtering
│   │   └── conversational_agent.py        # Conversational retrieval agent with memory
│   ├── prompt_engineering/
│   │   ├── __init__.py
│   │   └── prompts.py                     # Structured & demographic prompt templates
│   └── content_based/
│       ├── __init__.py
│       └── user_recommender.py            # User watch-history & rating-aware recommender
└── tests/
    ├── __init__.py
    ├── test_content_based.py
    ├── test_embeddings.py
    ├── test_preprocessing.py
    └── test_prompts.py
```

---

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/<your-username>/Recommendation-System-Engine.git
cd Recommendation-System-Engine
```

### 2. Create a Virtual Environment & Install Dependencies

```bash
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Configure Environment Variables

Copy `.env.example` to `.env` and add your OpenRouter API key:

```bash
cp .env.example .env
```

Edit `.env`:

```env
OPENROUTER_API_KEY=sk-or-v1-...
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
```

### 4. Prepare the Dataset

Download the TMDB/IMDb `movies_metadata.csv` dataset (e.g., from Kaggle's *The Movies Dataset*) and place it in:

```text
data/movies_metadata.csv
```

---

## Usage (Streamlit Web Interface)

Launch the interactive Streamlit application:

```bash
streamlit run app.py
```

The Streamlit UI includes:
- **Recommendations tab**: Query all 6 recommendation modes (`Structured`, `Semantic Similarity Search`, `Basic RetrievalQA`, `Demographic-Aware`, `Content-Based User Profile`, and `Conversational Agent` chat).
- **Pipeline & Indexing tab**: Run CSV preprocessing, OpenRouter embedding generation, and LanceDB indexing directly from the browser.
- **User Profiles tab**: Inspect and add movie ratings to user profiles.

---

## Running Tests

Run the unit test suite using `unittest` or `pytest`:

```bash
python -m unittest discover -s tests -v
```

or:

```bash
pytest -v
```

---

## License

This project is open source and available under the [MIT License](https://opensource.org/licenses/MIT).
