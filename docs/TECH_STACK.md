# Technology Stack — ReviewSense

## Stack Selection & Rationale

| Layer | Technology | Version Range | Why Chosen |
| --- | --- | --- | --- |
| **Runtime** | Python | `3.11+` (tested on `3.14.6` local, `3.11/3.12` CI/Cloud) | Modern typing, fast runtime, universal ML ecosystem support |
| **Web Frontend & Server** | Streamlit | `>=1.51.0,<2.0.0` | Single-language multi-page app, free Community Cloud deployment, built-in caching (`@st.cache_resource`) |
| **Interactive Charts** | Plotly | `>=5.24.0,<7.0.0` | Crisp responsive Donut, Trend Line, Aspect Bars, and Confusion Matrix heatmaps with hover tooltips |
| **Word Clouds** | wordcloud | `>=1.9.0,<2.0.0` | Dependency-light, fast word-cloud rendering for the Dashboard per-sentiment word clouds |
| **NLP & ML Pipeline** | scikit-learn | `>=1.5.0,<2.0.0` | Fast, reliable TF-IDF + linear models (`LogisticRegression`, `MultinomialNB`, `LinearSVC`) with exact token weights |
| **Model Serialization** | joblib | `>=1.4.0,<2.0.0` | Efficient compression and memory-mapping for scikit-learn pipelines |
| **Data Processing** | pandas & numpy | `pandas >=2.2`, `numpy >=1.26` | Vectorized CSV parsing, stratified sampling, fast batch transforms |
| **ORM & Database** | SQLAlchemy 2.0 + SQLite / PostgreSQL | `SQLAlchemy >=2.0.35,<3.0.0` | Zero-config SQLite locally (`data/reviewsense.db`); seamless swap to PostgreSQL via `DATABASE_URL` |
| **Password Security** | bcrypt | `>=4.2.0,<6.0.0` | Industry-standard salted adaptive hashing compatible with bcrypt 4.x and 5.x |
| **Configuration** | PyYAML + python-dotenv | `PyYAML >=6.0.2`, `python-dotenv >=1.0.1` | Clean separation of non-secret defaults (`settings.yaml`) and secrets (`.env` / `st.secrets`) |
| **Testing** | pytest | `>=8.3.0,<10.0.0` | Expressive fixtures, parametrized unit tests, headless Streamlit `AppTest` verification |
| **Linting & Formatting** | ruff | `>=0.7.0,<1.0.0` | Ultra-fast Python linter and static-analysis runner |
| **CI/CD** | GitHub Actions | `ubuntu-latest` / Python 3.11 | Automated syntax checks, `ruff check .`, and `pytest -v` on push/PR |

## Optional Env-Gated Integrations

- **Google Gemini API (`GEMINI_API_KEY`)**: Optional executive narrative summary inside the Dashboard / Analyze pages. Never required for core features.
- **Hugging Face Inference API (`HF_TOKEN`)**: Optional secondary transformer sentiment comparison hook. Core inference always uses the local `.joblib` model.

## Deliberate Exclusions

- **No React/Node build step:** Eliminates dual-server hosting costs and CORS deployment friction.
- **No heavy PyTorch/GPU runtime in `requirements.txt`:** Keeps Streamlit Community Cloud builds fast (~30–60s) and memory usage well inside the 1 GB free tier.
