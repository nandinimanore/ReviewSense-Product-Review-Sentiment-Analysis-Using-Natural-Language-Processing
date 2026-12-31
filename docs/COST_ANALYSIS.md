# Cost Analysis — ReviewSense

## Monthly Infrastructure Breakdown

ReviewSense is engineered to run at **`$0.00 / month`** with zero credit card required.

| Component | Recommended Free Provider | Monthly Cost | Limits / Capacity | Upgrade Path (Only if Scaling) |
| --- | --- | --- | --- | --- |
| **Web App Hosting** | Streamlit Community Cloud | `$0` | 1 GB RAM, public/1 private repo, auto-deploy on `git push` | Streamlit Teams / Render / Railway (~$7–$25/mo) |
| **Code Repository & CI** | GitHub Free + GitHub Actions | `$0` | 2,000 CI minutes/month for private repos; unlimited for public | GitHub Pro ($4/mo) |
| **Database (Local / Demo)** | Embedded SQLite (`data/reviewsense.db`) | `$0` | File-backed, auto-created on startup | Neon / Supabase Free PostgreSQL (500 MB free) |
| **Database (Persistent Cloud Option)** | Neon or Supabase Free Tier | `$0` | 500 MB Postgres storage, TLS included via `DATABASE_URL` | Neon Launch / Supabase Pro (~$19–$25/mo) |
| **NLP / ML Inference** | Local scikit-learn `.joblib` CPU inference | `$0` | < 5 ms/review, zero per-token billing | Dedicated GPU only if adding LLMs |
| **Optional LLM Summaries** | Gemini API Free Tier (`GEMINI_API_KEY`) | `$0` | Rate-limited free tier; strictly optional | Pay-as-you-go if heavy enterprise usage |

## Key Cost-Control Decisions

1. **No Separate Backend/Frontend Split:** Avoids paying for two containers or managing reverse proxies.
2. **Compact Model Artifact (`< 50 MB`):** Avoids Git LFS fees and cloud object-storage charges.
3. **Upload Caps (`<= 50 MB`, `<= 25,000 rows`):** Keeps RAM comfortably below Streamlit Cloud's 1 GB ceiling.
4. **Zero Mandatory API Keys:** Predictable zero-dollar operating bill regardless of traffic spikes.
