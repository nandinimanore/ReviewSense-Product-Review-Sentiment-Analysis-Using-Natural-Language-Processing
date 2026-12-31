# Database Design — ReviewSense

ReviewSense uses **SQLAlchemy 2.0** ORM with **embedded SQLite** (`data/reviewsense.db`) by default for zero-config local and demo execution, and supports **PostgreSQL** (Neon/Supabase) transparently via `DATABASE_URL`.

## Entity-Relationship Diagram

```mermaid
erDiagram
    USERS ||--o{ PRODUCTS : owns
    USERS ||--o{ ANALYSIS_JOBS : triggers
    USERS ||--o{ AUDIT_LOGS : generates
    PRODUCTS ||--o{ ANALYSIS_JOBS : scopes
    PRODUCTS ||--o{ REVIEWS : contains
    ANALYSIS_JOBS ||--o{ REVIEWS : ingests
    REVIEWS ||--|| PREDICTIONS : receives
    MODEL_REGISTRY ||--o{ PREDICTIONS : produces

    USERS {
        int id PK
        string email UK
        string display_name
        string password_hash
        string role
        bool is_active
        datetime created_at
    }

    PRODUCTS {
        int id PK
        int owner_id FK
        string name
        string sku
        string description
        datetime created_at
    }

    ANALYSIS_JOBS {
        int id PK
        int product_id FK
        int user_id FK
        string source_filename
        string job_type
        string status
        int total_rows
        int processed_rows
        string error_message
        datetime created_at
    }

    REVIEWS {
        int id PK
        int product_id FK
        int job_id FK
        string external_review_id
        string external_product_id
        string reviewer_name
        int star_rating
        int helpful_yes
        int helpful_total
        string summary
        text body
        text cleaned_text
        datetime review_date
        datetime created_at
    }

    PREDICTIONS {
        int id PK
        int review_id FK "UK"
        int model_id FK
        string sentiment_label
        int label_id
        float confidence
        float prob_negative
        float prob_neutral
        float prob_positive
        bool is_mismatch
        string mismatch_reason
        text aspects_json
        text triggers_json
        datetime predicted_at
    }

    MODEL_REGISTRY {
        int id PK
        string version UK
        string algorithm
        string artifact_path
        float accuracy
        float macro_f1
        float latency_ms
        bool is_active
        text metadata_json
        datetime registered_at
    }

    AUDIT_LOGS {
        int id PK
        int user_id FK "nullable"
        string event_type
        string actor_email
        string entity_type
        string entity_id
        text details
        datetime created_at
    }
```

## Table Summary & Indexing Strategy

| Table | Purpose | Key Indexes / Constraints |
| --- | --- | --- |
| `users` | Auth accounts (`user` / `admin` / demo user) | Unique index on `email` |
| `products` | Logical review workspaces / SKUs | Index on `owner_id`, `name` |
| `analysis_jobs` | Batch CSV & seed ingestion tracking | Index on `product_id`, `user_id`, `created_at` |
| `reviews` | Stored raw + cleaned reviews | Composite index on `(product_id, review_date)`, `star_rating` |
| `predictions` | Sentiment output, probabilities, triggers, aspects, mismatch flag | Unique FK `review_id`, index on `sentiment_label`, `is_mismatch` |
| `model_registry` | Registered model versions & benchmark metrics | Unique index on `version`, index on `is_active` |
| `audit_logs` | Security & operational event trail | Index on `event_type`, `created_at` |

## Seed Behavior

On first launch, `seed_demo_data()` idempotently creates:
1. Demo user (`demo@reviewsense.local`, role `user`) and Admin account (`admin@reviewsense.local`, role `admin`).
2. Active `model_registry` record synced from `models/model_metadata.json`.
3. Default workspace `"Amazon Fine Food — Demo Catalog"` populated with `data/sample/demo_food_reviews_500.csv` analyzed once through the live ML & aspect services.
