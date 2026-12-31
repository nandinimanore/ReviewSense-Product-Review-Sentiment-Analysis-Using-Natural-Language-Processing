# Dataset Specification — ReviewSense

## 1. Raw Files Preserved in `data/raw/` (Gitignored)

All original downloaded files were moved intact into `data/raw/` with MD5 checksums verified against `hashes.txt`:

| File | Exact Size (Bytes) | Human Size | MD5 Hash | Notes |
| --- | ---: | ---: | --- | --- |
| `data/raw/Reviews.csv` | `300,904,694` | `286.97 MiB` (~301 MB) | `C3C950AE0BE8B0736477C89D052D33FD` | Primary training dataset (Amazon Fine Food Reviews) |
| `data/raw/database.sqlite` | `372,798,464` | `355.53 MiB` (~373 MB) | `A50334684F230502A9CE984CB749514F` | Identical SQLite mirror containing single table `Reviews` (`568,454` rows) |
| `data/raw/hashes.txt` | `277` | `277 B` | *(reference file)* | Upstream git commit `18824c4d0fea769ebb0301182d550130e4a08560` and source MD5 manifest |

## 2. `Reviews.csv` Full Audit Statistics

- **Total rows:** `568,454`
- **Columns (`10`):** `Id`, `ProductId`, `UserId`, `ProfileName`, `HelpfulnessNumerator`, `HelpfulnessDenominator`, `Score`, `Time`, `Summary`, `Text`
- **Unique `ProductId` (ASINs):** `74,258`
- **Unique `UserId`:** `256,059`
- **Date range (UTC):** `1999-10-08T00:00:00+00:00` to `2012-10-26T00:00:00+00:00`
- **Mean `Score`:** `4.1832`

### Missing Values

| Column | Null Count | % of Rows | Handling |
| --- | ---: | ---: | --- |
| `ProfileName` | `26` | `0.005%` | Display fallback (`"Anonymous"`) |
| `Summary` | `27` | `0.005%` | Filled with `""` before concatenation |
| All other 8 columns | `0` | `0.000%` | None required |

### Star Rating (`Score`) Distribution

| Score | Count | Share (%) | Mapped Sentiment |
| ---: | ---: | ---: | --- |
| `1` | `52,268` | `9.19%` | `negative` (`0`) |
| `2` | `29,769` | `5.24%` | `negative` (`0`) |
| `3` | `42,640` | `7.50%` | `neutral` (`1`) |
| `4` | `80,655` | `14.19%` | `positive` (`2`) |
| `5` | `363,122` | `63.88%` | `positive` (`2`) |

### Raw 3-Class Sentiment Imbalance

| Class | Label ID | Raw Count | Share (%) |
| --- | ---: | ---: | ---: |
| Negative (`Score 1–2`) | `0` | `82,037` | `14.43%` |
| Neutral (`Score 3`) | `1` | `42,640` | `7.50%` |
| Positive (`Score 4–5`) | `2` | `443,777` | `78.07%` |

### Duplication & Data Quality Findings

| Check | Count | % of Rows | Action Taken |
| --- | ---: | ---: | --- |
| Exact duplicate rows (all 10 columns) | `0` | `0.00%` | — |
| Duplicate `(ProductId, Text)` | `1,324` | `0.23%` | Deduplicated before splitting |
| Duplicate `(UserId, Time, Text)` | `174,562` | `30.71%` | Cross-variant copies flagged; deduplicated on `(ProductId, normalized_text)` and logged |
| Invalid helpfulness (`Num > Den`) | `2` | `<0.001%` | Audit-only; excluded from modeling features |
| Rows containing `<br />` HTML breaks | `142,924` | `25.14%` | Replaced with spaces by `src/text_cleaning.py` |
| Rows containing URLs (`http`/`www`) | `11,813` | `2.08%` | Stripped by `src/text_cleaning.py` |

### Text Length Distribution (`Text` Column)

| Metric | Min | P25 | Median | Mean | P75 | P95 | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Characters | `12` | `179` | `302` | `436.22` | `527` | `1,202` | `21,409` |
| Words | `3` | `33` | `56` | `80.26` | `98` | `218` | `3,432` |

## 3. Committed Sample Datasets (`data/sample/`)

| File | Rows | Purpose |
| --- | ---: | --- |
| `data/sample/synthetic_reviews.csv` | `300` | Fast deterministic CI/unit testing with HTML tags, negations, URLs, and 6 intentional rating-vs-sentiment mismatches |
| `data/sample/demo_food_reviews_500.csv` | `500` | Real Amazon Fine Food Reviews subset (stratified sample) preloaded in the Demo Workspace and instant CSV upload testing |

## 4. Processed Splits (`data/processed/`, Gitignored)

Measured output from `scripts/preprocess.py` (random seed `42`, runtime `91.6s`):

| Stage | Row Count | Notes |
| --- | ---: | --- |
| Raw `data/raw/Reviews.csv` | `568,454` | Original unmodified file |
| After chunk `(ProductId, Text)` dedup | `567,130` | Exact `(ProductId, Text)` pairs dropped |
| Dropped empty cleaned text | `1` | Texts with `< 3` cleaned chars |
| After `(ProductId, normalized_text)` dedup | `567,014` | `115` normalized same-product duplicates removed |
| After cross-variant `normalized_text` dedup | `394,356` | `172,658` cross-ASIN duplicate texts removed (prevents leakage) |

### Unique Class Counts After Deduplication

| Class | Unique Count |
| --- | ---: |
| Negative (`Score 1–2`) | `57,206` |
| Neutral (`Score 3`) | `29,795` |
| Positive (`Score 4–5`) | `307,355` |

### Balanced Stratified 70 / 15 / 15 Splits

Sampled **`25,000` rows per class** (**`75,000` total**):

| Split | File | Rows | Share |
| --- | --- | ---: | ---: |
| Train | `data/processed/train.parquet` | `52,500` | `70%` |
| Validation | `data/processed/val.parquet` | `11,250` | `15%` |
| Test | `data/processed/test.parquet` | `11,250` | `15%` |

## 5. Model Benchmark Summary (Held-Out Test = `11,250` Rows)

Trained on `36,000` balanced stratified rows (`12,000`/class) with `TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=3, sublinear_tf=True)`:

| Model | 3-Fold CV Macro F1 | Val Macro F1 | Test Macro F1 | Test Accuracy | Latency (ms/review) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `MultinomialNB` | `0.7358 ± 0.0010` | `0.7351` | `0.7331` | `0.7323` | `0.1867` |
| **`LogisticRegression` (Winner)** | **`0.7555 ± 0.0013`** | **`0.7628`** | **`0.7583`** | **`0.7583`** | **`0.2327`** |
| `CalibratedLinearSVC` | `0.7492 ± 0.0004` | `0.7590` | `0.7559` | `0.7570` | `0.2158` |

### Winning Model Per-Class Test Metrics (`models/sentiment_logreg_v1.joblib`, `0.43 MB`)

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| Negative (`0`) | `0.7544` | `0.7600` | `0.7572` | `3,750` |
| Neutral (`1`) | `0.6765` | `0.6725` | `0.6745` | `3,750` |
| Positive (`2`) | `0.8438` | `0.8424` | `0.8431` | `3,750` |

### Confusion Matrix (Rows = True, Cols = Predicted `[Negative, Neutral, Positive]`)

```text
[[2850,  754,  146],
 [ 789, 2522,  439],
 [ 139,  452, 3159]]
```
