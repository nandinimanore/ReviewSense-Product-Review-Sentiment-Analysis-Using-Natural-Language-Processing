# Data Dictionary — ReviewSense

## 1. Raw Dataset Fields (`data/raw/Reviews.csv` & `database.sqlite`)

| Column | Type | Nullable | Description | Modeling Usage |
| --- | --- | --- | --- | --- |
| `Id` | `int64` | No | Unique row identifier (`1` to `568,454`) | Lineage / audit only (dropped from features) |
| `ProductId` | `object` (`str`) | No | Amazon Standard Identification Number (ASIN) | Used for deduplication key `(ProductId, normalized_text)` and workspace metadata |
| `UserId` | `object` (`str`) | No | Unique anonymized reviewer ID | EDA / user-level duplication audit only |
| `ProfileName` | `object` (`str`) | Yes | Display name of reviewer | Optional display in Review Explorer (escaped) |
| `HelpfulnessNumerator` | `int64` | No | Number of users who found the review helpful | EDA & quality audit |
| `HelpfulnessDenominator` | `int64` | No | Number of users who voted on helpfulness | EDA & quality audit (`Num <= Den` checked) |
| `Score` | `int64` | No | Star rating from `1` (worst) to `5` (best) | Target mapping: `1-2 -> 0 (neg)`, `3 -> 1 (neu)`, `4-5 -> 2 (pos)` |
| `Time` | `int64` | No | Unix epoch timestamp (seconds, UTC) | Converted to ISO UTC datetime for trend charts |
| `Summary` | `object` (`str`) | Yes | Short headline/title of the review | Concatenated with `Text` as `combined_text` |
| `Text` | `object` (`str`) | No | Full customer review body (may contain `<br />`) | Primary NLP input, cleaned via `src/text_cleaning.py` |

## 2. Derived Features (Preprocessed Splits)

| Column | Type | Description |
| --- | --- | --- |
| `combined_text` | `str` | `Summary.fillna("") + " " + Text.fillna("")` |
| `cleaned_text` | `str` | Output of `src.text_cleaning.clean_text(combined_text)` |
| `label` | `int` | `0` = negative, `1` = neutral, `2` = positive |
| `sentiment` | `str` | Human-readable label (`negative`, `neutral`, `positive`) |
| `review_datetime` | `datetime64[ns, UTC]` | Parsed UTC timestamp from `Time` |

## 3. Application Inference Output Fields

| Field | Type | Description |
| --- | --- | --- |
| `confidence` | `float` | Highest predicted class probability (`0.0`–`1.0`) |
| `prob_negative` | `float` | Calibrated probability of negative sentiment |
| `prob_neutral` | `float` | Calibrated probability of neutral sentiment |
| `prob_positive` | `float` | Calibrated probability of positive sentiment |
| `is_mismatch` | `bool` | `True` when star rating contradicts predicted sentiment with `confidence >= mismatch_threshold` |
| `aspects` | `list[str]` | Matched aspect categories from `config/settings.yaml` |
| `positive_triggers` / `negative_triggers` | `list[dict]` | Top contributing n-grams ranked by `coef_ * tfidf_value` |
