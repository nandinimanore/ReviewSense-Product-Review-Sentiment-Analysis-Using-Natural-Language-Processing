"""Memory-safe preprocessing pipeline for Amazon Fine Food Reviews (Reviews.csv).

Steps:
1. Stream `data/raw/Reviews.csv` in chunks to keep RAM footprint bounded.
2. Compute and persist raw quality statistics (nulls, duplicates, score counts).
3. Build `combined_text = Summary.fillna("") + " " + Text.fillna("")`.
4. Clean text with `src.text_cleaning.clean_text` (identical to live inference).
5. Map Score: 1-2 -> 0 (negative), 3 -> 1 (neutral), 4-5 -> 2 (positive).
6. Convert Unix `Time` -> ISO UTC datetime.
7. Deduplicate on `(ProductId, normalized_text)` BEFORE splitting (prevent leakage),
   and also remove exact cross-product `normalized_text` collisions so identical
   review bodies copied across flavor ASINs never leak across train/val/test.
8. Sample a balanced dataset (up to 25,000 rows per class) and split
   70% Train / 15% Validation / 15% Test (stratified).
9. Save splits to `data/processed/` and export `data/sample/demo_food_reviews_500.csv`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.text_cleaning import clean_text, combine_summary_and_text  # noqa: E402

RAW_CSV = ROOT / "data" / "raw" / "Reviews.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
DEMO_CSV = ROOT / "data" / "sample" / "demo_food_reviews_500.csv"
STATS_JSON = PROCESSED_DIR / "preprocessing_summary.json"

MAX_PER_CLASS = 25_000
RANDOM_SEED = 42
CHUNK_SIZE = 100_000

LABEL_NAMES = {0: "negative", 1: "neutral", 2: "positive"}


def map_score_to_label(score: int) -> int:
    """Map 1-5 star rating to 3-class sentiment id (0=neg, 1=neu, 2=pos)."""
    if score in (1, 2):
        return 0
    if score == 3:
        return 1
    return 2


def main() -> None:
    t0 = time.perf_counter()
    if not RAW_CSV.exists():
        raise FileNotFoundError(f"Raw dataset not found at {RAW_CSV}")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    DEMO_CSV.parent.mkdir(parents=True, exist_ok=True)

    print(f"Reading {RAW_CSV} in chunks of {CHUNK_SIZE:,} rows...")
    chunks: list[pd.DataFrame] = []
    raw_rows = 0
    null_counts: dict[str, int] = {}
    score_counts: dict[int, int] = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
    helpfulness_invalid = 0

    usecols = [
        "Id",
        "ProductId",
        "UserId",
        "ProfileName",
        "HelpfulnessNumerator",
        "HelpfulnessDenominator",
        "Score",
        "Time",
        "Summary",
        "Text",
    ]

    for chunk in pd.read_csv(RAW_CSV, usecols=usecols, chunksize=CHUNK_SIZE, low_memory=False):
        raw_rows += len(chunk)
        for col, val in chunk.isna().sum().items():
            null_counts[col] = null_counts.get(col, 0) + int(val)
        for s_val, cnt in chunk["Score"].value_counts().items():
            score_counts[int(s_val)] = score_counts.get(int(s_val), 0) + int(cnt)
        helpfulness_invalid += int(
            (chunk["HelpfulnessNumerator"] > chunk["HelpfulnessDenominator"]).sum()
        )
        # Drop exact (ProductId, Text) duplicates inside each chunk first to trim memory.
        chunk = chunk.drop_duplicates(subset=["ProductId", "Text"], keep="first")
        chunks.append(chunk)

    df = pd.concat(chunks, ignore_index=True)
    del chunks
    after_raw_prod_text = len(df)
    print(f"Raw rows: {raw_rows:,} | After chunk-level (ProductId, Text) dedup: {after_raw_prod_text:,}")

    # Track (UserId, Time, Text) cross-variant duplicate count for documentation.
    dup_user_time_text = int(df.duplicated(subset=["UserId", "Time", "Text"]).sum())

    # Build combined text and apply shared cleaner.
    print("Cleaning combined_text using src.text_cleaning.clean_text...")
    summaries = df["Summary"].fillna("").tolist()
    texts = df["Text"].fillna("").tolist()
    combined = [combine_summary_and_text(s, b) for s, b in zip(summaries, texts, strict=True)]
    cleaned = [clean_text(t) for t in combined]

    df["combined_text"] = combined
    df["cleaned_text"] = cleaned
    df["label"] = df["Score"].map(map_score_to_label).astype(int)
    df["sentiment"] = df["label"].map(LABEL_NAMES)
    df["review_datetime"] = pd.to_datetime(df["Time"], unit="s", utc=True).dt.strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )

    # Drop blank cleaned texts if any.
    non_empty_mask = df["cleaned_text"].str.len() >= 3
    dropped_empty = int((~non_empty_mask).sum())
    df = df.loc[non_empty_mask].copy()

    # Step A: Deduplicate strictly on (ProductId, normalized_text) BEFORE splitting.
    before_prod_norm = len(df)
    df = df.drop_duplicates(subset=["ProductId", "cleaned_text"], keep="first").reset_index(
        drop=True
    )
    after_prod_norm = len(df)
    dropped_prod_norm = before_prod_norm - after_prod_norm

    # Step B: Also deduplicate identical normalized_text across variant ASINs to prevent leakage.
    before_text_norm = len(df)
    df = df.drop_duplicates(subset=["cleaned_text"], keep="first").reset_index(drop=True)
    after_text_norm = len(df)
    dropped_cross_variant = before_text_norm - after_text_norm

    print(
        f"Dedup (ProductId, normalized_text): dropped {dropped_prod_norm:,} -> {after_prod_norm:,} rows"
    )
    print(
        f"Dedup cross-variant normalized_text: dropped {dropped_cross_variant:,} -> {after_text_norm:,} unique texts"
    )

    class_counts_dedup = {
        LABEL_NAMES[int(k)]: int(v) for k, v in df["label"].value_counts().sort_index().items()
    }
    print(f"Unique class counts after deduplication: {class_counts_dedup}")

    # Export 500 real stratified demo food reviews (with raw columns intact for realistic uploads).
    demo_n_per_class = {0: 140, 1: 80, 2: 280}  # Realistic e-commerce skew + enough neutral/negative
    demo_parts = [
        df[df["label"] == lbl].sample(n=n_take, random_state=RANDOM_SEED)
        for lbl, n_take in demo_n_per_class.items()
    ]
    demo_df = (
        pd.concat(demo_parts, ignore_index=True)
        .sample(frac=1.0, random_state=RANDOM_SEED)
        .reset_index(drop=True)
    )
    demo_cols = [
        "Id",
        "ProductId",
        "UserId",
        "ProfileName",
        "HelpfulnessNumerator",
        "HelpfulnessDenominator",
        "Score",
        "Time",
        "Summary",
        "Text",
    ]
    demo_df[demo_cols].to_csv(DEMO_CSV, index=False)
    print(f"Exported {len(demo_df)} real demo reviews -> {DEMO_CSV}")

    # Balanced stratified sample up to MAX_PER_CLASS per class (limited by smallest class).
    min_class_avail = int(df["label"].value_counts().min())
    per_class_target = min(MAX_PER_CLASS, min_class_avail)
    print(f"Building balanced corpus: {per_class_target:,} rows/class ({per_class_target * 3:,} total)")

    balanced_parts = [
        df[df["label"] == lbl].sample(n=per_class_target, random_state=RANDOM_SEED)
        for lbl in (0, 1, 2)
    ]
    balanced_df = (
        pd.concat(balanced_parts, ignore_index=True)
        .sample(frac=1.0, random_state=RANDOM_SEED)
        .reset_index(drop=True)
    )

    keep_cols = [
        "Id",
        "ProductId",
        "Score",
        "Time",
        "review_datetime",
        "Summary",
        "Text",
        "combined_text",
        "cleaned_text",
        "label",
        "sentiment",
    ]
    balanced_df = balanced_df[keep_cols]

    # 70% Train / 15% Validation / 15% Test (stratified).
    train_df, temp_df = train_test_split(
        balanced_df,
        test_size=0.30,
        stratify=balanced_df["label"],
        random_state=RANDOM_SEED,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_df["label"],
        random_state=RANDOM_SEED,
    )

    train_path = PROCESSED_DIR / "train.parquet"
    val_path = PROCESSED_DIR / "val.parquet"
    test_path = PROCESSED_DIR / "test.parquet"
    train_df.reset_index(drop=True).to_parquet(train_path, index=False)
    val_df.reset_index(drop=True).to_parquet(val_path, index=False)
    test_df.reset_index(drop=True).to_parquet(test_path, index=False)

    elapsed = round(time.perf_counter() - t0, 2)
    summary = {
        "raw_rows": raw_rows,
        "raw_null_counts": null_counts,
        "raw_score_counts": {str(k): v for k, v in score_counts.items()},
        "helpfulness_invalid_rows": helpfulness_invalid,
        "dup_user_time_text_after_chunk": dup_user_time_text,
        "dropped_empty_text": dropped_empty,
        "after_product_norm_dedup": after_prod_norm,
        "dropped_product_norm_dedup": dropped_prod_norm,
        "after_cross_variant_dedup": after_text_norm,
        "dropped_cross_variant_dedup": dropped_cross_variant,
        "class_counts_after_dedup": class_counts_dedup,
        "balanced_per_class": per_class_target,
        "balanced_total": int(len(balanced_df)),
        "split_sizes": {
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "demo_sample_rows": int(len(demo_df)),
        "elapsed_seconds": elapsed,
        "random_seed": RANDOM_SEED,
    }
    STATS_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved splits to {PROCESSED_DIR} in {elapsed}s:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
