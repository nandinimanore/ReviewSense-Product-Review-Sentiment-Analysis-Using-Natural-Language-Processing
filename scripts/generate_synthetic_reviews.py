"""Generate a small deterministic synthetic product review dataset for CI/unit tests.

Writes `data/sample/synthetic_reviews.csv` (300 rows) with balanced classes,
HTML artifacts, URLs, negations, and rating-vs-sentiment mismatch cases.
"""

from __future__ import annotations

import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = ROOT / "data" / "sample" / "synthetic_reviews.csv"

PRODUCTS = [
    ("B00SYN001", "Artisan Roast Coffee"),
    ("B00SYN002", "Organic Matcha Powder"),
    ("B00SYN003", "Sea Salt Dark Chocolate"),
    ("B00SYN004", "Cold Pressed Olive Oil"),
    ("B00SYN005", "Almond Butter Crunchy"),
    ("B00SYN006", "Wildflower Raw Honey"),
]

NEG_TEMPLATES = [
    (
        "Terrible {item}",
        "I really did not like this {item}. The taste was bitter and stale, "
        "and the packaging arrived broken.<br />Never buying again.",
    ),
    (
        "Stale and overpriced",
        "Not fresh at all and way too expensive for such a small jar. "
        "Delivery was delayed by a week and the seal was leaking.",
    ),
    (
        "Awful flavor",
        "This does not taste authentic at all. Bland aftertaste and awful smell. "
        "Won't recommend this poor quality product to anyone.",
    ),
    (
        "Damaged in shipping",
        "Box arrived crushed and spilled inside. Terrible packaging and "
        "completely ruined quality. I asked for a refund right away.",
    ),
    (
        "Not worth the money",
        "Don't waste your money here. Artificial flavor, too much sugar, "
        "and the bag was barely half full. Very disappointed.",
    ),
]

NEU_TEMPLATES = [
    (
        "Just okay",
        "The {item} is decent for the price. Not amazing, not terrible. "
        "Flavor is mild and shipping was standard.",
    ),
    (
        "Average quality",
        "Packaging was fine and it arrived on time. Taste is okay, though "
        "nothing special compared to other brands I have tried.",
    ),
    (
        "Mixed feelings",
        "Good value for money and fresh enough, but the flavor is slightly bland. "
        "Might buy again if it is on sale.",
    ),
    (
        "Acceptable daily option",
        "Ingredients look reasonable and the portion size is fair. "
        "A bit dry in texture, yet usable for everyday recipes.",
    ),
    (
        "Standard product",
        "Neither great nor bad. Seal was intact and delivery took four days. "
        "Does the job without standing out.",
    ),
]

POS_TEMPLATES = [
    (
        "Absolutely delicious!",
        "This {item} is super fresh and rich in flavor! Arrived fast in "
        "sturdy packaging. Worth every penny and great value.",
    ),
    (
        "Best quality ever",
        "Loved the authentic aroma and smooth taste. Clean organic ingredients "
        "with no artificial aftertaste. Will definitely buy again!",
    ),
    (
        "Fast shipping, amazing taste",
        "Delivered early and sealed perfectly. Crisp texture, sweet natural "
        "flavor, and affordable price. Highly recommend to everyone.",
    ),
    (
        "Exceeded expectations",
        "Excellent quality and generous portion size. Freshness is top notch "
        "and my whole family enjoys it every morning. See https://example.com",
    ),
    (
        "Five stars all around",
        "Delicious, consistent, and never disappoints. Great bargain deal "
        "for premium quality. Zero complaints about delivery or packaging.",
    ),
]


def generate_synthetic_reviews(n_rows: int = 300, seed: int = 42) -> pd.DataFrame:
    """Create a deterministic synthetic review DataFrame with ``n_rows`` entries."""
    rng = random.Random(seed)
    base_dt = datetime(2024, 1, 1, 12, 0, tzinfo=timezone.utc)
    per_class = n_rows // 3
    remainder = n_rows % 3

    counts = {
        "negative": per_class + (1 if remainder > 0 else 0),
        "neutral": per_class + (1 if remainder > 1 else 0),
        "positive": per_class,
    }

    rows: list[dict[str, object]] = []
    idx = 1

    # Negative (scores mostly 1-2, plus 3 intentional mismatches scored 5)
    for i in range(counts["negative"]):
        pid, pname = rng.choice(PRODUCTS)
        summary, body = rng.choice(NEG_TEMPLATES)
        score = 5 if i < 3 else rng.choice([1, 2])
        dt = base_dt + timedelta(days=rng.randint(0, 360), hours=rng.randint(0, 23))
        rows.append(
            {
                "Id": idx,
                "ProductId": pid,
                "UserId": f"USYN{idx:04d}",
                "ProfileName": f"Tester {idx}",
                "HelpfulnessNumerator": rng.randint(0, 5),
                "HelpfulnessDenominator": rng.randint(5, 10),
                "Score": score,
                "Time": int(dt.timestamp()),
                "Summary": summary.format(item=pname),
                "Text": body.format(item=pname),
            }
        )
        idx += 1

    # Neutral (score 3)
    for _ in range(counts["neutral"]):
        pid, pname = rng.choice(PRODUCTS)
        summary, body = rng.choice(NEU_TEMPLATES)
        dt = base_dt + timedelta(days=rng.randint(0, 360), hours=rng.randint(0, 23))
        rows.append(
            {
                "Id": idx,
                "ProductId": pid,
                "UserId": f"USYN{idx:04d}",
                "ProfileName": f"Tester {idx}",
                "HelpfulnessNumerator": rng.randint(0, 3),
                "HelpfulnessDenominator": rng.randint(3, 6),
                "Score": 3,
                "Time": int(dt.timestamp()),
                "Summary": summary.format(item=pname),
                "Text": body.format(item=pname),
            }
        )
        idx += 1

    # Positive (scores mostly 4-5, plus 3 intentional mismatches scored 1)
    for i in range(counts["positive"]):
        pid, pname = rng.choice(PRODUCTS)
        summary, body = rng.choice(POS_TEMPLATES)
        score = 1 if i < 3 else rng.choice([4, 5])
        dt = base_dt + timedelta(days=rng.randint(0, 360), hours=rng.randint(0, 23))
        rows.append(
            {
                "Id": idx,
                "ProductId": pid,
                "UserId": f"USYN{idx:04d}",
                "ProfileName": f"Tester {idx}",
                "HelpfulnessNumerator": rng.randint(0, 8),
                "HelpfulnessDenominator": rng.randint(8, 12),
                "Score": score,
                "Time": int(dt.timestamp()),
                "Summary": summary.format(item=pname),
                "Text": body.format(item=pname),
            }
        )
        idx += 1

    rng.shuffle(rows)
    return pd.DataFrame(rows)


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = generate_synthetic_reviews(n_rows=300, seed=42)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Wrote {len(df)} synthetic reviews to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
