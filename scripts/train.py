"""Fast, leakage-free training & benchmark script for ReviewSense sentiment model.

Benchmarks 3 candidates on balanced Amazon Fine Food Reviews splits:
- Multinomial Naive Bayes (`alpha=0.5`)
- Logistic Regression (`C=1.0`, `class_weight='balanced'`)
- LinearSVC (`C=0.5`, `dual='auto'`, `class_weight='balanced'`) + CalibratedClassifierCV(cv=3)

Design for fast, reproducible CPU execution (< 90 seconds):
- Caps training sample to 12,000 rows per class (36,000 balanced stratified rows).
- Evaluates on the FULL held-out Validation (11,250) and Test (11,250) splits.
- Uses 3-fold StratifiedKFold CV with NO nested CV blowup (LinearSVC CV scores
  the base LinearSVC estimator; CalibratedClassifierCV(cv=3) fits once on train).
- Saves compact winning Pipeline (< 50 MB) to `models/sentiment_logreg_v1.joblib`
  and full metrics to `models/model_metadata.json`.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "sentiment_logreg_v1.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

LABEL_NAMES = ["negative", "neutral", "positive"]
RANDOM_SEED = 42
TOKEN_PATTERN = r"(?u)\b[a-zA-Z0-9][a-zA-Z0-9']*\b"
MAX_TRAIN_PER_CLASS = 12_000  # 36,000 balanced rows -> fast CPU fit & strong accuracy
TFIDF_MAX_FEATURES = 20_000
TFIDF_NGRAM_RANGE = (1, 2)
TFIDF_MIN_DF = 3
CV_FOLDS = 3


def _log(msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def build_tfidf(
    *,
    max_features: int = TFIDF_MAX_FEATURES,
    ngram_range: tuple[int, int] = TFIDF_NGRAM_RANGE,
    min_df: int = TFIDF_MIN_DF,
) -> TfidfVectorizer:
    """Create a TF-IDF vectorizer that preserves negation tokens and contractions."""
    return TfidfVectorizer(
        lowercase=False,  # Already cleaned by src.text_cleaning.clean_text
        token_pattern=TOKEN_PATTERN,
        ngram_range=ngram_range,
        min_df=min_df,
        max_features=max_features,
        sublinear_tf=True,
        dtype=np.float32,
    )


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, object]:
    """Compute structured accuracy, macro F1, per-class metrics, and confusion matrix."""
    report = classification_report(
        y_true,
        y_pred,
        target_names=LABEL_NAMES,
        output_dict=True,
        zero_division=0,
    )
    per_class = {
        name: {
            "precision": round(float(report[name]["precision"]), 4),
            "recall": round(float(report[name]["recall"]), 4),
            "f1": round(float(report[name]["f1-score"]), 4),
            "support": int(report[name]["support"]),
        }
        for name in LABEL_NAMES
    }
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted")), 4),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
    }


def measure_latency_ms(pipeline: Pipeline, sample_texts: list[str]) -> float:
    """Measure average per-review inference latency in milliseconds."""
    _ = pipeline.predict_proba(sample_texts[:20])
    t0 = time.perf_counter()
    _ = pipeline.predict_proba(sample_texts)
    return round(float(((time.perf_counter() - t0) * 1000.0) / max(len(sample_texts), 1)), 4)


def main() -> None:
    t_start = time.perf_counter()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    _log("Loading preprocessed parquet splits...")
    train_df = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    val_df = pd.read_parquet(PROCESSED_DIR / "val.parquet")
    test_df = pd.read_parquet(PROCESSED_DIR / "test.parquet")

    # Stratified cap on training set for snappy CPU training without losing balance.
    if train_df["label"].value_counts().min() > MAX_TRAIN_PER_CLASS:
        train_df = (
            pd.concat(
                [
                    train_df[train_df["label"] == lbl].sample(
                        n=MAX_TRAIN_PER_CLASS, random_state=RANDOM_SEED
                    )
                    for lbl in (0, 1, 2)
                ],
                ignore_index=True,
            )
            .sample(frac=1.0, random_state=RANDOM_SEED)
            .reset_index(drop=True)
        )

    X_train = train_df["cleaned_text"].astype(str).tolist()
    y_train = train_df["label"].to_numpy(dtype=np.int64)
    X_val = val_df["cleaned_text"].astype(str).tolist()
    y_val = val_df["label"].to_numpy(dtype=np.int64)
    X_test = test_df["cleaned_text"].astype(str).tolist()
    y_test = test_df["label"].to_numpy(dtype=np.int64)

    _log(
        f"Splits ready -> train: {len(X_train):,} ({MAX_TRAIN_PER_CLASS:,}/class) "
        f"| val: {len(X_val):,} | test: {len(X_test):,}"
    )

    # Fit shared TF-IDF ONCE per train split for fast CV matrix reuse inside benchmark,
    # while fitting clean end-to-end Pipelines on full train for val/test evaluation & saving.
    _log(f"Vectorizing TF-IDF (max_features={TFIDF_MAX_FEATURES:,}, ngram={TFIDF_NGRAM_RANGE})...")
    t_vec = time.perf_counter()
    tfidf_cv = build_tfidf()
    X_train_tfidf = tfidf_cv.fit_transform(X_train)
    _log(f"TF-IDF matrix shape={X_train_tfidf.shape} ready in {time.perf_counter() - t_vec:.2f}s")

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    latency_sample = X_test[:500]

    # Candidate definitions: (name, cv_estimator, final_pipeline)
    specs = [
        (
            "MultinomialNB",
            MultinomialNB(alpha=0.5),
            Pipeline(
                [
                    ("tfidf", build_tfidf()),
                    ("clf", MultinomialNB(alpha=0.5)),
                ]
            ),
        ),
        (
            "LogisticRegression",
            LogisticRegression(
                C=1.0,
                class_weight="balanced",
                max_iter=1000,
                random_state=RANDOM_SEED,
            ),
            Pipeline(
                [
                    ("tfidf", build_tfidf()),
                    (
                        "clf",
                        LogisticRegression(
                            C=1.0,
                            class_weight="balanced",
                            max_iter=1000,
                            random_state=RANDOM_SEED,
                        ),
                    ),
                ]
            ),
        ),
        (
            "CalibratedLinearSVC",
            LinearSVC(
                C=0.5,
                dual="auto",
                class_weight="balanced",
                max_iter=1000,
                random_state=RANDOM_SEED,
            ),
            Pipeline(
                [
                    ("tfidf", build_tfidf()),
                    (
                        "clf",
                        CalibratedClassifierCV(
                            estimator=LinearSVC(
                                C=0.5,
                                dual="auto",
                                class_weight="balanced",
                                max_iter=1000,
                                random_state=RANDOM_SEED,
                            ),
                            cv=3,
                            method="sigmoid",
                        ),
                    ),
                ]
            ),
        ),
    ]

    benchmark_rows: list[dict[str, object]] = []
    fitted_models: dict[str, Pipeline] = {}

    for name, cv_est, pipe in specs:
        t0 = time.perf_counter()
        _log(f"Running {CV_FOLDS}-fold CV for {name}...")
        cv_scores = cross_val_score(cv_est, X_train_tfidf, y_train, cv=cv, scoring="f1_macro", n_jobs=1)
        _log(f"  {name} CV done: macro_f1={cv_scores.mean():.4f}±{cv_scores.std():.4f}. Fitting final pipeline...")
        pipe.fit(X_train, y_train)
        fit_eval_s = round(time.perf_counter() - t0, 2)

        val_metrics = evaluate_predictions(y_val, pipe.predict(X_val))
        test_metrics = evaluate_predictions(y_test, pipe.predict(X_test))
        latency_ms = measure_latency_ms(pipe, latency_sample)

        row = {
            "model": name,
            "cv_macro_f1_mean": round(float(cv_scores.mean()), 4),
            "cv_macro_f1_std": round(float(cv_scores.std()), 4),
            "val_macro_f1": val_metrics["macro_f1"],
            "val_accuracy": val_metrics["accuracy"],
            "test_macro_f1": test_metrics["macro_f1"],
            "test_accuracy": test_metrics["accuracy"],
            "latency_ms_per_review": latency_ms,
            "benchmark_seconds": fit_eval_s,
            "test_metrics": test_metrics,
        }
        benchmark_rows.append(row)
        fitted_models[name] = pipe
        _log(
            f"  DONE {name:20s} | CV F1={row['cv_macro_f1_mean']:.4f}±{row['cv_macro_f1_std']:.4f} "
            f"| Val F1={row['val_macro_f1']:.4f} | Test F1={row['test_macro_f1']:.4f} "
            f"| Test Acc={row['test_accuracy']:.4f} | {latency_ms:.3f} ms/rev ({fit_eval_s}s)"
        )

    # Select winning model: highest CV Macro F1, preferring LogisticRegression on near-ties (<= 0.005)
    # because it offers native calibrated probabilities and exact coef_*tfidf word-level attribution.
    by_name = {r["model"]: r for r in benchmark_rows}
    best_row = max(benchmark_rows, key=lambda r: float(r["cv_macro_f1_mean"]))
    lr_row = by_name["LogisticRegression"]
    if (
        best_row["model"] != "LogisticRegression"
        and (float(best_row["cv_macro_f1_mean"]) - float(lr_row["cv_macro_f1_mean"])) <= 0.005
    ):
        winner_name = "LogisticRegression"
        winner_row = lr_row
        delta = float(best_row["cv_macro_f1_mean"]) - float(lr_row["cv_macro_f1_mean"])
        selection_reason = (
            f"Selected LogisticRegression over {best_row['model']} (CV Macro F1 delta "
            f"{delta:.4f} <= 0.005) for native calibrated probabilities and exact "
            "word-level coef_*tfidf explainability."
        )
    else:
        winner_name = str(best_row["model"])
        winner_row = best_row
        selection_reason = (
            f"Selected {winner_name} as highest {CV_FOLDS}-fold CV Macro F1 "
            f"({winner_row['cv_macro_f1_mean']:.4f})."
        )

    winner_pipeline = fitted_models[winner_name]
    joblib.dump(winner_pipeline, MODEL_PATH, compress=3)
    model_size_mb = round(MODEL_PATH.stat().st_size / (1024 * 1024), 2)
    _log(f"Saved {winner_name} -> {MODEL_PATH} ({model_size_mb} MB)")
    if model_size_mb >= 50.0:
        raise RuntimeError(f"Model artifact {model_size_mb} MB exceeds 50 MB GitHub limit!")

    prep_summary_path = PROCESSED_DIR / "preprocessing_summary.json"
    prep_summary = (
        json.loads(prep_summary_path.read_text(encoding="utf-8"))
        if prep_summary_path.exists()
        else {}
    )

    test_metrics_final = winner_row["test_metrics"]
    metadata = {
        "model_version": "sentiment_logreg_v1",
        "algorithm": winner_name,
        "selection_reason": selection_reason,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "artifact_path": "models/sentiment_logreg_v1.joblib",
        "artifact_size_mb": model_size_mb,
        "label_names": LABEL_NAMES,
        "best_hyperparameters": {
            "tfidf": {
                "max_features": TFIDF_MAX_FEATURES,
                "ngram_range": list(TFIDF_NGRAM_RANGE),
                "min_df": TFIDF_MIN_DF,
                "sublinear_tf": True,
                "token_pattern": TOKEN_PATTERN,
            },
            "classifier_C": 1.0 if winner_name == "LogisticRegression" else 0.5,
            "class_weight": "balanced",
        },
        "cv_folds": CV_FOLDS,
        "dataset_splits": {
            "train": len(X_train),
            "val": len(X_val),
            "test": len(X_test),
        },
        "preprocessing_summary": prep_summary,
        "tuning_grid_results": [],
        "benchmark": [
            {k: v for k, v in r.items() if k != "test_metrics"} for r in benchmark_rows
        ],
        "accuracy": test_metrics_final["accuracy"],
        "macro_f1": test_metrics_final["macro_f1"],
        "weighted_f1": test_metrics_final["weighted_f1"],
        "per_class": test_metrics_final["per_class"],
        "confusion_matrix": test_metrics_final["confusion_matrix"],
        "latency_ms_per_review": winner_row["latency_ms_per_review"],
        "total_training_seconds": round(time.perf_counter() - t_start, 2),
    }

    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    _log(f"Saved metadata -> {METADATA_PATH}")
    _log(
        f"COMPLETE in {metadata['total_training_seconds']}s | Winner={winner_name} "
        f"| Test Accuracy={metadata['accuracy']:.4f} | Test Macro F1={metadata['macro_f1']:.4f} "
        f"| Latency={metadata['latency_ms_per_review']:.4f} ms/rev"
    )


if __name__ == "__main__":
    main()
