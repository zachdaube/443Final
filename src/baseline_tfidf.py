"""TF-IDF + Logistic Regression baseline for financial sentiment classification.

Classical bag-of-words baseline. Uses TF-IDF features with a regularized
logistic regression classifier. This is the simplest model in the comparison
and sets a floor for what "no pretraining, no embeddings" can achieve.

Usage:
    python src/baseline_tfidf.py                # evaluate on PhraseBank test
    python src/baseline_tfidf.py --eval-twitter  # also evaluate on Twitter OOD

Results are appended to results/main_comparison.json under the key "tfidf_logreg".
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src.data_loader import (
    DEFAULT_SEED,
    load_phrasebank,
    load_twitter,
    save_splits_metadata,
)
from src.metrics import compute_metrics, print_metrics

RESULTS_DIR = Path("results")
RESULTS_FILE = RESULTS_DIR / "main_comparison.json"


def train_and_evaluate(
    train_texts: list[str],
    train_labels: list[int],
    eval_texts: list[str],
    eval_labels: list[int],
    seed: int = DEFAULT_SEED,
) -> tuple[dict, float]:
    """Train TF-IDF + LogReg and return metrics dict and inference time.

    Args:
        train_texts: Training sentences.
        train_labels: Training labels (0/1/2).
        eval_texts: Evaluation sentences.
        eval_labels: Evaluation labels (0/1/2).
        seed: Random seed for LogReg solver.

    Returns:
        (metrics_dict, elapsed_seconds) where metrics_dict is the output of
        compute_metrics and elapsed_seconds is wall-clock inference time on
        the eval set.
    """
    vectorizer = TfidfVectorizer(
        max_features=20_000,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    X_train = vectorizer.fit_transform(train_texts)
    X_eval = vectorizer.transform(eval_texts)

    clf = LogisticRegression(
        max_iter=1000,
        random_state=seed,
        solver="lbfgs",
    )
    clf.fit(X_train, train_labels)

    start = time.perf_counter()
    y_pred = clf.predict(X_eval).tolist()
    elapsed = time.perf_counter() - start

    metrics = compute_metrics(eval_labels, y_pred)
    return metrics, elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description="TF-IDF + LogReg baseline")
    parser.add_argument(
        "--eval-twitter",
        action="store_true",
        help="Also evaluate on Twitter OOD set",
    )
    args = parser.parse_args()

    # --- Load data ---
    print("Loading PhraseBank...")
    pb = load_phrasebank()
    train_texts = pb["train"]["text"]
    train_labels = pb["train"]["label"]

    # Save split metadata on first run
    meta_path = Path("data/splits_metadata.json")
    if not meta_path.exists():
        print("Saving split metadata...")
        tw_for_meta = load_twitter()
        save_splits_metadata(pb, tw_for_meta, meta_path)

    # --- PhraseBank test evaluation ---
    print("\nTraining TF-IDF + LogReg on PhraseBank train split...")
    test_texts = pb["test"]["text"]
    test_labels = pb["test"]["label"]

    metrics, elapsed = train_and_evaluate(
        train_texts, train_labels, test_texts, test_labels
    )
    print_metrics(metrics, title="TF-IDF + LogReg — PhraseBank Test")
    print(f"  Inference time: {elapsed:.4f}s ({len(test_texts)} examples)")

    # --- Build result entry ---
    result_entry = {
        "model": "tfidf_logreg",
        "phrasebank_test": {
            **metrics,
            "num_examples": len(test_labels),
            "inference_seconds": round(elapsed, 4),
            "cost_per_1k": 0.0,
        },
    }

    # --- Twitter OOD evaluation (optional) ---
    if args.eval_twitter:
        print("\nLoading Twitter OOD set...")
        tw = load_twitter()
        tw_texts = tw["text"]
        tw_labels = tw["label"]

        tw_metrics, tw_elapsed = train_and_evaluate(
            train_texts, train_labels, tw_texts, tw_labels
        )
        print_metrics(tw_metrics, title="TF-IDF + LogReg — Twitter OOD")
        print(f"  Inference time: {tw_elapsed:.4f}s ({len(tw_texts)} examples)")

        result_entry["twitter_ood"] = {
            **tw_metrics,
            "num_examples": len(tw_labels),
            "inference_seconds": round(tw_elapsed, 4),
            "cost_per_1k": 0.0,
        }

    # --- Save results ---
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if RESULTS_FILE.exists():
        with open(RESULTS_FILE) as f:
            all_results = json.load(f)
    else:
        all_results = {}

    all_results["tfidf_logreg"] = result_entry

    with open(RESULTS_FILE, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\nResults saved to {RESULTS_FILE}")


if __name__ == "__main__":
    main()
