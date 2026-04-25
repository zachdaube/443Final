"""Fine-tune a pretrained transformer for financial sentiment classification.

Supports any HuggingFace sequence-classification model, but designed for:
  - roberta-base        (general-purpose, ~125M params)
  - ProsusAI/finbert    (domain-pretrained on financial text)

Uses HuggingFace Trainer with fixed hyperparameters (no tuning).
Saves the best checkpoint (by validation loss) to models/<name>_phrasebank/.
Appends evaluation results to results/main_comparison.json.

Usage:
    # Fine-tune RoBERTa-base on full PhraseBank training set
    python -m src.finetune --model roberta-base

    # Fine-tune FinBERT
    python -m src.finetune --model ProsusAI/finbert

    # Fine-tune on a subset (for learning curve experiments)
    python -m src.finetune --model roberta-base --train-size 500

    # Also evaluate on Twitter OOD set
    python -m src.finetune --model roberta-base --eval-twitter
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

from src.data_loader import (
    DEFAULT_SEED,
    ID2LABEL,
    LABEL2ID,
    load_phrasebank,
    load_twitter,
)
from src.metrics import compute_metrics, print_metrics

MODELS_DIR = Path("models")
RESULTS_DIR = Path("results")
RESULTS_FILE = RESULTS_DIR / "main_comparison.json"

# ---------------------------------------------------------------------------
# Hyperparameters (fixed — not tuned; listed as a limitation in the paper)
# ---------------------------------------------------------------------------
LEARNING_RATE = 2e-5
BATCH_SIZE = 16
NUM_EPOCHS = 5
WARMUP_RATIO = 0.1
WEIGHT_DECAY = 0.01
MAX_SEQ_LENGTH = 128  # PhraseBank sentences are short


def model_short_name(model_name: str) -> str:
    """Turn 'ProsusAI/finbert' -> 'finbert', 'roberta-base' -> 'roberta-base'."""
    return model_name.split("/")[-1]


def tokenize_dataset(ds: Dataset, tokenizer) -> Dataset:
    """Tokenize a Dataset's 'text' column in-place."""
    def _tokenize(batch):
        return tokenizer(
            batch["text"],
            padding="max_length",
            truncation=True,
            max_length=MAX_SEQ_LENGTH,
        )
    return ds.map(_tokenize, batched=True, remove_columns=["text"])


def make_trainer_compute_metrics(tokenizer):
    """Return a compute_metrics callable for the HuggingFace Trainer.

    Trainer passes an EvalPrediction(predictions, label_ids) object.
    We convert logits -> argmax predictions and delegate to our metrics.py.
    """
    def _compute(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        m = compute_metrics(labels.tolist(), preds.tolist())
        # Trainer expects flat metric names
        return {"accuracy": m["accuracy"], "macro_f1": m["macro_f1"]}
    return _compute


def finetune_and_evaluate(
    model_name: str,
    train_ds: Dataset,
    val_ds: Dataset,
    test_ds: Dataset,
    output_dir: Path | None = None,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Fine-tune a model and evaluate on test set.

    Args:
        model_name: HuggingFace model identifier (e.g. 'roberta-base').
        train_ds: Training split (HF Dataset with 'text' and 'label').
        val_ds: Validation split for early stopping / best checkpoint.
        test_ds: Test split for final evaluation.
        output_dir: Where to save the fine-tuned checkpoint. If None, uses
            models/<short_name>_phrasebank/.
        seed: Random seed for reproducibility.

    Returns:
        Dict with model name, metrics on test set, inference time, etc.
    """
    short = model_short_name(model_name)
    if output_dir is None:
        output_dir = MODELS_DIR / f"{short}_phrasebank"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'=' * 60}")
    print(f"  Fine-tuning {model_name}")
    print(f"  Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")
    print(f"{'=' * 60}")

    # --- Tokenizer & model ---
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=3,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        ignore_mismatched_sizes=True,
    )

    # --- Tokenize ---
    print("Tokenizing...")
    train_tok = tokenize_dataset(train_ds, tokenizer)
    val_tok = tokenize_dataset(val_ds, tokenizer)
    test_tok = tokenize_dataset(test_ds, tokenizer)

    train_tok.set_format("torch")
    val_tok.set_format("torch")
    test_tok.set_format("torch")

    # --- Training args ---
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE * 2,
        learning_rate=LEARNING_RATE,
        warmup_ratio=WARMUP_RATIO,
        weight_decay=WEIGHT_DECAY,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=1,
        logging_steps=50,
        seed=seed,
        fp16=torch.cuda.is_available(),
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_tok,
        eval_dataset=val_tok,
        compute_metrics=make_trainer_compute_metrics(tokenizer),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    # --- Train ---
    print("Training...")
    trainer.train()

    # --- Save best model ---
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    print(f"Best model saved to {output_dir}")

    # --- Evaluate on test set ---
    print("Evaluating on test set...")
    start = time.perf_counter()
    predictions = trainer.predict(test_tok)
    elapsed = time.perf_counter() - start

    y_pred = np.argmax(predictions.predictions, axis=-1).tolist()
    y_true = test_tok["label"].tolist()
    metrics = compute_metrics(y_true, y_pred)
    print_metrics(metrics, title=f"{short} — PhraseBank Test")
    print(f"  Inference time: {elapsed:.4f}s ({len(y_true)} examples)")

    return {
        "model": short,
        "model_name": model_name,
        "train_size": len(train_ds),
        "phrasebank_test": {
            **metrics,
            "num_examples": len(y_true),
            "inference_seconds": round(elapsed, 4),
            "cost_per_1k": 0.0,
        },
    }


def evaluate_on_dataset(
    model_dir: Path,
    eval_ds: Dataset,
    dataset_name: str,
) -> dict:
    """Load a saved checkpoint and evaluate on an arbitrary dataset.

    Args:
        model_dir: Path to saved model checkpoint.
        eval_ds: HF Dataset with 'text' and 'label'.
        dataset_name: Name for display purposes.

    Returns:
        Metrics dict for this dataset.
    """
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))

    eval_tok = tokenize_dataset(eval_ds, tokenizer)
    eval_tok.set_format("torch")

    trainer = Trainer(model=model)

    start = time.perf_counter()
    predictions = trainer.predict(eval_tok)
    elapsed = time.perf_counter() - start

    y_pred = np.argmax(predictions.predictions, axis=-1).tolist()
    y_true = eval_tok["label"].tolist()
    metrics = compute_metrics(y_true, y_pred)

    short = model_dir.name.replace("_phrasebank", "")
    print_metrics(metrics, title=f"{short} — {dataset_name}")
    print(f"  Inference time: {elapsed:.4f}s ({len(y_true)} examples)")

    return {
        **metrics,
        "num_examples": len(y_true),
        "inference_seconds": round(elapsed, 4),
        "cost_per_1k": 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune a transformer for financial sentiment"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="roberta-base",
        help="HuggingFace model name (default: roberta-base)",
    )
    parser.add_argument(
        "--train-size",
        type=int,
        default=None,
        help="Subsample training set to this many examples (for learning curves)",
    )
    parser.add_argument(
        "--eval-twitter",
        action="store_true",
        help="Also evaluate on Twitter OOD set",
    )
    args = parser.parse_args()

    # --- Load data ---
    print("Loading PhraseBank...")
    pb = load_phrasebank()

    train_ds = pb["train"]
    val_ds = pb["val"]
    test_ds = pb["test"]

    # Subsample training set if requested
    if args.train_size is not None and args.train_size < len(train_ds):
        print(f"Subsampling training set: {len(train_ds)} -> {args.train_size}")
        rng = np.random.default_rng(DEFAULT_SEED)
        labels = np.array(train_ds["label"])
        indices = []
        for cls in sorted(set(labels)):
            cls_idx = np.where(labels == cls)[0]
            n_keep = round(args.train_size * len(cls_idx) / len(labels))
            n_keep = max(1, n_keep)  # at least one per class
            chosen = rng.choice(cls_idx, size=min(n_keep, len(cls_idx)), replace=False)
            indices.extend(chosen.tolist())
        rng.shuffle(indices)
        train_ds = train_ds.select(indices[:args.train_size])
        print(f"  Actual subsample size: {len(train_ds)}")

    # --- Determine output dir ---
    short = model_short_name(args.model)
    if args.train_size is not None:
        output_dir = MODELS_DIR / f"{short}_phrasebank_{args.train_size}"
    else:
        output_dir = MODELS_DIR / f"{short}_phrasebank"

    # --- Fine-tune and evaluate ---
    result_entry = finetune_and_evaluate(
        model_name=args.model,
        train_ds=train_ds,
        val_ds=val_ds,
        test_ds=test_ds,
        output_dir=output_dir,
    )

    # --- Twitter OOD evaluation (optional) ---
    if args.eval_twitter:
        print("\nLoading Twitter OOD set...")
        tw = load_twitter()
        tw_metrics = evaluate_on_dataset(output_dir, tw, "Twitter OOD")
        result_entry["twitter_ood"] = tw_metrics

    # --- Save results ---
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if RESULTS_FILE.exists():
        with open(RESULTS_FILE) as f:
            all_results = json.load(f)
    else:
        all_results = {}

    # Key includes train size for learning curve runs
    if args.train_size is not None:
        result_key = f"{short}_{args.train_size}"
    else:
        result_key = short

    all_results[result_key] = result_entry

    with open(RESULTS_FILE, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\nResults saved to {RESULTS_FILE} under key '{result_key}'")


if __name__ == "__main__":
    main()
