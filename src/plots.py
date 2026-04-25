"""Plotting utilities for financial sentiment classification experiments.

Generates publication-quality figures from the JSON results files. All plots
are saved to the figures/ directory.

Usage:
    python -m src.plots                  # generate all plots from results/
    python -m src.plots --only learning  # only learning curve
    python -m src.plots --only confusion # only confusion matrices
    python -m src.plots --only bar       # only bar chart comparison

Requires results/main_comparison.json and results/learning_curve.json to exist.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from src.data_loader import ID2LABEL

RESULTS_DIR = Path("results")
FIGURES_DIR = Path("figures")
LABEL_NAMES = [ID2LABEL[i] for i in sorted(ID2LABEL)]  # ["negative", "neutral", "positive"]

# Display names for models in plots
MODEL_DISPLAY = {
    "tfidf_logreg": "TF-IDF + LogReg",
    "roberta-base": "RoBERTa-base",
    "finbert": "FinBERT",
    "haiku": "Claude Haiku 4.5",
    "sonnet": "Claude Sonnet 4.5",
}

# Consistent colors per model
MODEL_COLORS = {
    "tfidf_logreg": "#7f8c8d",
    "roberta-base": "#3498db",
    "finbert": "#2ecc71",
    "haiku": "#e67e22",
    "sonnet": "#9b59b6",
}


def _load_json(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def _save_fig(fig: plt.Figure, name: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / f"{name}.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")


# ---------------------------------------------------------------------------
# Bar chart: main comparison (accuracy + macro F1 side by side)
# ---------------------------------------------------------------------------
def plot_bar_comparison(results: dict, dataset_key: str = "phrasebank_test") -> None:
    """Bar chart comparing all models on accuracy and macro F1."""
    models = []
    accuracies = []
    f1s = []
    colors = []

    display_order = ["tfidf_logreg", "roberta-base", "finbert", "haiku", "sonnet"]
    for key in display_order:
        if key in results and dataset_key in results[key]:
            models.append(MODEL_DISPLAY.get(key, key))
            accuracies.append(results[key][dataset_key]["accuracy"])
            f1s.append(results[key][dataset_key]["macro_f1"])
            colors.append(MODEL_COLORS.get(key, "#95a5a6"))

    if not models:
        print(f"  No data for {dataset_key}, skipping bar chart.")
        return

    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))
    bars1 = ax.bar(x - width / 2, accuracies, width, label="Accuracy", color=colors, alpha=0.8)
    bars2 = ax.bar(x + width / 2, f1s, width, label="Macro F1", color=colors, alpha=0.5,
                   edgecolor=colors, linewidth=1.5)

    ax.set_ylabel("Score")
    dataset_name = "PhraseBank Test" if dataset_key == "phrasebank_test" else "Twitter OOD"
    ax.set_title(f"Model Comparison — {dataset_name}")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15, ha="right")
    ax.legend()
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3)

    # Value labels on bars
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=8)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=8)

    suffix = "phrasebank" if dataset_key == "phrasebank_test" else "twitter"
    _save_fig(fig, f"bar_comparison_{suffix}")


# ---------------------------------------------------------------------------
# Confusion matrices
# ---------------------------------------------------------------------------
def plot_confusion_matrix(cm: list[list[int]], title: str, filename: str) -> None:
    """Plot a single confusion matrix as a heatmap."""
    cm_array = np.array(cm)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm_array,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=LABEL_NAMES,
        yticklabels=LABEL_NAMES,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    _save_fig(fig, filename)


def plot_all_confusion_matrices(results: dict, dataset_key: str = "phrasebank_test") -> None:
    """Plot confusion matrices for all models that have them."""
    for model_key, data in results.items():
        if dataset_key in data and "confusion_matrix" in data[dataset_key]:
            display = MODEL_DISPLAY.get(model_key, model_key)
            dataset_name = "PhraseBank" if dataset_key == "phrasebank_test" else "Twitter OOD"
            plot_confusion_matrix(
                data[dataset_key]["confusion_matrix"],
                title=f"{display} — {dataset_name}",
                filename=f"cm_{model_key}_{dataset_key}",
            )


# ---------------------------------------------------------------------------
# Learning curve
# ---------------------------------------------------------------------------
def plot_learning_curve(
    lc_results: dict,
    main_results: dict | None = None,
) -> None:
    """Plot macro F1 vs training size for fine-tuned models.

    Adds horizontal lines for LLM zero-shot scores if main_results is provided.
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    # Plot fine-tuned model curves
    for model_key, points in lc_results.items():
        sizes = [p["train_size"] for p in points]
        f1s = [p["macro_f1"] for p in points]
        color = MODEL_COLORS.get(model_key, "#333")
        display = MODEL_DISPLAY.get(model_key, model_key)
        ax.plot(sizes, f1s, "o-", color=color, label=display, linewidth=2, markersize=6)

    # Horizontal lines for LLM baselines
    if main_results:
        for llm_key in ["haiku", "sonnet"]:
            if llm_key in main_results and "phrasebank_test" in main_results[llm_key]:
                f1 = main_results[llm_key]["phrasebank_test"]["macro_f1"]
                color = MODEL_COLORS.get(llm_key, "#333")
                display = MODEL_DISPLAY.get(llm_key, llm_key)
                ax.axhline(y=f1, color=color, linestyle="--", linewidth=1.5,
                           label=f"{display} (zero-shot)", alpha=0.8)

    ax.set_xlabel("Training Set Size")
    ax.set_ylabel("Macro F1")
    ax.set_title("Learning Curve: Fine-tuned Models vs. Zero-shot LLMs")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    ax.set_ylim(0, 1.05)

    _save_fig(fig, "learning_curve")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def generate_all_plots() -> None:
    """Generate all plots from results JSON files."""
    main_file = RESULTS_DIR / "main_comparison.json"
    lc_file = RESULTS_DIR / "learning_curve.json"

    main_results = None
    if main_file.exists():
        main_results = _load_json(main_file)
        print("Generating bar chart (PhraseBank)...")
        plot_bar_comparison(main_results, "phrasebank_test")
        print("Generating bar chart (Twitter OOD)...")
        plot_bar_comparison(main_results, "twitter_ood")
        print("Generating confusion matrices (PhraseBank)...")
        plot_all_confusion_matrices(main_results, "phrasebank_test")
        print("Generating confusion matrices (Twitter OOD)...")
        plot_all_confusion_matrices(main_results, "twitter_ood")
    else:
        print(f"  {main_file} not found, skipping main comparison plots.")

    if lc_file.exists():
        lc_results = _load_json(lc_file)
        print("Generating learning curve...")
        plot_learning_curve(lc_results, main_results)
    else:
        print(f"  {lc_file} not found, skipping learning curve plot.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate experiment plots")
    parser.add_argument(
        "--only",
        choices=["bar", "confusion", "learning"],
        default=None,
        help="Generate only a specific plot type",
    )
    args = parser.parse_args()

    main_file = RESULTS_DIR / "main_comparison.json"
    lc_file = RESULTS_DIR / "learning_curve.json"

    if args.only is None:
        generate_all_plots()
    elif args.only == "bar":
        data = _load_json(main_file)
        plot_bar_comparison(data, "phrasebank_test")
        plot_bar_comparison(data, "twitter_ood")
    elif args.only == "confusion":
        data = _load_json(main_file)
        plot_all_confusion_matrices(data, "phrasebank_test")
        plot_all_confusion_matrices(data, "twitter_ood")
    elif args.only == "learning":
        lc = _load_json(lc_file)
        main_results = _load_json(main_file) if main_file.exists() else None
        plot_learning_curve(lc, main_results)

    print("\nDone.")


if __name__ == "__main__":
    main()
