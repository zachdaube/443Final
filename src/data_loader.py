"""Data loading and preprocessing for financial sentiment classification.

Handles two datasets:
  - Financial PhraseBank (takala/financial_phrasebank): primary train/val/test
  - Twitter Financial News Sentiment (zeroshot/twitter-financial-news-sentiment):
    out-of-distribution evaluation only

Both datasets are normalized to a unified label scheme:
    0 = negative, 1 = neutral, 2 = positive

This matches PhraseBank's native scheme. Twitter's native scheme
(0=Bearish, 1=Bullish, 2=Neutral) is remapped on load.

All splits are deterministic given a fixed seed, so every experiment
sees identical examples.
"""

from __future__ import annotations
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
import numpy as np
from datasets import Dataset, load_dataset
from sklearn.model_selection import train_test_split


# ---------------------------------------------------------------------------
# Unified label scheme
# ---------------------------------------------------------------------------
# We standardize on PhraseBank's scheme since it's our primary dataset.
LABEL_NEGATIVE = 0
LABEL_NEUTRAL = 1
LABEL_POSITIVE = 2

ID2LABEL = {0: "negative", 1: "neutral", 2: "positive"}
LABEL2ID = {v: k for k, v in ID2LABEL.items()}

# Twitter dataset uses a different native ordering. We remap on load.
# Twitter native: 0=Bearish, 1=Bullish, 2=Neutral
# Our scheme:     0=negative, 1=neutral, 2=positive
TWITTER_LABEL_REMAP = {
    0: LABEL_NEGATIVE,  # Bearish -> negative
    1: LABEL_POSITIVE,  # Bullish -> positive
    2: LABEL_NEUTRAL,   # Neutral -> neutral
}

DEFAULT_SEED = 42


@dataclass
class SplitSizes:
    "Train/validation/test split sizes, summing to 1"
    train: float = 0.70
    val: float = 0.15
    test: float = 0.15

    def __post_init__(self):
        total = self.train + self.val + self.test
        if not np.isclose(total, 1.0):
            raise ValueError(f"Split fractions must sum to 1.0, got {total}")

def _set_global_seed(seed: int) -> None:
    """Seed Python and NumPy RNGs for deterministic splits."""
    random.seed(seed)
    np.random.seed(seed)



def load_phrasebank(
    config: Literal[
        "sentences_allagree",
        "sentences_75agree",
        "sentences_66agree",
        "sentences_50agree",
    ] = "sentences_allagree",
    splits: SplitSizes | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Dataset]:

    """Load Financial PhraseBank and produce stratified train/val/test splits.

    The dataset ships with no canonical splits, so we create them here using
    stratified sampling on the label so every split has the same class
    distribution. Stratification matters because PhraseBank is heavily skewed
    toward neutral (~60%) and small absolute test-set counts in negative class
    are sensitive to random splitting.

    Args:
        config: Which agreement-level config to load. Default 'sentences_allagree'
            (2,264 examples, 100% annotator agreement) for cleanest signal.
        splits: SplitSizes specifying train/val/test fractions.
        seed: Random seed for reproducible splits.

    Returns:
        Dict with keys 'train', 'val', 'test', each a HuggingFace Dataset
        with columns 'text' (str) and 'label' (int in {0,1,2}).
    """
    if splits is None:
        splits = SplitSizes()

    _set_global_seed(seed)

    raw = load_dataset("takala/financial_phrasebank", config, trust_remote_code=True)
    # Config has only a 'train' split out of the box.
    ds = raw["train"]


    # Rename 'sentence' -> 'text' for consistency with Twitter dataset.
    ds = ds.rename_column("sentence", "text")

    texts = ds["text"]
    labels = ds["label"]

    # First split: train vs (val+test)
    train_texts, temp_texts, train_labels, temp_labels = train_test_split(
        texts,
        labels,
        test_size=(splits.val + splits.test),
        random_state=seed,
        stratify=labels,
    )

    # Second split: val vs test from the held-out portion.
    relative_test = splits.test / (splits.val + splits.test)
    val_texts, test_texts, val_labels, test_labels = train_test_split(
        temp_texts,
        temp_labels,
        test_size=relative_test,
        random_state=seed,
        stratify=temp_labels,
    )

    return {
        "train": Dataset.from_dict({"text": train_texts, "label": train_labels}),
        "val": Dataset.from_dict({"text": val_texts, "label": val_labels}),
        "test": Dataset.from_dict({"text": test_texts, "label": test_labels}),
    }


def load_twitter(eval_size: int | None = 1000, seed: int = DEFAULT_SEED,) -> Dataset:
    """Load Twitter Financial News Sentiment as an OOD evaluation set.

    The dataset's `validation` split is used (the train split is not needed
    since we never train on this data). Labels are remapped from the dataset's
    native (0=Bearish, 1=Bullish, 2=Neutral) scheme to our unified
    (0=negative, 1=neutral, 2=positive) scheme.

    Args:
        eval_size: If not None, downsample to this many examples (stratified
            on label) for cost reasons during LLM evaluation. Pass None to
            keep the full validation split.
        seed: Random seed for the downsample.

    Returns:
        A HuggingFace Dataset with columns 'text' (str) and 'label' (int in {0,1,2}).
    """
    _set_global_seed(seed)

    raw = load_dataset("zeroshot/twitter-financial-news-sentiment")
    # Use validation split. The dataset has 'train' (~9.5K) and 'validation' (~2.4K).
    ds = raw["validation"]

    # Remap labels to our unified scheme.
    ds = ds.map(lambda ex: {"label": TWITTER_LABEL_REMAP[ex["label"]]})

    if eval_size is not None and eval_size < len(ds):
        # Stratified downsample so class balance matches the full validation set.
        labels = np.array(ds["label"])
        indices = []
        rng = np.random.default_rng(seed)
        for cls in (LABEL_NEGATIVE, LABEL_NEUTRAL, LABEL_POSITIVE):
            cls_indices = np.where(labels == cls)[0]
            n_keep = round(eval_size * len(cls_indices) / len(labels))
            chosen = rng.choice(cls_indices, size=n_keep, replace=False)
            indices.extend(chosen.tolist())
        rng.shuffle(indices)
        ds = ds.select(indices)

    return ds


def class_distribution(ds: Dataset) -> dict[str, int]:
    """Return label name -> count for sanity checking and reporting."""
    labels = ds["label"]
    return {
        ID2LABEL[i]: int(sum(1 for label in labels if label == i))
        for i in (0, 1, 2)
    }


def save_splits_metadata(
    phrasebank_splits: dict[str, Dataset],
    twitter_eval: Dataset,
    out_path: str | Path,
) -> None:
    """Save split sizes and class distributions to JSON for the paper.

    The Datasets section of the report needs concrete numbers. This dumps
    everything needed in a single JSON file so the writing phase doesn't
    require re-running anything.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    metadata = {
        "phrasebank": {
            split: {
                "size": len(ds),
                "class_distribution": class_distribution(ds),
            }
            for split, ds in phrasebank_splits.items()
        },
        "twitter_ood": {
            "size": len(twitter_eval),
            "class_distribution": class_distribution(twitter_eval),
        },
        "label_scheme": ID2LABEL,
    }

    with open(out_path, "w") as f:
        json.dump(metadata, f, indent=2)



# ---------------------------------------------------------------------------
# Smoke test: run this file directly to verify everything loads correctly.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("Loading Financial PhraseBank (sentences_allagree)...")
    pb = load_phrasebank()
    for split_name, ds in pb.items():
        dist = class_distribution(ds)
        print(f"  {split_name:6s}: {len(ds):5d} examples  | {dist}")
    print(f"\n  example: {pb['train'][0]}")

    print("\nLoading Twitter Financial News Sentiment (eval subset)...")
    tw = load_twitter(eval_size=1000)
    print(f"  ood   : {len(tw):5d} examples  | {class_distribution(tw)}")
    print(f"\n  example: {tw[0]}")

    print("\nSaving metadata to data/splits_metadata.json...")
    save_splits_metadata(pb, tw, "data/splits_metadata.json")
    print("Done.")
