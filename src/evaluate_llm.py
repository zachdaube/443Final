"""Zero-shot sentiment classification via the Anthropic API.

Evaluates Claude Haiku 4.5 and Claude Sonnet 4.5 on financial sentiment
classification using a fixed prompt template. Responses are cached to disk
so reruns are free.

Usage:
    # Evaluate Haiku on PhraseBank test set
    python -m src.evaluate_llm --model claude-haiku-4-5

    # Evaluate Sonnet on PhraseBank test set
    python -m src.evaluate_llm --model claude-sonnet-4-5-20250929

    # Also evaluate on Twitter OOD set
    python -m src.evaluate_llm --model claude-haiku-4-5 --eval-twitter

    # Evaluate both models on both datasets
    python -m src.evaluate_llm --model all --eval-twitter

Requires ANTHROPIC_API_KEY in .env file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import anthropic
from dotenv import load_dotenv
from tqdm import tqdm
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src.data_loader import (
    DEFAULT_SEED,
    ID2LABEL,
    LABEL2ID,
    load_phrasebank,
    load_twitter,
)
from src.metrics import compute_metrics, print_metrics

load_dotenv()

RESULTS_DIR = Path("results")
RESULTS_FILE = RESULTS_DIR / "main_comparison.json"
CACHE_DIR = Path("cache")

# --- Models ---
MODELS = {
    "haiku": "claude-haiku-4-5-20250514",
    "sonnet": "claude-sonnet-4-5-20250514",
}

# Pricing per million tokens (as of early 2025)
PRICING = {
    "claude-haiku-4-5-20250514": {"input": 0.80, "output": 4.00},
    "claude-sonnet-4-5-20250514": {"input": 3.00, "output": 15.00},
}

MAX_WORKERS = 10

# --- Prompt template ---
SYSTEM_PROMPT = "You are a financial sentiment classifier."

USER_PROMPT_TEMPLATE = """Classify the following sentence from the perspective of an investor as positive, negative, or neutral.

Sentence: {sentence}

Respond with only one tag: <answer>positive</answer>, <answer>negative</answer>, or <answer>neutral</answer>."""


def _cache_path(model: str, dataset_name: str) -> Path:
    """Return the path to the JSONL cache file for a model+dataset pair."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / f"llm_{model}_{dataset_name}.jsonl"


def _cache_key(text: str) -> str:
    """Stable hash key for a sentence."""
    return hashlib.sha256(text.encode()).hexdigest()


def _load_cache(cache_file: Path) -> dict[str, dict]:
    """Load existing cache entries, keyed by text hash."""
    cache = {}
    if cache_file.exists():
        with open(cache_file) as f:
            for line in f:
                entry = json.loads(line)
                cache[entry["key"]] = entry
    return cache


def _append_cache(cache_file: Path, entry: dict) -> None:
    """Append a single result to the JSONL cache."""
    with open(cache_file, "a") as f:
        f.write(json.dumps(entry) + "\n")


def parse_answer(response_text: str) -> str | None:
    """Extract the label from <answer>...</answer> tags.

    Returns one of 'positive', 'negative', 'neutral', or None if parsing fails.
    """
    match = re.search(r"<answer>\s*(positive|negative|neutral)\s*</answer>", response_text, re.IGNORECASE)
    if match:
        return match.group(1).lower()
    return None


@retry(
    retry=retry_if_exception_type((anthropic.RateLimitError, anthropic.APIConnectionError, anthropic.InternalServerError)),
    wait=wait_exponential(multiplier=1, min=2, max=60),
    stop=stop_after_attempt(5),
)
def _call_api(client: anthropic.Anthropic, model: str, text: str) -> dict:
    """Make a single API call with retry on transient errors.

    Returns dict with raw response text, parsed label, and token usage.
    """
    response = client.messages.create(
        model=model,
        max_tokens=32,
        temperature=0,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": USER_PROMPT_TEMPLATE.format(sentence=text)}],
    )

    response_text = response.content[0].text
    parsed = parse_answer(response_text)
    return {
        "response_text": response_text,
        "parsed_label": parsed,
        "input_tokens": response.usage.input_tokens,
        "output_tokens": response.usage.output_tokens,
    }


def evaluate_model(
    model: str,
    texts: list[str],
    labels: list[int],
    dataset_name: str,
    max_workers: int = MAX_WORKERS,
) -> dict:
    """Evaluate a Claude model on a dataset using zero-shot prompting.

    Uses concurrent requests with caching and retry. Tracks total token usage
    and estimated cost.

    Args:
        model: Anthropic model identifier.
        texts: Input sentences.
        labels: Ground-truth labels (0/1/2).
        dataset_name: Name for cache file and display (e.g. 'phrasebank_test').
        max_workers: Number of concurrent API workers.

    Returns:
        Dict with metrics, token usage, cost, and timing info.
    """
    client = anthropic.Anthropic()
    cache_file = _cache_path(model, dataset_name)
    cache = _load_cache(cache_file)

    predictions = [None] * len(texts)
    total_input_tokens = 0
    total_output_tokens = 0
    parse_failures = 0
    cache_hits = 0
    api_calls = 0

    # Identify which texts need API calls vs cache hits
    uncached_indices = []
    for i, text in enumerate(texts):
        key = _cache_key(text)
        if key in cache:
            entry = cache[key]
            parsed = entry.get("parsed_label")
            if parsed and parsed in LABEL2ID:
                predictions[i] = LABEL2ID[parsed]
                total_input_tokens += entry.get("input_tokens", 0)
                total_output_tokens += entry.get("output_tokens", 0)
                cache_hits += 1
            else:
                uncached_indices.append(i)
        else:
            uncached_indices.append(i)

    print(f"  Cache hits: {cache_hits}/{len(texts)}, API calls needed: {len(uncached_indices)}")

    # Make API calls for uncached texts
    if uncached_indices:
        start_time = time.perf_counter()

        def _process(idx: int) -> tuple[int, dict]:
            result = _call_api(client, model, texts[idx])
            return idx, result

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(_process, i): i for i in uncached_indices}
            with tqdm(total=len(uncached_indices), desc=f"  {model}") as pbar:
                for future in as_completed(futures):
                    idx, result = future.result()
                    api_calls += 1

                    # Cache the result
                    key = _cache_key(texts[idx])
                    cache_entry = {
                        "key": key,
                        "text": texts[idx],
                        "model": model,
                        "dataset": dataset_name,
                        **result,
                    }
                    _append_cache(cache_file, cache_entry)

                    # Track tokens
                    total_input_tokens += result["input_tokens"]
                    total_output_tokens += result["output_tokens"]

                    # Parse prediction
                    parsed = result["parsed_label"]
                    if parsed and parsed in LABEL2ID:
                        predictions[idx] = LABEL2ID[parsed]
                    else:
                        parse_failures += 1
                        # Default to neutral on parse failure
                        predictions[idx] = LABEL2ID["neutral"]

                    pbar.update(1)

        api_elapsed = time.perf_counter() - start_time
    else:
        api_elapsed = 0.0

    # Compute metrics
    metrics = compute_metrics(labels, predictions)

    # Cost calculation
    pricing = PRICING.get(model, {"input": 0, "output": 0})
    cost = (total_input_tokens * pricing["input"] + total_output_tokens * pricing["output"]) / 1_000_000
    cost_per_1k = cost / len(texts) * 1000 if len(texts) > 0 else 0

    print(f"  Tokens: {total_input_tokens:,} input + {total_output_tokens:,} output")
    print(f"  Cost: ${cost:.4f} total, ${cost_per_1k:.4f} per 1K predictions")
    if parse_failures > 0:
        print(f"  Parse failures: {parse_failures} (defaulted to neutral)")

    return {
        **metrics,
        "num_examples": len(texts),
        "inference_seconds": round(api_elapsed, 2),
        "api_calls": api_calls,
        "cache_hits": cache_hits,
        "parse_failures": parse_failures,
        "total_input_tokens": total_input_tokens,
        "total_output_tokens": total_output_tokens,
        "estimated_cost_usd": round(cost, 4),
        "cost_per_1k": round(cost_per_1k, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-shot LLM evaluation")
    parser.add_argument(
        "--model",
        type=str,
        default="haiku",
        choices=["haiku", "sonnet", "all"] + list(MODELS.values()),
        help="Model to evaluate: 'haiku', 'sonnet', 'all', or a full model ID",
    )
    parser.add_argument(
        "--eval-twitter",
        action="store_true",
        help="Also evaluate on Twitter OOD set",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=MAX_WORKERS,
        help=f"Number of concurrent API workers (default: {MAX_WORKERS})",
    )
    args = parser.parse_args()

    # Resolve model list
    if args.model == "all":
        models_to_run = list(MODELS.items())
    elif args.model in MODELS:
        models_to_run = [(args.model, MODELS[args.model])]
    else:
        # Full model ID passed directly
        short = args.model.split("-")[1] if "-" in args.model else args.model
        models_to_run = [(short, args.model)]

    # --- Load data ---
    print("Loading PhraseBank...")
    pb = load_phrasebank()
    test_texts = pb["test"]["text"]
    test_labels = pb["test"]["label"]

    tw_texts, tw_labels = None, None
    if args.eval_twitter:
        print("Loading Twitter OOD set...")
        tw = load_twitter()
        tw_texts = tw["text"]
        tw_labels = tw["label"]

    # --- Load existing results ---
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if RESULTS_FILE.exists():
        with open(RESULTS_FILE) as f:
            all_results = json.load(f)
    else:
        all_results = {}

    # --- Run evaluations ---
    for short_name, model_id in models_to_run:
        print(f"\n{'=' * 60}")
        print(f"  Evaluating {model_id}")
        print(f"{'=' * 60}")

        # PhraseBank test
        print(f"\nPhraseBank test ({len(test_texts)} examples):")
        pb_results = evaluate_model(
            model_id, test_texts, test_labels, "phrasebank_test",
            max_workers=args.max_workers,
        )
        print_metrics(pb_results, title=f"{short_name} — PhraseBank Test")

        result_entry = {
            "model": short_name,
            "model_id": model_id,
            "phrasebank_test": pb_results,
        }

        # Twitter OOD
        if tw_texts is not None:
            print(f"\nTwitter OOD ({len(tw_texts)} examples):")
            tw_results = evaluate_model(
                model_id, tw_texts, tw_labels, "twitter_ood",
                max_workers=args.max_workers,
            )
            print_metrics(tw_results, title=f"{short_name} — Twitter OOD")
            result_entry["twitter_ood"] = tw_results

        all_results[short_name] = result_entry

    # --- Save results ---
    with open(RESULTS_FILE, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\nResults saved to {RESULTS_FILE}")


if __name__ == "__main__":
    main()
