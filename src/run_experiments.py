"""Orchestrator: runs all three experiments end-to-end.

This script ties together the full experimental pipeline:
  1. Main comparison — all 5 models on PhraseBank test + Twitter OOD
  2. OOD generalization — (covered by --eval-twitter in each script)
  3. Learning curve — fine-tune RoBERTa & FinBERT at varying training sizes
  4. Plot generation — creates all figures from results JSON files

Each step checks whether results already exist and skips if so (unless
--force is passed). This makes it safe to re-run after a partial failure.

Usage:
    # Run everything (LLM eval locally, fine-tuning needs Colab)
    python -m src.run_experiments

    # Only run local steps (baseline + LLM eval + plots)
    python -m src.run_experiments --skip-finetune

    # Force re-run everything
    python -m src.run_experiments --force

    # Only generate plots from existing results
    python -m src.run_experiments --plots-only
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

RESULTS_DIR = Path("results")
PYTHON = sys.executable


def _run(cmd: list[str], description: str) -> bool:
    """Run a subprocess and return True on success."""
    print(f"\n{'=' * 60}")
    print(f"  {description}")
    print(f"  cmd: {' '.join(cmd)}")
    print(f"{'=' * 60}\n")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"\n  FAILED (exit code {result.returncode})")
        return False
    return True


def _result_exists(key: str, file: str = "main_comparison.json") -> bool:
    """Check if a result key already exists in a results file."""
    path = RESULTS_DIR / file
    if not path.exists():
        return False
    with open(path) as f:
        data = json.load(f)
    return key in data


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all experiments")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run experiments even if results exist",
    )
    parser.add_argument(
        "--skip-finetune",
        action="store_true",
        help="Skip fine-tuning (run on Colab instead)",
    )
    parser.add_argument(
        "--skip-llm",
        action="store_true",
        help="Skip LLM evaluation (requires API key)",
    )
    parser.add_argument(
        "--plots-only",
        action="store_true",
        help="Only generate plots from existing results",
    )
    args = parser.parse_args()

    if args.plots_only:
        _run([PYTHON, "-m", "src.plots"], "Generating all plots")
        return

    # ------------------------------------------------------------------
    # Step 1: TF-IDF baseline
    # ------------------------------------------------------------------
    if args.force or not _result_exists("tfidf_logreg"):
        _run(
            [PYTHON, "-m", "src.baseline_tfidf", "--eval-twitter"],
            "Step 1/5: TF-IDF + LogReg baseline",
        )
    else:
        print("\n  Step 1/5: TF-IDF baseline — already exists, skipping.")

    # ------------------------------------------------------------------
    # Step 2: Fine-tune RoBERTa-base
    # ------------------------------------------------------------------
    if not args.skip_finetune:
        if args.force or not _result_exists("roberta-base"):
            _run(
                [PYTHON, "-m", "src.finetune", "--model", "roberta-base", "--eval-twitter"],
                "Step 2/5: Fine-tune RoBERTa-base",
            )
        else:
            print("\n  Step 2/5: RoBERTa-base — already exists, skipping.")
    else:
        print("\n  Step 2/5: RoBERTa fine-tuning — skipped (use Colab).")

    # ------------------------------------------------------------------
    # Step 3: Fine-tune FinBERT
    # ------------------------------------------------------------------
    if not args.skip_finetune:
        if args.force or not _result_exists("finbert"):
            _run(
                [PYTHON, "-m", "src.finetune", "--model", "ProsusAI/finbert", "--eval-twitter"],
                "Step 3/5: Fine-tune FinBERT",
            )
        else:
            print("\n  Step 3/5: FinBERT — already exists, skipping.")
    else:
        print("\n  Step 3/5: FinBERT fine-tuning — skipped (use Colab).")

    # ------------------------------------------------------------------
    # Step 4: LLM zero-shot evaluation
    # ------------------------------------------------------------------
    if not args.skip_llm:
        if args.force or not _result_exists("haiku"):
            _run(
                [PYTHON, "-m", "src.evaluate_llm", "--model", "all", "--eval-twitter"],
                "Step 4/5: LLM zero-shot evaluation (Haiku + Sonnet)",
            )
        else:
            print("\n  Step 4/5: LLM evaluation — already exists, skipping.")
    else:
        print("\n  Step 4/5: LLM evaluation — skipped.")

    # ------------------------------------------------------------------
    # Step 5: Generate plots
    # ------------------------------------------------------------------
    _run([PYTHON, "-m", "src.plots"], "Step 5/5: Generating plots")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print(f"\n{'=' * 60}")
    print("  All experiments complete!")
    print(f"{'=' * 60}")

    main_file = RESULTS_DIR / "main_comparison.json"
    if main_file.exists():
        with open(main_file) as f:
            results = json.load(f)
        print(f"\n  Results in {main_file}:")
        for key, data in results.items():
            if "phrasebank_test" in data:
                acc = data["phrasebank_test"]["accuracy"]
                f1 = data["phrasebank_test"]["macro_f1"]
                print(f"    {key:<20s}  acc={acc:.4f}  f1={f1:.4f}")

    print(f"\n  Figures saved to {Path('figures').resolve()}/")
    print(f"  Results saved to {RESULTS_DIR.resolve()}/")


if __name__ == "__main__":
    main()
