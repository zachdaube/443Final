# CS443 Final Project: Financial Sentiment Classification

When is fine-tuning a small model worth it over zero-shot prompting a large model — and does domain-pretraining change the answer?

## Models (5 total)

| Model | Type | Parameters |
|---|---|---|
| TF-IDF + Logistic Regression | Classical baseline | — |
| RoBERTa-base | General fine-tuned | ~125M |
| FinBERT (ProsusAI/finbert) | Domain fine-tuned | ~110M |
| Claude Haiku 4.5 | Zero-shot LLM | — |
| Claude Sonnet 4.5 | Zero-shot LLM | — |

## Datasets

- **Financial PhraseBank** (`sentences_allagree`) — 2,264 examples, stratified 70/15/15 split
- **Twitter Financial News Sentiment** — 1,000 stratified samples, out-of-distribution eval only

## Project Structure

```
├── src/
│   ├── data_loader.py       # loads datasets, produces splits
│   ├── metrics.py            # accuracy, macro F1, per-class F1, confusion matrix
│   ├── baseline_tfidf.py     # TF-IDF + LogReg baseline
│   ├── finetune.py           # fine-tunes RoBERTa or FinBERT
│   ├── evaluate_llm.py       # zero-shot via Anthropic API
│   ├── plots.py              # generates figures from results JSON
│   └── run_experiments.py    # orchestrator
├── notebooks/
│   ├── colab_experiments.ipynb   # GPU training on Colab
│   └── error_analysis.ipynb     # qualitative analysis
├── results/                  # JSON results (committed)
├── figures/                  # generated plots (committed)
├── data/                     # downloaded datasets (gitignored)
├── models/                   # fine-tuned checkpoints (gitignored)
├── cache/                    # LLM response cache (gitignored)
└── paper/                    # LaTeX source
```

## Setup

```bash
# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Add your Anthropic API key
echo "ANTHROPIC_API_KEY=sk-ant-..." > .env
```

## Running Experiments

There are three ways to run things depending on what you need.

### Option A: Run everything locally (except fine-tuning)

```bash
# This runs baseline + LLM eval + plots, skipping GPU fine-tuning
python -m src.run_experiments --skip-finetune
```

### Option B: Step by step

**1. TF-IDF baseline** (runs locally, ~10 seconds)

```bash
python -m src.baseline_tfidf --eval-twitter
```

**2. Fine-tune RoBERTa & FinBERT** (run on Colab with GPU)

Upload the project to Google Colab and open `notebooks/colab_experiments.ipynb`. Select a GPU runtime, then run the cells. Download `results/main_comparison.json` and `results/learning_curve.json` back to your local project.

Or run directly if you have a GPU:

```bash
python -m src.finetune --model roberta-base --eval-twitter
python -m src.finetune --model ProsusAI/finbert --eval-twitter
```

**3. LLM zero-shot evaluation** (runs locally, requires API key)

```bash
# Evaluate both models on both datasets
python -m src.evaluate_llm --model all --eval-twitter
```

Responses are cached to `cache/` — reruns are free.

**4. Generate plots**

```bash
python -m src.plots
```

### Option C: Full orchestrator

```bash
# Everything (needs GPU + API key)
python -m src.run_experiments

# Re-run from scratch
python -m src.run_experiments --force

# Just regenerate plots
python -m src.run_experiments --plots-only
```

## Colab Workflow

1. Push your project to GitHub (or zip and upload)
2. Open `notebooks/colab_experiments.ipynb` in Colab
3. Set runtime to **GPU** (Runtime > Change runtime type)
4. Run all cells — this handles setup, baseline, fine-tuning, and learning curves
5. Download the `results.zip` file at the end
6. Unzip into your local `results/` directory
7. Run `python -m src.plots` locally to generate figures

## Results

All experiment results are saved as JSON in `results/`:

- `main_comparison.json` — accuracy, macro F1, per-class metrics, cost, latency for all 5 models
- `learning_curve.json` — macro F1 at training sizes [100, 250, 500, 1000, full]
- `generalization.json` — OOD performance on Twitter data (also included in main_comparison under `twitter_ood` keys)

Figures are saved to `figures/`.

## Experiments

1. **Main comparison** — all 5 models on PhraseBank test set
2. **OOD generalization** — same 5 models on Twitter eval set (no retraining)
3. **Learning curve** — RoBERTa and FinBERT at training sizes [100, 250, 500, 1000, full], with LLM zero-shot scores as horizontal reference lines
