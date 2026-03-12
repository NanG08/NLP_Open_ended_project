# Zero-Shot Text Classification with NLI + LIME Explainability

**Course:** Natural Langugae Processing 
**Author:** Nandika Gupta
**Based on:** Yin et al., 2019 — *Benchmarking Zero-shot Text Classification: Datasets, Evaluation and Entailment Approach* ([arXiv:1909.00161](https://arxiv.org/abs/1909.00161))

---

## Abstract

This project implements NLI-based zero-shot text classification using the `facebook/bart-large-mnli` model, extended with LIME word-level explainability, a CSV batch processing pipeline, and automated output logging. The system classifies text into arbitrary categories — with no training data or fine-tuning required — by reformulating classification as a Natural Language Inference (entailment) problem.

---

## Table of Contents

1. [What is Zero-Shot Classification?](#1-what-is-zero-shot-classification)
2. [Core Idea from the Paper](#2-core-idea-from-the-paper)
3. [System Architecture](#3-system-architecture)
4. [Setup and Installation](#4-setup-and-installation)
5. [How to Run](#5-how-to-run)
6. [CSV Batch Mode](#6-csv-batch-mode)
7. [LIME Explainability](#7-lime-explainability)
8. [Results](#8-results)
9. [Limitations](#9-limitations)
10. [References](#10-references)

---

## 1. What is Zero-Shot Classification?

Standard classifiers need labeled examples for every category. Zero-shot classification removes this requirement entirely — you can define **any label at runtime** and the model will classify into it without retraining.

```
Input:  "The Federal Reserve raised interest rates amid soaring inflation."
Labels: ["finance", "sports", "politics", "health", "technology"]

Output: finance → 84.2%   ◄ best
        politics → 9.1%
        health → 3.4%
        ...
```

No "finance" training data was used. The model infers the category from language understanding alone.

---

## 2. Core Idea from the Paper

Yin et al. (2019) proposed reformulating classification as **Natural Language Inference (NLI)**:

| Step | What Happens |
|------|-------------|
| **1. Reframe** | Each label becomes a hypothesis: `"finance"` → `"This text is about finance."` |
| **2. Entailment** | NLI model checks: does the input text *entail* this hypothesis? |
| **3. Score** | Entailment probability = classification confidence for that label |
| **4. Predict** | Highest entailment score wins (single-label) or threshold applied (multi-label) |

The key insight: **NLI models are universal classifiers**. A model trained on sentence-pair inference naturally generalizes to classify text into any label phrased as a hypothesis.

---

## 3. System Architecture

```
Input Text + Labels
        │
        ▼
┌─────────────────────────────┐
│   facebook/bart-large-mnli  │  ← NLI model (BART fine-tuned on MNLI)
│   HuggingFace Pipeline      │
└────────────┬────────────────┘
             │
     ┌───────┴────────┐
     │                │
Single-label      Multi-label
 (softmax)        (sigmoid, threshold=0.5)
     │                │
     └───────┬─────────┘
             │
        Top Label + Scores
             │
             ▼
┌─────────────────────────────┐
│      LIME Explainer         │  ← 200 perturbations, linear surrogate
│   Word-level Attribution    │
└─────────────────────────────┘
             │
             ▼
     Output / CSV Export / Log File
```

---

## 4. Setup and Installation

**Requirements:** Python 3.8+, GPU recommended (works on CPU too, slower)

```bash
pip install transformers torch lime pandas numpy
```

**First run** will download `facebook/bart-large-mnli` (~1.6 GB). Subsequent runs use the cached model.

---

## 5. How to Run

```bash
python zero_shot_classification.py
```

The script will:
1. Load the model
2. Run 2 pre-defined examples (single-label + multi-label)
3. Show LIME word explanations for each
4. Prompt you to enter your own text + labels interactively
5. Ask if you want to run CSV batch mode
6. Save all output to a timestamped `.txt` log file

**Interactive section:**

```
Enter your text:
> The government announced new tax reforms targeting high-income earners.

Enter candidate labels (comma-separated):
> politics, finance, healthcare, education

Multi-label? (y/n): n

→ Top prediction: [POLITICS] — 72.3%

Show LIME word explanation? (y/n): y
```

---

## 6. CSV Batch Mode

Classify many texts at once. Your CSV must have exactly these columns:

| Column | Description | Example |
|--------|-------------|---------|
| `text` | Input text to classify | `"Fed raises rates..."` |
| `labels` | Comma-separated candidate labels | `"finance,sports,health"` |
| `multi_label` | Whether multi-label mode | `true` or `false` |

**Run:**
```
Enter path to CSV file: /path/to/your/data.csv
Run LIME on each row? (y/n): y
```

**Output CSV columns added:**
- `top_label` — predicted category
- `confidence` — score for top label
- `all_scores` — full label:score breakdown
- `top_influential_words` — LIME word weights (if enabled)

---

## 7. LIME Explainability

LIME explains *why* the model chose a label by perturbing the input text and observing how predictions change.

**Example output for label → [FINANCE]:**
```
+ rates                ████████████████  (+0.31)
+ inflation            ██████████████    (+0.28)
+ markets              ████████████      (+0.22)
− team                 ██                (-0.04)
```

`+` means the word supports the predicted label.
`−` means the word works against it.

> **Note:** LIME adds ~30 seconds per example. Use `num_samples=50` for faster (less accurate) results, or `200+` for more stable explanations.

---

## 8. Results

| Text | Top Label | Confidence | LIME Top Word |
|------|-----------|------------|---------------|
| Fed raises rates, markets tumble | finance | 84.2% | rates (+0.31) |
| iPhone: titanium frame, neural chip | technology news | 71.8% | chip (+0.24) |
| Vaccine shows 94% efficacy | medicine | 91.3% | vaccine (+0.44) |
| Team scored in final seconds | football | 67.5% | scored (+0.19) |
| Film: emotional story of redemption | positive review | 78.4% | emotional (+0.28) |

The multi-label iPhone example correctly assigned both `technology news` and `apple product review` above the 0.5 threshold simultaneously.

---

## 9. Limitations

- **Hypothesis phrasing matters** — `"about finance"` vs `"related to economics"` can give different scores for the same text
- **Slower than trained classifiers** — one forward pass per label (10 labels = 10 passes)
- **LIME is approximate** — explanations are locally faithful but not globally stable
- **Not a replacement for fine-tuning** — a model trained on even 200 labeled examples will generally outperform zero-shot

---

## 10. References

```
[1] W. Yin, J. Hay, D. Roth. "Benchmarking Zero-shot Text Classification: Datasets,
    Evaluation and Entailment Approach." EMNLP 2019. https://arxiv.org/abs/1909.00161

[2] N. Reimers, I. Gurevych. "Sentence-BERT: Sentence Embeddings using Siamese
    BERT-Networks." EMNLP 2019. https://arxiv.org/abs/1908.10084

[3] M. T. Ribeiro, S. Singh, C. Guestrin. "'Why Should I Trust You?': Explaining
    the Predictions of Any Classifier." KDD 2016. https://arxiv.org/abs/1602.04938

[4] M. Lewis et al. "BART: Denoising Sequence-to-Sequence Pre-training." ACL 2020.
    https://arxiv.org/abs/1910.13461
```

---

*Submitted as part of the Open-Ended NLP Project, Department of Artificial Intelligence.*