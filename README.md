# lm-confidence — Honest confidence for MCQ LMs (ARC-Easy)

This repo provides a small, practical pipeline for turning an instruction-tuned causal LM into a multiple-choice (MCQ) system that reports well-founded confidence values.

Instead of asking the model to self-report a confidence number (often miscalibrated), we:
- Score each answer choice (A/B/C/D) by teacher-forced log-likelihood.
- Convert scores to probabilities with softmax.
- Optionally calibrate those probabilities using temperature scaling fit on a validation split.

Demo target: the AI2 Reasoning Challenge (ARC-Easy).
- Dataset: https://huggingface.co/datasets/allenai/ai2_arc
- ARC paper: https://arxiv.org/abs/1803.05457

Default model used in examples: `Qwen/Qwen2.5-1.5B-Instruct` (model card: https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)

---

## Why this project

Self-reported confidences like `{"choice":"B","confidence":0.93}` are often unreliable. Calibrated confidence means: when the model says "0.80" the answer is correct ~80% of the time.

We compute confidence from the model's own next-token probabilities, then apply temperature scaling (a single scalar `T`) as a post-hoc calibration step. This does not change model weights.

Reference: Guo et al., "On Calibration of Modern Neural Networks" (2017): https://arxiv.org/abs/1706.04599

---

## How calibration works (brief)

For each question x we compute raw scores for labels:

```
scores = [score(A), score(B), score(C), score(D)]
```

We convert to probabilities with softmax after dividing by temperature T:

```
p(y | x) = softmax(scores / T)
```

Fitting T on validation minimizes the negative log-likelihood of the correct labels. Typically:
- `T > 1` softens (reduces overconfidence).
- `T < 1` sharpens (increases confidence).

Fitting T is cheap (single scalar) and often improves ECE and Brier score.

---

## Repo layout

```
lm-confidence/
├─ src/
│  ├─ run_eval.py       # runs MCQ scoring + optional temperature fitting, writes JSONL
│  ├─ metrics.py        # accuracy/coverage/calibration metrics helpers
│  └─ plots.py          # risk–coverage, reliability diagram, confidence histogram + summary JSON
└─ results/
   ├─ preds.jsonl       # written by run_eval.py
   ├─ temperature.json  # written when you fit temperature
   └─ *.png             # plots written by plots.py
```

---

## Install (recommended: virtualenv)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install torch transformers datasets tqdm numpy matplotlib
```

Notes:
- On Apple Silicon, PyTorch may use MPS automatically.
- `datasets` will download ARC from Hugging Face the first time it's used.

---

## Quickstart

1) Fit temperature `T` on validation (this saves `results/temperature.json`). This is the calibration step — it does not retrain model weights.

```bash
source .venv/bin/activate
python src/run_eval.py \
  --split validation \
  --fit_temperature \
  --temperature_out results/temperature.json \
  --out results/val_preds.jsonl
```

You should see something like:
- `Auto-calibrated temperature T=...`
- `Wrote: results/temperature.json`

2) Evaluate on test using the saved temperature file

```bash
python src/run_eval.py \
  --split test \
  --n 200 \
  --temperature_file results/temperature.json \
  --out results/preds.jsonl
```

3) Generate plots and a summary

```bash
python src/plots.py --preds results/preds.jsonl --out_dir results
```

Outputs (examples):
- `results/risk_coverage.png`
- `results/reliability.png`
- `results/confidence_hist.png`
- `results/summary_plots.json`

---

## Metrics: what to look for

Example post-calibration numbers:
- Accuracy: ~0.845
- ECE (10 bins): ~0.0566 (lower is better)
- Brier: ~0.0792 (lower is better)

Notes:
- ECE is sensitive to binning and sample size — compare runs consistently.
- Brier penalizes confident wrong predictions and tends to be more stable on small samples.

Risk–coverage curve: shows how accuracy improves when answering only the most confident subset.

---

## Common issue: missing `results/temperature.json`

If you get `FileNotFoundError: results/temperature.json` it means you didn't write the file during calibration. Re-run the validation calibration command above (step 1) and then re-run the test evaluation with `--temperature_file results/temperature.json`.

---

## How scoring works (core idea)

We compute label scores directly from the model's token probabilities, e.g.:

- `score(A) = log p("A" | prompt)`
- `score(B) = log p("B" | prompt)`

We score formatting variants (e.g. `"A"`, `" A"`, `"\nA"`) and combine them robustly. Final predictions:

- `pred = argmax p(label)`
- `confidence = max p(label)`

The confidence is therefore the model's own probability mass for the top label — an "honest" estimate.

---

## Playground (interactive)

Create `src/playground.py` to experiment interactively. Save the example below as `src/playground.py` and run it with `python src/playground.py --temperature_file results/temperature.json`.

```python
# src/playground.py — small interactive MCQ inspector
import argparse
import json
from typing import List

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from run_eval import (
    CHOICES,
    CHOICE_PREFIXES,
    build_prompt,
    score_labels_with_prefix_variants,
    pick_device,
)

def format_mcq(question: str, choices_text: List[str]) -> str:
    lines = [question.strip(), ""]
    for lab, txt in zip(CHOICES, choices_text):
        lines.append(f"{lab}. {txt.strip()}")
    return "\n".join(lines)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--temperature_file", default=None)
    args = ap.parse_args()

    device = pick_device()
    print(f"Device: {device}")

    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token = tok.eos_token

    dtype = torch.float16 if device == "mps" else None
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype)
    model.to(device).eval()

    T = 1.0
    if args.temperature_file:
        with open(args.temperature_file, "r", encoding="utf-8") as f:
            T = float(json.load(f).get("T", 1.0))
    print(f"Temperature T = {T:.6f}")

    print("\nEnter a question and 4 choices.\n")

    while True:
        q = input("Question (blank to quit): ").strip()
        if not q:
            break

        choices_text = [input(f"{lab}: ").strip() for lab in CHOICES]

        qblock = format_mcq(q, choices_text)
        pack = build_prompt(tok, qblock)

        scores, _variant_debug = score_labels_with_prefix_variants(
            model=model,
            tok=tok,
            device=device,
            prompt=pack.prompt,
            add_special_tokens=pack.add_special_tokens,
            prefixes=CHOICE_PREFIXES,
        )

        probs = torch.softmax(scores / float(T), dim=0)
        pred_idx = int(torch.argmax(probs).item())
        pred = CHOICES[pred_idx]
        conf = float(probs[pred_idx].item())

        print("\n--- Result ---")
        print(f"Pred: {pred}")
        print(f"Confidence: {conf:.4f}")
        print("Probs:")
        for i, lab in enumerate(CHOICES):
            print(f"  {lab}: {float(probs[i].item()):.4f}")
        print("-------------\n")

if __name__ == "__main__":
    main()
```

---

## Git / pushing

Typical workflow from the project root:

```bash
git init
git add .
git commit -m "Add calibrated MCQ confidence scoring + plots"
git branch -M main
git remote add origin https://github.com/<YOUR_USERNAME>/<YOUR_REPO>.git
git push -u origin main
```

If you already have a remote configured:

```bash
git status
git add .
git commit -m "Update calibration + README"
git push
```

---

## Repro tips and gotchas

- Don’t fit temperature on test. Fit on validation and apply to test to avoid leakage.
- ECE can be noisy on small samples; increase `--n` for more stable calibration estimates.
- If MPS performance is poor, fit `T` once and reuse `results/temperature.json`, and evaluate fewer examples during iteration (e.g. `--n 50`).
- If you change models, re-fit `T` (different models produce different probability shapes).

---

## License / attribution

Upstream resources used:
- ARC dataset (Hugging Face): https://huggingface.co/datasets/allenai/ai2_arc
- Qwen2.5 model (Hugging Face): https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct
- Transformers chat templating docs: https://huggingface.co/docs/transformers/main/en/chat_templating
- Calibration paper (Guo et al., 2017): https://arxiv.org/abs/1706.04599
- ARC paper (Clark et al., 2018): https://arxiv.org/abs/1803.05457

Check each upstream page for its license and terms before redistributing models or datasets.
# lm-confidence — *Honest* Confidence for MCQ LMs (ARC-Easy)

This repo is a small, practical project for turning an instruction-tuned causal LM into a **multiple-choice model with meaningful confidence**.

Instead of asking the model to *say* a confidence number (which is usually poorly calibrated), we:
1) **score each answer choice** (A/B/C/D) by **teacher-forced log-likelihood**,  
2) convert scores to probabilities with **softmax**, and  
3) optionally **calibrate** those probabilities using **temperature scaling** fit on a **validation split**.

The demo target is the **AI2 Reasoning Challenge (ARC)** dataset (ARC-Easy).  
- Dataset: https://huggingface.co/datasets/allenai/ai2_arc  
- Paper: “Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge” (Clark et al., 2018): https://arxiv.org/abs/1803.05457

Default model: **Qwen/Qwen2.5-1.5B-Instruct**  
- Model card: https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct

---

## Why this exists (and what “calibration” means here)

If you prompt an LLM to output `{"choice":"B","confidence":0.93}`, the number is often not reliable.  
A *calibrated* model means:

> When it says “0.80 confidence,” it should be correct about ~80% of the time.

This repo avoids self-reported confidence and instead computes confidence from the model’s own next-token probabilities. Then we apply **temperature scaling**, a simple and widely used post-hoc calibration method:

- Temperature scaling paper: “On Calibration of Modern Neural Networks” (Guo et al., 2017): https://arxiv.org/abs/1706.04599

**Important:** calibration here is **NOT retraining the model weights**.  
It only fits a **single scalar** `T` (temperature) on validation data.

---

## What “Calibrate(T) on validation” is doing

When you see:

Calibrate(T) on validation: 100%|…| 570/570 […]
Auto-calibrated temperature T=1.965086 (fit on validation, n_fit=549)

"""
# lm-confidence — Honest confidence for MCQ LMs (ARC-Easy)

This repo provides a small, practical pipeline for turning an instruction-tuned causal LM into a multiple-choice (MCQ) system that reports well-founded confidence values.

Instead of asking the model to self-report a confidence number (often miscalibrated), we:
- Score each answer choice (A/B/C/D) by teacher-forced log-likelihood.
- Convert scores to probabilities with softmax.
- Optionally calibrate those probabilities using temperature scaling fit on a validation split.

Demo target: the AI2 Reasoning Challenge (ARC-Easy).
- Dataset: https://huggingface.co/datasets/allenai/ai2_arc
- ARC paper: https://arxiv.org/abs/1803.05457

Default model used in examples: `Qwen/Qwen2.5-1.5B-Instruct` (model card: https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)

---

## Why this project

Self-reported confidences like `{"choice":"B","confidence":0.93}` are often unreliable. Calibrated confidence means: when the model says "0.80" the answer is correct ~80% of the time.

We compute confidence from the model's own next-token probabilities, then apply temperature scaling (a single scalar `T`) as a post-hoc calibration step. This does not change model weights.

Reference: Guo et al., "On Calibration of Modern Neural Networks" (2017): https://arxiv.org/abs/1706.04599

---

## How calibration works (brief)

For each question x we compute raw scores for labels:

    scores = [score(A), score(B), score(C), score(D)]

We convert to probabilities with softmax after dividing by temperature T:

    p(y | x) = softmax(scores / T)

Fitting T on validation minimizes the negative log-likelihood of the correct labels. Typically:
- `T > 1` softens (reduces overconfidence).
- `T < 1` sharpens (increases confidence).

Fitting T is cheap (single scalar) and often improves ECE and Brier score.

---

## Repo layout

```
lm-confidence/
├─ src/
│  ├─ run_eval.py       # runs MCQ scoring + optional temperature fitting, writes JSONL
│  ├─ metrics.py        # accuracy/coverage/calibration metrics helpers
│  └─ plots.py          # risk–coverage, reliability diagram, confidence histogram + summary JSON
└─ results/
   ├─ preds.jsonl       # written by run_eval.py
   ├─ temperature.json  # written when you fit temperature
   └─ *.png             # plots written by plots.py
```

---

## Install (recommended: virtualenv)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install torch transformers datasets tqdm numpy matplotlib
```

Notes:
- On Apple Silicon, PyTorch may use MPS automatically.
- `datasets` will download ARC from Hugging Face the first time it's used.

---

## Quickstart

1) Fit temperature `T` on validation (this saves `results/temperature.json`). This is the calibration step — it does not retrain model weights.

```bash
source .venv/bin/activate
python src/run_eval.py \
  --split validation \
  --fit_temperature \
  --temperature_out results/temperature.json \
  --out results/val_preds.jsonl
```

You should see something like:
- `Auto-calibrated temperature T=...`
- `Wrote: results/temperature.json`

2) Evaluate on test using the saved temperature file

```bash
python src/run_eval.py \
  --split test \
  --n 200 \
  --temperature_file results/temperature.json \
  --out results/preds.jsonl
```

3) Generate plots and a summary

```bash
python src/plots.py --preds results/preds.jsonl --out_dir results
```

Outputs (examples):
- `results/risk_coverage.png`
- `results/reliability.png`
- `results/confidence_hist.png`
- `results/summary_plots.json`

---

## Metrics: what to look for

Example post-calibration numbers:
- Accuracy: ~0.845
- ECE (10 bins): ~0.0566 (lower is better)
- Brier: ~0.0792 (lower is better)

Notes:
- ECE is sensitive to binning and sample size — compare runs consistently.
- Brier penalizes confident wrong predictions and tends to be more stable on small samples.

Risk–coverage curve: shows how accuracy improves when answering only the most confident subset.

---

## Common issue: missing `results/temperature.json`

If you get `FileNotFoundError: results/temperature.json` it means you didn't write the file during calibration. Re-run the validation calibration command above (step 1) and then re-run the test evaluation with `--temperature_file results/temperature.json`.

---

## How scoring works (core idea)

We compute label scores directly from the model's token probabilities, e.g.:

- `score(A) = log p("A" | prompt)`
- `score(B) = log p("B" | prompt)`

We score formatting variants (e.g. `"A"`, `" A"`, `"\nA"`) and combine them robustly. Final predictions:

- `pred = argmax p(label)`
- `confidence = max p(label)`

The confidence is therefore the model's own probability mass for the top label — an "honest" estimate.

---

## Repro tips and gotchas

- Don’t fit temperature on test. Fit on validation and apply to test to avoid leakage.
- ECE can be noisy on small samples; increase `--n` for more stable calibration estimates.
- If MPS performance is poor, fit `T` once and reuse `results/temperature.json`, and evaluate fewer examples during iteration (e.g. `--n 50`).
- If you change models, re-fit `T` (different models produce different probability shapes).

---

## License / attribution

Upstream resources used:
- ARC dataset (Hugging Face): https://huggingface.co/datasets/allenai/ai2_arc
- Qwen2.5 model (Hugging Face): https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct
- Transformers chat templating docs: https://huggingface.co/docs/transformers/main/en/chat_templating
- Calibration paper (Guo et al., 2017): https://arxiv.org/abs/1706.04599
- ARC paper (Clark et al., 2018): https://arxiv.org/abs/1803.05457

Check each upstream page for its license and terms before redistributing models or datasets.