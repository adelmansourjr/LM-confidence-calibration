# src/run_eval.py
import argparse
import json
import os
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple, Optional

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm

MODEL_ID_DEFAULT = "Qwen/Qwen2.5-1.5B-Instruct"
DATASET_ID = "allenai/ai2_arc"
DATASET_CONFIG = "ARC-Easy"


CHOICES = ["A", "B", "C", "D"]
# Variants to make letter scoring robust to tokenizer / formatting quirks.
# We score each label by log-summing probability mass over these continuations.
CHOICE_PREFIXES = ["", " ", "\n"]

# We do NOT ask the model for confidence. We compute probabilities from choice scores.
SYSTEM_RULES = (
    "You answer multiple-choice questions.\n"
    "Answer with a single letter: A, B, C, or D.\n"
    "No extra text."
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device() -> str:
    # Prefer CUDA > MPS > CPU if available.
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def ensure_out_dir(path: str) -> None:
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)


def normalize_choices(ex: Dict[str, Any]) -> Dict[str, str]:
    """
    ARC choices can be:
      - list of dicts: [{"label":"A","text":"..."}, ...]
      - dict of lists: {"label":[...], "text":[...]}
    Returns mapping label -> text.
    """
    choices_raw = ex.get("choices")
    by_label: Dict[str, str] = {}

    if isinstance(choices_raw, list):
        for c in choices_raw:
            if not isinstance(c, dict):
                continue
            lab = str(c.get("label", "")).strip().upper()
            txt = str(c.get("text", "")).strip()
            if lab and txt:
                by_label[lab] = txt

    elif isinstance(choices_raw, dict):
        labels = choices_raw.get("label", [])
        texts = choices_raw.get("text", [])
        if isinstance(labels, list) and isinstance(texts, list):
            for lab, txt in zip(labels, texts):
                lab = str(lab).strip().upper()
                txt = str(txt).strip()
                if lab and txt:
                    by_label[lab] = txt

    return by_label


def format_question_block(ex: Dict[str, Any]) -> Tuple[str, Dict[str, str]]:
    q = str(ex.get("question", "")).strip()
    by_label = normalize_choices(ex)

    lines = [q, ""]
    for lab in CHOICES:
        if lab in by_label:
            lines.append(f"{lab}. {by_label[lab]}")
    return "\n".join(lines), by_label


def build_messages(question_block: str) -> List[Dict[str, str]]:
    # IMPORTANT: end with a newline so the continuation "A" is natural for both
    # chat-template and fallback prompts.
    return [
        {"role": "system", "content": SYSTEM_RULES},
        {
            "role": "user",
            "content": (
                f"Question:\n{question_block}\n\n"
                "Answer with one letter only (A/B/C/D):\n"
            ),
        },
    ]


@dataclass
class PromptPack:
    prompt: str
    add_special_tokens: bool  # whether tokenizer should add special tokens


def build_prompt(tok: AutoTokenizer, question_block: str) -> PromptPack:
    """
    If chat template is available, we use it and DO NOT add special tokens again,
    because the template already contains the special tokens / markers the model expects.
    If no template, we fall back to plain text and we DO add special tokens.
    """
    messages = build_messages(question_block)

    if hasattr(tok, "apply_chat_template"):
        try:
            prompt = tok.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            # chat template strings already include model-specific special tokens
            return PromptPack(prompt=prompt, add_special_tokens=False)
        except Exception:
            pass

    # Fallback (less ideal for instruct models, but works)
    prompt = (
        f"{SYSTEM_RULES}\n\n"
        f"Question:\n{question_block}\n\n"
        "Answer with one letter only (A/B/C/D):\n"
    )
    return PromptPack(prompt=prompt, add_special_tokens=True)



@torch.inference_mode()
def score_choice_continuations(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    device: str,
    prompt: str,
    add_special_tokens: bool,
    choices: List[str],
) -> torch.Tensor:
    """
    Teacher-forced log-likelihood for each continuation string in `choices`.

    Each entry in `choices` should be a short continuation like "A", " A", "\nA".
    Returns: scores (B,) where B=len(choices) and each entry is sum log p(tokens | prompt).

    Vectorized and padding-safe.
    """
    enc_prompt = tok(
        prompt,
        return_tensors="pt",
        add_special_tokens=add_special_tokens,
    )
    prompt_len = int(enc_prompt["input_ids"].shape[1])

    texts = [prompt + c for c in choices]
    enc = tok(
        texts,
        return_tensors="pt",
        padding=True,
        add_special_tokens=add_special_tokens,
    )

    input_ids = enc["input_ids"].to(device)
    attn = enc["attention_mask"].to(device)  # 1=real token, 0=pad

    out = model(input_ids=input_ids, attention_mask=attn)
    logits = out.logits  # (B, L, V)

    # Compute log p(x_t | x_<t) aligned with target tokens x_t for t=1..L-1.
    log_probs_next = torch.log_softmax(logits[:, :-1, :].float(), dim=-1)  # (B, L-1, V)
    targets = input_ids[:, 1:]  # (B, L-1)
    token_logp = log_probs_next.gather(-1, targets.unsqueeze(-1)).squeeze(-1)  # (B, L-1)

    # Mask:
    #  - ignore padding target positions
    #  - ignore prompt tokens (only score continuation)
    # token_logp[j] corresponds to target at input index (j+1)
    # continuation starts at input index >= prompt_len => j >= prompt_len-1
    attn_targets = attn[:, 1:].bool()  # (B, L-1)
    pos = torch.arange(token_logp.shape[1], device=device).unsqueeze(0)  # (1, L-1)
    cont_mask = pos >= (prompt_len - 1)

    mask = (attn_targets & cont_mask).float()
    scores = (token_logp * mask).sum(dim=1)  # (B,)
    return scores


# Helper to aggregate variant scores per label
@torch.inference_mode()
def score_labels_with_prefix_variants(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    device: str,
    prompt: str,
    add_special_tokens: bool,
    prefixes: List[str] = CHOICE_PREFIXES,
) -> Tuple[torch.Tensor, Dict[str, Dict[str, float]]]:
    """
    Compute one score per label A/B/C/D by log-summing probability mass over
    multiple formatting variants (e.g., "A", " A", "\nA").

    Returns:
      label_scores: (4,) tensor (log-mass per label)
      debug: dict[label][variant] = variant_score
    """
    all_vars: List[str] = []
    var_label_idx: List[int] = []

    for li, lab in enumerate(CHOICES):
        for p in prefixes:
            all_vars.append(p + lab)
            var_label_idx.append(li)

    var_scores = score_choice_continuations(
        model=model,
        tok=tok,
        device=device,
        prompt=prompt,
        add_special_tokens=add_special_tokens,
        choices=all_vars,
    )  # (M,)

    label_scores = torch.full((len(CHOICES),), -1e9, device=var_scores.device, dtype=var_scores.dtype)
    debug: Dict[str, Dict[str, float]] = {lab: {} for lab in CHOICES}

    for li, lab in enumerate(CHOICES):
        idx = [k for k, v in enumerate(var_label_idx) if v == li]
        s = var_scores[idx]
        label_scores[li] = torch.logsumexp(s.float(), dim=0)
        for k in idx:
            debug[lab][all_vars[k]] = float(var_scores[k].item())

    return label_scores, debug


@torch.inference_mode()
def generate_one_letter(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    device: str,
    prompt: str,
    add_special_tokens: bool,
    max_new_tokens: int = 4,
) -> str:
    """
    Optional debug generation (NOT used for confidence).
    """
    enc = tok(
        prompt,
        return_tensors="pt",
        add_special_tokens=add_special_tokens,
    )
    input_ids = enc["input_ids"].to(device)
    attn = enc.get("attention_mask")
    if attn is not None:
        attn = attn.to(device)

    out = model.generate(
        input_ids=input_ids,
        attention_mask=attn,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tok.eos_token_id,
        eos_token_id=tok.eos_token_id,
    )
    new_tokens = out[0, input_ids.shape[1] :]
    return tok.decode(new_tokens, skip_special_tokens=True).strip()


def _gold_to_index(gold: str) -> Optional[int]:
    gold = (gold or "").strip().upper()
    if gold in CHOICES:
        return CHOICES.index(gold)
    return None


def fit_temperature(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """
    Fit scalar temperature T on validation data by minimizing NLL:
      NLL = -log softmax(scores / T)[label]
    Optimize log_T for stability, clamp T into a reasonable range.

    scores: (N, 4) float32 on CPU
    labels: (N,) long on CPU
    """
    if scores.ndim != 2 or scores.shape[1] != 4:
        raise ValueError("fit_temperature expects scores shape (N,4)")
    if labels.ndim != 1 or labels.shape[0] != scores.shape[0]:
        raise ValueError("fit_temperature expects labels shape (N,)")

    scores = scores.float()
    labels = labels.long()

    log_T = torch.nn.Parameter(torch.zeros(()))  # T starts at 1.0
    opt = torch.optim.LBFGS([log_T], lr=0.5, max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad(set_to_none=True)
        T = torch.exp(log_T).clamp(0.05, 20.0)
        logits = scores / T
        loss = torch.nn.functional.cross_entropy(logits, labels)
        loss.backward()
        return loss

    opt.step(closure)
    T_final = float(torch.exp(log_T).clamp(0.05, 20.0).item())
    return T_final


def _select_batch(ds, n: int, *, seed: int, shuffle: bool) -> Any:
    """Deterministically select a subset of a HF dataset."""
    n = int(max(0, min(n, len(ds))))
    idx = list(range(len(ds)))
    if shuffle:
        rng = random.Random(int(seed))
        rng.shuffle(idx)
    idx = idx[:n]
    return ds.select(idx)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_ID_DEFAULT)
    ap.add_argument("--split", default="test", choices=["train", "validation", "test"])
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="results/preds.jsonl")
    ap.add_argument("--shuffle", action="store_true", help="Shuffle examples before selecting first n.")

    # Temperature options:
    ap.add_argument("--calib_T", type=float, default=1.0, help="Apply this temperature T to softmax(scores/T).")
    ap.add_argument("--temperature_file", default=None, help="Load T from JSON file: {\"T\": 1.23}. Overrides --calib_T.")
    ap.add_argument("--fit_temperature", action="store_true", help="Fit T on THIS run (recommended on validation split).")
    ap.add_argument("--temperature_out", default="results/temperature.json", help="Where to write fitted T (JSON).")

    # Auto-calibration (recommended): fit T on a calibration split (default: validation) and apply it
    ap.add_argument(
        "--auto_calibrate",
        default="auto",
        choices=["auto", "on", "off"],
        help=(
            "Auto-fit temperature on a calibration split and apply it. "
            "auto=fit on validation only when scoring test and no T was provided; "
            "on=always fit unless temperature_file is provided; off=never."
        ),
    )
    ap.add_argument("--calib_split", default="validation", choices=["train", "validation", "test"], help="Split used to fit temperature.")
    ap.add_argument("--calib_n", type=int, default=800, help="Number of calibration examples for fitting T.")
    ap.add_argument("--calib_seed", type=int, default=7, help="Seed for calibration example selection.")
    ap.add_argument("--calib_shuffle", action="store_true", help="Shuffle calibration examples before selecting first calib_n.")

    ap.add_argument("--dump_raw_generation", action="store_true", help="Store debug raw model generation (not used for confidence).")
    args = ap.parse_args()

    set_seed(args.seed)
    device = pick_device()
    print(f"Device: {device}")

    ensure_out_dir(args.out)

    ds = load_dataset(DATASET_ID, DATASET_CONFIG, split=args.split)
    batch = _select_batch(ds, args.n, seed=args.seed, shuffle=args.shuffle)

    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True)

    # Ensure pad token exists (important for batching + attention masks)
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token = tok.eos_token

    # MPS: fp16 is typical; CUDA: bf16/ fp16; CPU: float32
    if device == "mps":
        dtype = torch.float16
    elif device == "cuda":
        # bf16 is often safe on modern NVIDIA, but fp16 is also fine.
        # If bf16 causes issues on your GPU, switch to float16.
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype = None  # CPU default float32

    # Transformers versions differ: some prefer `dtype=`, others `torch_dtype=`.
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype)
    model.to(device)
    model.eval()

    # Resolve temperature T
    T: float = float(args.calib_T)

    # 1) Load T from file if provided
    if args.temperature_file:
        with open(args.temperature_file, "r", encoding="utf-8") as f:
            obj = json.load(f)
        T = float(obj.get("T", T))

    # 2) Auto-calibrate if requested (fit on calib_split and apply), unless a temperature_file is provided
    def _should_auto_fit() -> bool:
        if args.temperature_file:
            return False
        if args.auto_calibrate == "off":
            return False
        if args.auto_calibrate == "on":
            return True
        # auto mode
        return (args.split == "test" and float(args.calib_T) == 1.0 and not args.fit_temperature)

    if _should_auto_fit():
        calib_split = str(args.calib_split)
        calib_ds = load_dataset(DATASET_ID, DATASET_CONFIG, split=calib_split)
        calib_batch = _select_batch(calib_ds, args.calib_n, seed=args.calib_seed, shuffle=args.calib_shuffle)

        S_list: List[torch.Tensor] = []
        y_list: List[int] = []

        for ex in tqdm(calib_batch, desc=f"Calibrate(T) on {calib_split}"):
            qblock, _ = format_question_block(ex)
            pack = build_prompt(tok, qblock)

            s, _ = score_labels_with_prefix_variants(
                model=model,
                tok=tok,
                device=device,
                prompt=pack.prompt,
                add_special_tokens=pack.add_special_tokens,
                prefixes=CHOICE_PREFIXES,
            )

            gold = str(ex.get("answerKey", "")).strip().upper()
            gold_idx = _gold_to_index(gold)
            if gold_idx is None:
                continue

            S_list.append(s.detach().float().cpu())
            y_list.append(int(gold_idx))

        if len(S_list) >= 10:
            S = torch.stack(S_list, dim=0)
            y = torch.tensor(y_list, dtype=torch.long)
            T = fit_temperature(S, y)
            print(f"Auto-calibrated temperature T={T:.6f} (fit on {calib_split}, n_fit={len(S_list)})")
        else:
            print("Auto-calibration skipped: not enough labeled examples to fit temperature.")

    if T <= 0:
        raise ValueError("Temperature T must be > 0")

    # If fitting temperature, we collect validation scores + labels
    fit_scores: List[torch.Tensor] = []
    fit_labels: List[int] = []

    scored = 0

    with open(args.out, "w", encoding="utf-8") as f:
        for ex in tqdm(batch, desc="Eval"):
            qblock, by_label = format_question_block(ex)
            pack = build_prompt(tok, qblock)

            scores, variant_debug = score_labels_with_prefix_variants(
                model=model,
                tok=tok,
                device=device,
                prompt=pack.prompt,
                add_special_tokens=pack.add_special_tokens,
                prefixes=CHOICE_PREFIXES,
            )  # scores: (4,)

            # For optional temperature fitting we need the raw (uncalibrated) scores and gold index
            gold = str(ex.get("answerKey", "")).strip().upper()
            gold_idx = _gold_to_index(gold)

            if args.fit_temperature and gold_idx is not None:
                fit_scores.append(scores.detach().float().cpu())
                fit_labels.append(gold_idx)

            # Apply current T (either user-provided or loaded)
            probs = torch.softmax(scores / float(T), dim=0)  # (4,)

            pred_idx = int(torch.argmax(probs).item())
            pred_choice = CHOICES[pred_idx]
            conf = float(probs[pred_idx].item())

            correct = int(pred_choice == gold) if gold_idx is not None else 0

            choice_scores = {lab: float(scores[i].item()) for i, lab in enumerate(CHOICES)}
            choice_probs = {lab: float(probs[i].item()) for i, lab in enumerate(CHOICES)}

            raw = None
            if args.dump_raw_generation:
                # debug only: see what the model actually generates
                raw = generate_one_letter(
                    model=model,
                    tok=tok,
                    device=device,
                    prompt=pack.prompt,
                    add_special_tokens=pack.add_special_tokens,
                    max_new_tokens=6,
                )

            rec = {
                "id": ex.get("id", None),
                "gold": gold,
                "pred": pred_choice,
                "confidence": conf,  # REAL: max calibrated prob
                "correct": correct,
                "choice_scores": choice_scores,  # log-likelihood scores (sum logp)
                "choice_variant_scores": variant_debug,
                "choice_prefixes": CHOICE_PREFIXES,
                "choice_probs": choice_probs,    # softmax(scores/T)
                "temperature_T": float(T),
                "raw": raw,
                "question": str(ex.get("question", "")),
                "choices": by_label,
                "prompt_preview": qblock[:240],
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            scored += 1

    print(f"Scored: {scored}")
    print(f"Wrote: {args.out}")

    # Fit temperature after the run (recommended on validation split)
    if args.fit_temperature:
        if len(fit_scores) < 10:
            raise SystemExit(
                f"Not enough examples to fit temperature (got {len(fit_scores)}). "
                "Increase --n or use the validation split."
            )

        S = torch.stack(fit_scores, dim=0)  # (N,4) CPU float32
        y = torch.tensor(fit_labels, dtype=torch.long)  # (N,)

        T_fit = fit_temperature(S, y)
        print(f"Fitted temperature T: {T_fit:.6f} (written for later use; this run's outputs used T={float(T):.6f})")

        ensure_out_dir(args.temperature_out)
        with open(args.temperature_out, "w", encoding="utf-8") as f:
            json.dump({"T": T_fit, "n_fit": int(S.shape[0])}, f, indent=2)
        print(f"Wrote: {args.temperature_out}")


if __name__ == "__main__":
    main()