# src/play.py
import argparse
import json
import os
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


# -------------------------
# Utilities (device, dtype)
# -------------------------

def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def pick_dtype(device: str) -> Optional[torch.dtype]:
    if device == "mps":
        return torch.float16
    if device == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return None  # CPU: float32 default


def load_temperature(path: Optional[str], fallback: float) -> float:
    if not path:
        return float(fallback)
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    T = float(obj.get("T", fallback))
    if T <= 0:
        raise ValueError(f"Temperature T must be > 0 (got {T})")
    return T


# -------------------------
# Prompt building (chat template aware)
# -------------------------

SYSTEM_RULES_MC = (
    "You answer multiple-choice questions.\n"
    "Answer with a single label only.\n"
    "No extra text."
)

SYSTEM_RULES_CHAT = (
    "You are a helpful assistant. Be direct and honest. "
    "If you are unsure, say so and explain what you would need to be sure."
)

CHOICE_PREFIXES = ["", " ", "\n"]


@dataclass
class PromptPack:
    prompt: str
    add_special_tokens: bool


def build_prompt(tok: AutoTokenizer, messages: List[Dict[str, str]]) -> PromptPack:
    """
    Use tokenizer chat template if present. If we use the chat template string,
    we DO NOT add special tokens again when tokenizing (template already includes them).
    """
    if hasattr(tok, "apply_chat_template"):
        try:
            s = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            return PromptPack(prompt=s, add_special_tokens=False)
        except Exception:
            pass

    # Fallback: plain concatenation (works but less ideal for instruct models)
    text = ""
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        text += f"{role.upper()}:\n{content}\n\n"
    text += "ASSISTANT:\n"
    return PromptPack(prompt=text, add_special_tokens=True)


# -------------------------
# Multiple-choice scoring (teacher forcing)
# -------------------------

@torch.inference_mode()
def score_choice_continuations(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    device: str,
    prompt: str,
    add_special_tokens: bool,
    continuations: List[str],
) -> torch.Tensor:
    """
    Teacher-forced log-likelihood for each continuation string in `continuations`.
    Returns scores (B,) where each entry is sum log p(continuation_tokens | prompt).

    Vectorized and padding-safe.
    """
    enc_prompt = tok(prompt, return_tensors="pt", add_special_tokens=add_special_tokens)
    prompt_len = int(enc_prompt["input_ids"].shape[1])

    texts = [prompt + c for c in continuations]
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=add_special_tokens)

    input_ids = enc["input_ids"].to(device)
    attn = enc["attention_mask"].to(device)

    out = model(input_ids=input_ids, attention_mask=attn)
    logits = out.logits  # (B, L, V)

    # log p(x_t | x_<t) aligns with logits[:, t-1, :]
    log_probs_next = torch.log_softmax(logits[:, :-1, :].float(), dim=-1)  # (B, L-1, V)
    targets = input_ids[:, 1:]  # (B, L-1)
    token_logp = log_probs_next.gather(-1, targets.unsqueeze(-1)).squeeze(-1)  # (B, L-1)

    # Mask: ignore padding + ignore prompt tokens (score only continuation)
    attn_targets = attn[:, 1:].bool()
    pos = torch.arange(token_logp.shape[1], device=device).unsqueeze(0)  # (1, L-1)
    cont_mask = pos >= (prompt_len - 1)

    mask = (attn_targets & cont_mask).float()
    scores = (token_logp * mask).sum(dim=1)  # (B,)
    return scores


@torch.inference_mode()
def score_labels_with_prefix_variants(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    device: str,
    prompt: str,
    add_special_tokens: bool,
    labels: List[str],
    prefixes: List[str] = CHOICE_PREFIXES,
) -> Tuple[torch.Tensor, Dict[str, Dict[str, float]]]:
    """
    Score each label by log-summing probability mass over multiple variants,
    e.g. "A", " A", "\\nA".

    Returns:
      label_scores: (K,) log-mass per label
      debug: debug[label][variant] = variant_score
    """
    all_vars: List[str] = []
    var_label_idx: List[int] = []
    for li, lab in enumerate(labels):
        for p in prefixes:
            all_vars.append(p + lab)
            var_label_idx.append(li)

    var_scores = score_choice_continuations(
        model=model,
        tok=tok,
        device=device,
        prompt=prompt,
        add_special_tokens=add_special_tokens,
        continuations=all_vars,
    )

    K = len(labels)
    label_scores = torch.full((K,), -1e9, device=var_scores.device, dtype=var_scores.dtype)
    debug: Dict[str, Dict[str, float]] = {lab: {} for lab in labels}

    for li, lab in enumerate(labels):
        idx = [k for k, v in enumerate(var_label_idx) if v == li]
        s = var_scores[idx]
        label_scores[li] = torch.logsumexp(s.float(), dim=0)
        for k in idx:
            debug[lab][all_vars[k]] = float(var_scores[k].item())

    return label_scores, debug


# -------------------------
# Chat generation + uncertainty proxies
# -------------------------

@torch.inference_mode()
def generate_chat(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    device: str,
    prompt: str,
    add_special_tokens: bool,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> Tuple[str, Dict[str, float]]:
    """
    Generates a chat continuation, plus *uncertainty proxies* (NOT calibrated correctness):
      - mean_token_logprob
      - mean_token_entropy
    """
    enc = tok(prompt, return_tensors="pt", add_special_tokens=add_special_tokens)
    input_ids = enc["input_ids"].to(device)
    attn = enc.get("attention_mask")
    if attn is not None:
        attn = attn.to(device)

    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        pad_token_id=tok.eos_token_id,
        eos_token_id=tok.eos_token_id,
    )
    if temperature and temperature > 0:
        gen_kwargs.update(do_sample=True, temperature=float(temperature), top_p=float(top_p))
    else:
        gen_kwargs.update(do_sample=False)

    out = model.generate(input_ids=input_ids, attention_mask=attn, **gen_kwargs)
    new_tokens = out[0, input_ids.shape[1]:]
    text = tok.decode(new_tokens, skip_special_tokens=True).strip()

    # Uncertainty proxies: run teacher-forced scoring on the generated tokens
    # to compute mean logprob and mean entropy.
    # This is *not* a calibrated probability-of-being-correct.
    if new_tokens.numel() == 0:
        return text, {"mean_token_logprob": 0.0, "mean_token_entropy": 0.0}

    full_ids = out[:, :]  # (1, L_total)
    full_attn = torch.ones_like(full_ids, device=device)

    logits = model(input_ids=full_ids, attention_mask=full_attn).logits  # (1, L, V)
    log_probs_next = torch.log_softmax(logits[:, :-1, :].float(), dim=-1)  # (1, L-1, V)

    # Positions for generated tokens correspond to target indices:
    # target at time t is token full_ids[:, t], scored by log_probs_next[:, t-1]
    gen_start = input_ids.shape[1]
    targets = full_ids[:, 1:]  # (1, L-1)
    token_logp = log_probs_next.gather(-1, targets.unsqueeze(-1)).squeeze(-1)  # (1, L-1)

    gen_logp = token_logp[0, gen_start-1:]  # align with generated targets
    mean_logp = float(gen_logp.mean().item())

    # Entropy per step (on next-token distribution)
    probs_next = torch.softmax(logits[:, :-1, :].float(), dim=-1)
    ent = -(probs_next * torch.log(probs_next + 1e-12)).sum(dim=-1)  # (1, L-1)
    gen_ent = ent[0, gen_start-1:]
    mean_ent = float(gen_ent.mean().item())

    return text, {"mean_token_logprob": mean_logp, "mean_token_entropy": mean_ent}


# -------------------------
# Interactive loops
# -------------------------

def mc_loop(model, tok, device, T: float, abstain_below: float) -> None:
    print("\n=== Multiple-Choice Playground ===")
    print("Paste a question. End with an empty line.\n")

    while True:
        print("\nEnter QUESTION (blank line to finish; type /exit to quit):")
        q_lines = []
        while True:
            line = input()
            if line.strip() == "/exit":
                return
            if line.strip() == "":
                break
            q_lines.append(line)
        question = "\n".join(q_lines).strip()
        if not question:
            continue

        print("\nNow enter choices like: A=..., B=..., etc. One per line. Blank line to finish.")
        choices: Dict[str, str] = {}
        while True:
            line = input().strip()
            if line == "":
                break
            if "=" not in line:
                print("  (use format LABEL=Text)")
                continue
            lab, txt = line.split("=", 1)
            lab = lab.strip()
            txt = txt.strip()
            if not lab or not txt:
                continue
            choices[lab] = txt

        labels = list(choices.keys())
        if len(labels) < 2:
            print("Need at least 2 choices.")
            continue

        # Build question block
        qblock = question + "\n\n" + "\n".join([f"{lab}. {choices[lab]}" for lab in labels])

        messages = [
            {"role": "system", "content": SYSTEM_RULES_MC},
            {"role": "user", "content": f"Question:\n{qblock}\n\nAnswer with one label only:\n"},
        ]
        pack = build_prompt(tok, messages)

        scores, debug = score_labels_with_prefix_variants(
            model=model,
            tok=tok,
            device=device,
            prompt=pack.prompt,
            add_special_tokens=pack.add_special_tokens,
            labels=labels,
            prefixes=CHOICE_PREFIXES,
        )

        probs = torch.softmax(scores / float(T), dim=0)
        pred_idx = int(torch.argmax(probs).item())
        pred_label = labels[pred_idx]
        pred_conf = float(probs[pred_idx].item())

        print("\n--- Result ---")
        print(f"Temperature T: {T:.6f}")
        if pred_conf < abstain_below:
            print(f"ABSTAIN (top prob {pred_conf:.3f} < threshold {abstain_below:.3f})")
        else:
            print(f"Prediction: {pred_label}")
        print(f"Confidence (calibrated prob of chosen label): {pred_conf:.4f}\n")

        # Print per-choice table
        order = np.argsort(-probs.detach().cpu().numpy())
        print("Label | Prob     | Score(log-mass)")
        print("------+----------+----------------")
        for i in order:
            lab = labels[int(i)]
            print(f"{lab:<5} | {float(probs[i]):.6f} | {float(scores[i]):.4f}")

        # Optional: show variant scores
        print("\n(Variant scores used for robustness)")
        for lab in labels:
            vs = debug.get(lab, {})
            if not vs:
                continue
            best = sorted(vs.items(), key=lambda kv: kv[1], reverse=True)[:3]
            best_str = ", ".join([f"{k!r}:{v:.2f}" for k, v in best])
            print(f"  {lab}: {best_str}")


def chat_loop(model, tok, device, max_new_tokens: int, temperature: float, top_p: float, show_uncertainty: bool) -> None:
    print("\n=== Chat Playground ===")
    print("Type /exit to quit, /reset to clear context.\n")

    messages: List[Dict[str, str]] = [{"role": "system", "content": SYSTEM_RULES_CHAT}]

    while True:
        user = input("\nYou: ").strip()
        if user == "/exit":
            return
        if user == "/reset":
            messages = [{"role": "system", "content": SYSTEM_RULES_CHAT}]
            print("(context reset)")
            continue
        if not user:
            continue

        messages.append({"role": "user", "content": user})
        pack = build_prompt(tok, messages)

        ans, stats = generate_chat(
            model=model,
            tok=tok,
            device=device,
            prompt=pack.prompt,
            add_special_tokens=pack.add_special_tokens,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )

        messages.append({"role": "assistant", "content": ans})
        print(f"\nAssistant: {ans}")

        if show_uncertainty:
            # Important: these are proxies, not calibrated correctness probabilities.
            print("\n[debug]")
            print(f"  mean_token_logprob: {stats['mean_token_logprob']:.4f}  (higher is more confident-like)")
            print(f"  mean_token_entropy: {stats['mean_token_entropy']:.4f}  (lower is more confident-like)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--mode", choices=["mc", "chat"], default="mc")

    # Calibration for MC mode
    ap.add_argument("--temperature_file", default=None, help='JSON file like {"T": 1.965086}')
    ap.add_argument("--calib_T", type=float, default=1.0)
    ap.add_argument("--abstain_below", type=float, default=0.0, help="If top prob < this, print ABSTAIN.")

    # Chat generation
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--gen_temperature", type=float, default=0.7)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--show_uncertainty", action="store_true")

    args = ap.parse_args()

    device = pick_device()
    dtype = pick_dtype(device)

    print(f"Device: {device}")
    if dtype is not None:
        print(f"dtype:  {dtype}")

    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token = tok.eos_token

    # Load model with dtype compatibility across transformers versions
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype)

    model.to(device)
    model.eval()

    # Calibration temperature (MC only)
    T = load_temperature(args.temperature_file, args.calib_T)

    if args.mode == "mc":
        mc_loop(model, tok, device, T=T, abstain_below=float(args.abstain_below))
    else:
        chat_loop(
            model,
            tok,
            device,
            max_new_tokens=int(args.max_new_tokens),
            temperature=float(args.gen_temperature),
            top_p=float(args.top_p),
            show_uncertainty=bool(args.show_uncertainty),
        )


if __name__ == "__main__":
    main()