# src/metrics.py
import json
from typing import Any, Dict, List, Tuple, Optional

import numpy as np

Row = Dict[str, Any]
CHOICES = ("A", "B", "C", "D")


# -------------------------
# IO
# -------------------------

def load_preds(path: str, *, strict: bool = True) -> List[Row]:
    """
    Load JSONL predictions file.

    strict=True: raises with a helpful error if any line is malformed JSON.
    strict=False: skips malformed lines.
    """
    rows: List[Row] = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    rows.append(obj)
                else:
                    if strict:
                        raise ValueError(f"Non-object JSON on line {i} in {path}: {type(obj)}")
            except json.JSONDecodeError as e:
                msg = f"Malformed JSON on line {i} in {path}: {e}"
                if strict:
                    raise ValueError(msg) from e
                continue
    return rows


# -------------------------
# Primitive getters
# -------------------------

def _clamp01(x: float) -> float:
    if x != x:  # NaN
        return 0.0
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return float(x)


def get_pred(row: Row) -> Optional[str]:
    p = row.get("pred", None)
    if p is None:
        return None
    p = str(p).strip().upper()
    return p if p in CHOICES else None


def get_gold(row: Row) -> Optional[str]:
    g = row.get("gold", None)
    if g is None:
        return None
    g = str(g).strip().upper()
    return g if g in CHOICES else None


def get_correct(row: Row) -> int:
    """
    Prefer the stored 'correct' field; fall back to pred==gold if present.
    """
    if "correct" in row:
        try:
            return 1 if int(row.get("correct", 0)) == 1 else 0
        except Exception:
            return 0

    p = get_pred(row)
    g = get_gold(row)
    if p is None or g is None:
        return 0
    return 1 if p == g else 0


def _choice_probs_map(row: Row) -> Optional[Dict[str, float]]:
    """
    Returns a normalized mapping from label -> prob if choice_probs exists and is parseable.
    Keys may be lowercase; values may be strings.
    """
    cp = row.get("choice_probs")
    if not isinstance(cp, dict) or not cp:
        return None

    out: Dict[str, float] = {}
    for k, v in cp.items():
        kk = str(k).strip().upper()
        if kk not in CHOICES:
            continue
        try:
            out[kk] = float(v)
        except Exception:
            continue

    if not out:
        return None
    # We do NOT force-sum-to-1 here (softmax already should).
    # But we do clamp each to [0,1] for safety.
    for k in list(out.keys()):
        out[k] = _clamp01(out[k])
    return out


def get_confidence(row: Row) -> float:
    """
    Canonical confidence getter.

    Priority:
      1) If choice_probs exists AND pred exists:
           confidence = choice_probs[pred] if available,
           else confidence = max(choice_probs.values()).
      2) Else fall back to legacy row["confidence"].

    This makes calibration metrics actually correspond to the probability
    assigned to the chosen answer (the right notion for selective prediction).
    """
    cp = _choice_probs_map(row)
    if cp is not None:
        p = get_pred(row)
        if p is not None and p in cp:
            return _clamp01(cp[p])
        return _clamp01(max(cp.values()))

    try:
        return _clamp01(float(row.get("confidence", 0.0)))
    except Exception:
        return 0.0


def filter_answered(rows: List[Row]) -> List[Row]:
    """
    Keep only rows where a prediction exists (pred in A/B/C/D).
    """
    return [r for r in rows if get_pred(r) is not None]


# -------------------------
# Core metrics
# -------------------------

def accuracy(rows: List[Row], *, answered_only: bool = False) -> float:
    if not rows:
        return 0.0
    use = filter_answered(rows) if answered_only else rows
    if not use:
        return 0.0
    y = np.array([get_correct(r) for r in use], dtype=np.float32)
    return float(np.mean(y))


def coverage(rows: List[Row]) -> float:
    if not rows:
        return 0.0
    return float(len(filter_answered(rows)) / len(rows))


def brier_score(rows: List[Row], *, answered_only: bool = True) -> float:
    """
    Brier score for binary correctness vs confidence: mean((p - y)^2).
    """
    if not rows:
        return 0.0
    use = filter_answered(rows) if answered_only else rows
    if not use:
        return 0.0
    p = np.array([get_confidence(r) for r in use], dtype=np.float32)
    y = np.array([get_correct(r) for r in use], dtype=np.float32)
    return float(np.mean((p - y) ** 2))


def selective_accuracy_at_threshold(rows: List[Row], threshold: float) -> Tuple[float, float]:
    """
    Abstain unless confidence >= threshold.
    Returns: (coverage_over_all, accuracy_on_answered_subset)
    """
    if not rows:
        return 0.0, 0.0

    answered = [
        r for r in rows
        if (get_pred(r) is not None and get_confidence(r) >= threshold)
    ]
    cov = float(len(answered) / len(rows))
    if not answered:
        return cov, 0.0
    acc = float(np.mean([get_correct(r) for r in answered]))
    return cov, acc


def risk_coverage(
    rows: List[Row],
    *,
    answered_only: bool = True,
    coverage_base: str = "all",  # "all" or "answered"
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Risk–coverage curve:
    sort by confidence desc, compute prefix accuracy.

    coverage_base:
      - "all": x-axis is fraction of ALL examples (recommended)
      - "answered": x-axis is fraction of answered subset (legacy)
    """
    if not rows:
        return np.array([], dtype=np.float32), np.array([], dtype=np.float32)

    use = filter_answered(rows) if answered_only else rows
    if not use:
        return np.array([], dtype=np.float32), np.array([], dtype=np.float32)

    use_sorted = sorted(use, key=get_confidence, reverse=True)

    y = np.array([get_correct(r) for r in use_sorted], dtype=np.float32)
    cumsum = np.cumsum(y)
    k = np.arange(1, len(y) + 1, dtype=np.float32)
    acc_prefix = cumsum / k

    if coverage_base not in ("all", "answered"):
        raise ValueError('coverage_base must be "all" or "answered"')

    denom = float(len(rows)) if coverage_base == "all" else float(len(use_sorted))
    coverage_arr = k / denom

    return coverage_arr.astype(np.float32), acc_prefix.astype(np.float32)


# -------------------------
# Calibration (ECE + bins)
# -------------------------

def reliability_bins(
    rows: List[Row],
    n_bins: int = 10,
    *,
    answered_only: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Equal-width reliability bins in [0,1].

    Returns:
      edges:     (n_bins+1,)
      bin_acc:   (n_bins,) NaN if empty
      bin_conf:  (n_bins,) NaN if empty
      bin_count: (n_bins,)
    """
    if n_bins <= 0:
        raise ValueError("n_bins must be > 0")

    edges = np.linspace(0.0, 1.0, n_bins + 1, dtype=np.float32)

    use = filter_answered(rows) if answered_only else rows
    if not use:
        return (
            edges,
            np.full(n_bins, np.nan, dtype=np.float32),
            np.full(n_bins, np.nan, dtype=np.float32),
            np.zeros(n_bins, dtype=np.int32),
        )

    conf = np.array([get_confidence(r) for r in use], dtype=np.float32)
    corr = np.array([get_correct(r) for r in use], dtype=np.float32)

    # conf==1.0 -> last bin
    bin_ids = np.digitize(conf, edges, right=True) - 1
    bin_ids = np.clip(bin_ids, 0, n_bins - 1)

    bin_acc = np.full(n_bins, np.nan, dtype=np.float32)
    bin_conf = np.full(n_bins, np.nan, dtype=np.float32)
    bin_count = np.zeros(n_bins, dtype=np.int32)

    for i in range(n_bins):
        mask = bin_ids == i
        c = int(np.sum(mask))
        bin_count[i] = c
        if c > 0:
            bin_acc[i] = float(np.mean(corr[mask]))
            bin_conf[i] = float(np.mean(conf[mask]))

    return edges, bin_acc, bin_conf, bin_count


def ece(rows: List[Row], n_bins: int = 10, *, answered_only: bool = True) -> float:
    """
    Expected Calibration Error:
      sum_k (n_k/N) * |acc_k - conf_k|
    """
    edges, bin_acc, bin_conf, bin_count = reliability_bins(
        rows, n_bins=n_bins, answered_only=answered_only
    )
    _ = edges  # unused but kept for API symmetry / debugging

    N = float(np.sum(bin_count))
    if N <= 0:
        return 0.0

    out = 0.0
    for a, p, c in zip(bin_acc, bin_conf, bin_count):
        if c <= 0:
            continue
        if np.isnan(a) or np.isnan(p):
            continue
        out += (float(c) / N) * abs(float(a) - float(p))
    return float(out)