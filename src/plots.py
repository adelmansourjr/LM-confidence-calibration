# src/plots.py
import argparse
import json
import os
import sys
from typing import Dict, Any, List, Tuple

import matplotlib
matplotlib.use("Agg")  # headless-safe (servers/CI)
import matplotlib.pyplot as plt
import numpy as np

# Allow "from metrics import ..." when running as: python src/plots.py
sys.path.insert(0, os.path.dirname(__file__))

from metrics import load_preds, accuracy  # noqa: E402


Row = Dict[str, Any]


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def clamp01(x: float) -> float:
    if x != x:  # NaN
        return 0.0
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return float(x)


def is_answered(row: Row) -> bool:
    # Convention: pred is None when parsing failed or abstained.
    return row.get("pred", None) is not None


def row_correct(row: Row) -> int:
    try:
        return 1 if int(row.get("correct", 0)) == 1 else 0
    except Exception:
        return 0


def row_confidence(row: Row) -> float:
    """
    Prefer true confidence derived from model probabilities (choice_probs),
    otherwise fall back to row["confidence"].

    Compatible with BOTH:
      - new run_eval.py: {"choice_probs": {"A":..., ...}, "confidence": max prob}
      - old run_eval.py: {"confidence": ...}
    """
    cp = row.get("choice_probs")
    if isinstance(cp, dict) and cp:
        vals: List[float] = []
        for v in cp.values():
            try:
                vals.append(float(v))
            except Exception:
                continue
        if vals:
            return clamp01(max(vals))

    try:
        return clamp01(float(row.get("confidence", 0.0)))
    except Exception:
        return 0.0


def extract_arrays(rows: List[Row], *, answered_only: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns (conf, corr). By default, only answered rows are used to avoid
    distorting calibration curves with parse-fail rows (pred=None).
    """
    use = [r for r in rows if is_answered(r)] if answered_only else rows
    conf = np.array([row_confidence(r) for r in use], dtype=np.float32)
    corr = np.array([row_correct(r) for r in use], dtype=np.float32)
    return conf, corr


def compute_brier(conf: np.ndarray, corr: np.ndarray) -> float:
    # Brier score for binary correctness vs confidence: mean((p - y)^2)
    if conf.size == 0:
        return 0.0
    return float(np.mean((conf - corr) ** 2))


def make_bins_equal_width(n_bins: int) -> np.ndarray:
    # edges length = n_bins+1, in [0,1]
    return np.linspace(0.0, 1.0, n_bins + 1, dtype=np.float32)


def make_bins_equal_mass(conf: np.ndarray, n_bins: int) -> np.ndarray:
    """
    Quantile bins (approximately equal counts per bin).

    Important: if many confidences are identical, quantiles can produce repeated
    edges -> zero-width bins. We handle that robustly:
      - if edges collapse too much, fall back to equal-width
      - otherwise enforce weakly-increasing edges and add tiny eps to ensure digitize stability
    """
    if conf.size == 0:
        return make_bins_equal_width(n_bins)

    qs = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(conf, qs).astype(np.float32)

    # Force bounds
    edges[0] = 0.0
    edges[-1] = 1.0

    # If too many duplicates, quantile binning isn't meaningful; fall back.
    if np.unique(edges).size < max(3, n_bins // 2):
        return make_bins_equal_width(n_bins)

    # Ensure monotonic + add tiny eps so repeated edges don't break binning
    eps = 1e-6
    for i in range(1, len(edges)):
        if edges[i] < edges[i - 1]:
            edges[i] = edges[i - 1]
        # If equal, nudge slightly (except last edge which must remain 1.0)
        if i < len(edges) - 1 and edges[i] == edges[i - 1]:
            edges[i] = min(1.0 - eps, edges[i] + eps)

    edges[0] = 0.0
    edges[-1] = 1.0
    return edges


def reliability_bins(
    conf: np.ndarray,
    corr: np.ndarray,
    n_bins: int = 10,
    method: str = "width",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns:
      edges:     (n_bins+1,)
      centers:   (n_bins,)
      bin_acc:   (n_bins,) NaN for empty
      bin_conf:  (n_bins,) NaN for empty
      bin_count: (n_bins,)
    """
    if n_bins <= 0:
        raise ValueError("n_bins must be > 0")
    if method not in ("width", "mass"):
        raise ValueError("method must be one of: width, mass")

    edges = make_bins_equal_width(n_bins) if method == "width" else make_bins_equal_mass(conf, n_bins)

    # bin centers (useful for plotting)
    centers = (edges[:-1] + edges[1:]) / 2.0

    # Assign bins. right=True so conf==1.0 lands in last bin.
    bin_ids = np.digitize(conf, edges, right=True) - 1
    bin_ids = np.clip(bin_ids, 0, n_bins - 1)

    bin_acc = np.full((n_bins,), np.nan, dtype=np.float32)
    bin_conf = np.full((n_bins,), np.nan, dtype=np.float32)
    bin_count = np.zeros((n_bins,), dtype=np.int32)

    for i in range(n_bins):
        mask = bin_ids == i
        c = int(np.sum(mask))
        bin_count[i] = c
        if c == 0:
            continue
        bin_acc[i] = float(np.mean(corr[mask]))
        bin_conf[i] = float(np.mean(conf[mask]))

    return edges, centers, bin_acc, bin_conf, bin_count


def compute_ece_from_bins(bin_acc: np.ndarray, bin_conf: np.ndarray, bin_count: np.ndarray) -> float:
    n = float(np.sum(bin_count))
    if n <= 0:
        return 0.0

    ece = 0.0
    for a, p, c in zip(bin_acc, bin_conf, bin_count):
        if c <= 0:
            continue
        if np.isnan(a) or np.isnan(p):
            continue
        ece += (float(c) / n) * abs(float(a) - float(p))
    return float(ece)


def risk_coverage_curve(conf: np.ndarray, corr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Sort by confidence descending, then compute accuracy on the top-k subset as k grows.
    Returns:
      coverage:   (n,) fraction answered
      acc_prefix: (n,) accuracy among answered
    """
    if conf.size == 0:
        return np.array([], dtype=np.float32), np.array([], dtype=np.float32)

    order = np.argsort(-conf)  # descending by confidence
    corr_s = corr[order]

    cumsum = np.cumsum(corr_s)
    ks = np.arange(1, corr_s.size + 1, dtype=np.float32)

    coverage = ks / float(corr_s.size)
    acc_prefix = cumsum / ks
    return coverage.astype(np.float32), acc_prefix.astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default="results/preds.jsonl")
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--bins", type=int, default=10)
    ap.add_argument(
        "--binning",
        default="width",
        choices=["width", "mass"],
        help="Reliability/ECE binning: equal-width or equal-mass (quantile).",
    )
    ap.add_argument("--title", default=None, help="Optional title prefix for plots.")
    ap.add_argument(
        "--include_unanswered",
        action="store_true",
        help="Include pred=None rows in calibration arrays (NOT recommended).",
    )
    args = ap.parse_args()

    ensure_dir(args.out_dir)

    if not os.path.exists(args.preds):
        raise SystemExit(f"Predictions file not found: {args.preds}")

    rows = load_preds(args.preds)
    if not rows:
        raise SystemExit(
            f"No rows found in {args.preds}. "
            "Run eval first and make sure it completes without crashing."
        )

    # High-level metrics
    base_acc_all = accuracy(rows)  # keeps compatibility with your metrics.py
    answered_rows = [r for r in rows if is_answered(r)]
    cov = float(len(answered_rows) / len(rows)) if len(rows) else 0.0
    acc_answered = float(np.mean([row_correct(r) for r in answered_rows])) if answered_rows else 0.0

    # Calibration arrays (answered-only by default)
    conf, corr = extract_arrays(rows, answered_only=(not args.include_unanswered))

    edges, centers, bin_acc, bin_conf, bin_count = reliability_bins(
        conf=conf, corr=corr, n_bins=args.bins, method=args.binning
    )
    ece = compute_ece_from_bins(bin_acc, bin_conf, bin_count)
    brier = compute_brier(conf, corr)

    print(f"Accuracy (all rows): {base_acc_all:.4f}")
    print(f"Coverage (pred != None): {cov:.4f}")
    print(f"Accuracy (answered only): {acc_answered:.4f}")
    print(f"ECE ({args.binning}, bins={args.bins}): {ece:.4f}")
    print(f"Brier (answered only): {brier:.4f}")

    title_prefix = (args.title + " — ") if args.title else ""

    # -------------------
    # Risk–coverage curve
    # -------------------
    cov_curve, acc_prefix = risk_coverage_curve(conf, corr)

    plt.figure()
    if cov_curve.size > 0:
        plt.plot(cov_curve, acc_prefix)
    plt.xlabel("Coverage (fraction of answered subset)")
    plt.ylabel("Accuracy on top-k (answered subset)")
    plt.title(f"{title_prefix}Risk–coverage curve")
    plt.ylim(0.0, 1.0)
    plt.xlim(0.0, 1.0)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    rc_path = os.path.join(args.out_dir, "risk_coverage.png")
    plt.savefig(rc_path, dpi=160)
    plt.close()
    print(f"Wrote {rc_path}")

    # -------------------
    # Reliability diagram
    # -------------------
    mask = ~np.isnan(bin_acc) & ~np.isnan(bin_conf) & (bin_count > 0)
    xs = bin_conf[mask]
    ys = bin_acc[mask]
    cs = bin_count[mask]

    plt.figure()
    plt.plot([0, 1], [0, 1])  # perfect calibration

    if xs.size > 0:
        # size ~ sqrt(count) to avoid huge bubbles
        sizes = np.sqrt(cs.astype(np.float32))
        sizes = 30.0 * (sizes / float(np.max(sizes)))
        plt.scatter(xs, ys, s=sizes)

        # label counts
        for x, y, c in zip(xs, ys, cs):
            plt.text(float(x), float(y), str(int(c)), fontsize=8)

    plt.xlabel("Average confidence in bin")
    plt.ylabel("Accuracy in bin")
    plt.title(f"{title_prefix}Reliability (ECE={ece:.3f}, Brier={brier:.3f})")
    plt.ylim(0.0, 1.0)
    plt.xlim(0.0, 1.0)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    rel_path = os.path.join(args.out_dir, "reliability.png")
    plt.savefig(rel_path, dpi=160)
    plt.close()
    print(f"Wrote {rel_path}")

    # -------------------
    # Confidence histogram
    # -------------------
    plt.figure()
    plt.hist(conf, bins=20)
    plt.xlabel("Confidence")
    plt.ylabel("Count")
    plt.title(f"{title_prefix}Confidence histogram")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    hist_path = os.path.join(args.out_dir, "confidence_hist.png")
    plt.savefig(hist_path, dpi=160)
    plt.close()
    print(f"Wrote {hist_path}")

    # -------------------
    # Save a summary
    # -------------------
    summary: Dict[str, Any] = {
        "preds_file": args.preds,
        "n_total": int(len(rows)),
        "n_answered": int(len(answered_rows)),
        "coverage": float(cov),
        "accuracy_all": float(base_acc_all),
        "accuracy_answered": float(acc_answered),
        "ece": float(ece),
        "brier": float(brier),
        "bins": int(args.bins),
        "binning": args.binning,
        "include_unanswered": bool(args.include_unanswered),
        "outputs": {
            "risk_coverage_png": rc_path,
            "reliability_png": rel_path,
            "confidence_hist_png": hist_path,
        },
        "notes": {
            "confidence_source": "max(choice_probs) if present, else row['confidence']",
            "ece_definition": "sum_k (n_k/N) * |acc_k - conf_k| over bins",
            "calibration_subset": "answered-only unless --include_unanswered is set",
        },
    }

    summary_path = os.path.join(args.out_dir, "summary_plots.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()