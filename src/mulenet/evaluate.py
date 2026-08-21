"""
Metrics.

Accuracy is banned in this file on purpose. With roughly one mule in a hundred
accounts, a model that says "everyone is clean" scores 99% and catches nothing.
Everything below is either threshold-free or pinned to an operating point a
review team could actually staff.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


def recall_at_fpr(y, s, target_fpr):
    fpr, tpr, _ = roc_curve(y, s)
    i = np.searchsorted(fpr, target_fpr, side="right") - 1
    return float(tpr[max(i, 0)])


def precision_at_k(y, s, k):
    idx = np.argsort(-np.asarray(s))[:k]
    return float(np.mean(np.asarray(y)[idx]))


def best_f1(y, s):
    p, r, t = precision_recall_curve(y, s)
    f = 2 * p * r / np.clip(p + r, 1e-9, None)
    i = int(np.nanargmax(f))
    return float(f[i]), float(t[min(i, len(t) - 1)])


def summarise(y, s, budget=0.05, label=""):
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    k = max(1, int(len(y) * budget))
    f1, thr = best_f1(y, s)

    return {
        "model": label,
        "n": len(y),
        "positives": int(y.sum()),
        "pr_auc": float(average_precision_score(y, s)),
        "roc_auc": float(roc_auc_score(y, s)),
        "recall@1%fpr": recall_at_fpr(y, s, 0.01),
        "recall@5%fpr": recall_at_fpr(y, s, 0.05),
        f"precision@{budget:.0%}": precision_at_k(y, s, k),
        f"recall@{budget:.0%}": float(np.asarray(y)[np.argsort(-s)[:k]].sum() / max(y.sum(), 1)),
        "best_f1": f1,
        "f1@best_thr": float(f1_score(y, (s >= thr).astype(int), zero_division=0)),
    }


def ring_recall(scores, acc, budget=0.05):
    """
    Account-level recall undersells a detector that catches two members of every
    ring. What matters operationally is whether the ring surfaces at all.
    """
    k = max(1, int(len(scores) * budget))
    flagged = set(scores.sort_values("risk", ascending=False).head(k).index)

    rings = acc[acc.ring_id >= 0]
    if rings.empty:
        return {"rings": 0, "rings_hit": 0, "ring_recall": 0.0, "mean_ring_coverage": 0.0}

    hit, cov = 0, []
    for rid, grp in rings.groupby("ring_id"):
        members = set(grp.account_id)
        c = len(members & flagged) / len(members)
        cov.append(c)
        hit += int(c > 0)

    n = rings.ring_id.nunique()
    return {
        "rings": int(n),
        "rings_hit": int(hit),
        "ring_recall": hit / n,
        "mean_ring_coverage": float(np.mean(cov)),
    }


def comparison_table(rows):
    df = pd.DataFrame(rows)
    cols = [c for c in df.columns if c != "model"]
    return df[["model"] + cols].round(4)
