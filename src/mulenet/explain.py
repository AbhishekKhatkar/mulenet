"""
Why did this account get flagged.

Two kinds of evidence get pulled out:
  - feature level, which features sit furthest from the population using a
    robust z score (median / IQR, because these distributions are nowhere near
    normal and a mean-based z would be dragged around by the tail)
  - structural, what the account's immediate neighbourhood looks like and how
    much of it is also flagged

Kept separate from report.py so the wording can change without touching the
logic that decides what the evidence actually is.
"""

import numpy as np
import pandas as pd

# features where a *low* value is the suspicious direction
LOWER_IS_WORSE = {"hold_median", "hold_min", "hold_p10", "account_age_days",
                  "age_at_first_txn_days", "kyc_score", "active_days", "span_days"}

IGNORE = {"is_merchant"}


def robust_stats(feats):
    num = feats.select_dtypes(include=[np.number])
    med = num.median()
    iqr = (num.quantile(0.75) - num.quantile(0.25)).replace(0, np.nan)
    return med, iqr.fillna(num.std().replace(0, 1))


def feature_drivers(feats, account, med, iqr, top=6):
    row = feats.loc[account].select_dtypes(include=[np.number]) if hasattr(
        feats.loc[account], "select_dtypes"
    ) else feats.loc[account][med.index]

    z = (row - med) / iqr
    z = z.drop(labels=[c for c in IGNORE if c in z.index], errors="ignore")

    signed = z.copy()
    for c in signed.index:
        if c in LOWER_IS_WORSE:
            signed[c] = -signed[c]

    drivers = signed.sort_values(ascending=False).head(top)
    return [
        {
            "feature": c,
            "value": float(row[c]),
            "population_median": float(med[c]),
            "z": float(signed[c]),
        }
        for c in drivers.index
        if np.isfinite(signed[c]) and signed[c] > 0.5
    ]


def structural_evidence(account, g, scores, assign, alert_ids):
    ids = list(g.node_ids)
    pos = {a: i for i, a in enumerate(ids)}
    i = pos.get(account)
    if i is None:
        return {}

    src, dst = g.edge_index.numpy()
    out_n = [ids[d] for s, d in zip(src, dst) if s == i]
    in_n = [ids[s] for s, d in zip(src, dst) if d == i]
    nbrs = set(out_n) | set(in_n)

    flagged_nbrs = sorted(nbrs & set(alert_ids))
    banks = {str(g.bank_of[pos[n]]) for n in nbrs if n in pos}
    own_bank = str(g.bank_of[i])

    cluster = None
    if assign is not None and len(assign) and account in assign.index:
        cluster = int(assign.loc[account, "cluster"])

    return {
        "n_in_neighbours": len(set(in_n)),
        "n_out_neighbours": len(set(out_n)),
        "flagged_neighbours": flagged_nbrs,
        "flagged_neighbour_share": len(flagged_nbrs) / max(len(nbrs), 1),
        "counterparty_banks": sorted(banks),
        "cross_bank": sorted(banks - {own_bank}),
        "cluster": cluster,
    }


def build_case(account, feats, g, scores, assign, alert_ids, med, iqr):
    s = scores.loc[account]
    return {
        "account_id": account,
        "bank": str(s.bank),
        "risk": float(s.risk),
        "head_prob": float(s.head_prob),
        "recon_err": float(s.recon_err),
        "iso_score": float(s.iso_score),
        "drivers": feature_drivers(feats, account, med, iqr),
        "structure": structural_evidence(account, g, scores, assign, alert_ids),
    }
