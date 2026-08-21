"""
Weak labels from typology rules.

No ground truth is used anywhere in the pipeline. What we do have is domain
knowledge -- an FIU typology note describes what layering looks like -- and
that is enough to write a rule that is very precise and very incomplete.

The rule below flags roughly a third to a half of the planted mules and almost
nothing else. On its own that is a mediocre detector. Its job is to seed the
PU objective in models.py, which then generalises past it using the graph.

Thresholds are percentiles *within each bank*, deliberately: a bank can compute
them on its own book without knowing anything about the others, which is what
makes the federated setup work.
"""

import numpy as np
import pandas as pd

# rule parameters. these are the only hand-set numbers in the system and each
# one maps to something an investigator would say out loud.
FT_PERCENTILE = 0.98      # throughput in the top 2% of the bank's book
MIN_BALANCE = 0.75        # money out closely matches money in, same window
MIN_FAST_OUT = 2          # at least two forwards inside an hour of a credit
CLEAN_FT_PERCENTILE = 0.60
CLEAN_MAX_FAST = 0


def seeds(feats, banks):
    """
    Returns (positive_mask, reliable_negative_mask).

    Positives: conduit-shaped accounts. Reliable negatives: accounts nowhere
    near the pattern, used to stop the PU risk estimator drifting.
    """
    f = feats
    pos = np.zeros(len(f), dtype=bool)
    neg = np.zeros(len(f), dtype=bool)

    not_merchant = f.is_merchant.values == 0
    bal = f.ft_balance_at_max.values
    fast = f.n_fast_out_1h.values
    ft = f.ft_total.values

    for b in pd.unique(banks):
        m = banks == b
        if m.sum() < 50:
            continue
        hi = np.quantile(ft[m], FT_PERCENTILE)
        lo = np.quantile(ft[m], CLEAN_FT_PERCENTILE)

        pos |= m & not_merchant & (ft > hi) & (bal > MIN_BALANCE) & (fast >= MIN_FAST_OUT)
        neg |= m & (ft <= lo) & (fast <= CLEAN_MAX_FAST)

    return pos, neg


def describe(feats, pos, neg):
    return {
        "n_seed_positive": int(pos.sum()),
        "n_reliable_negative": int(neg.sum()),
        "n_unlabelled": int(len(feats) - pos.sum() - neg.sum()),
        "seed_rate": float(pos.mean()),
    }


def estimate_prior(pos, assumed_rule_recall=0.45):
    """
    The PU objective needs a class prior. We cannot measure it without labels,
    so we back it out of the rule: if the rule catches roughly this share of
    real mules, the prior is seed_rate / recall. `assumed_rule_recall` is the
    one number an analyst has to supply, and run_pipeline.py sweeps it so the
    sensitivity is on record.
    """
    return float(np.clip(pos.mean() / max(assumed_rule_recall, 1e-6), 1e-4, 0.5))
