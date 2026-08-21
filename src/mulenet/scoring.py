"""
Turning model output into a queue an analyst can work.

Three signals go in:
  - the PU head, which is the model's own belief that an account is a conduit
  - feature reconstruction error, which catches accounts the model cannot
    explain at all
  - an isolation forest over the raw feature space, as a cheap second opinion
    that does not depend on the graph at all

All three are rank normalised first. Raw magnitudes are not comparable across
banks or across runs, and rank space is what the ranking is consumed in anyway.
"""

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import IsolationForest

W_HEAD = 0.70
W_RECON = 0.10
W_ISO = 0.20


def _rank01(v):
    return pd.Series(np.asarray(v, dtype=float)).rank(pct=True, method="average").values


def score(model, g, cfg, X=None, seed=0, iso=None):
    prob, recon, z = model.score(g.x, g.adj)
    prob, recon = prob.numpy(), recon.numpy()

    X = g.x.numpy() if X is None else X
    if iso is None:
        iso = IsolationForest(
            n_estimators=200, contamination="auto", random_state=seed, n_jobs=-1
        ).fit(X)
    iso_score = _rank01(-iso.score_samples(X))

    risk = W_HEAD * _rank01(prob) + W_RECON * _rank01(recon) + W_ISO * iso_score

    return pd.DataFrame(
        {
            "account_id": g.node_ids,
            "bank": g.bank_of,
            "head_prob": prob,
            "recon_err": recon,
            "iso_score": iso_score,
            "risk": _rank01(risk),
        }
    ).set_index("account_id")


def alerts(scores, cfg):
    """top-k by risk, where k is what the review team can actually staff"""
    k = max(1, int(len(scores) * cfg.scoring.alert_budget))
    out = scores.sort_values("risk", ascending=False).head(k).copy()
    out["rank"] = np.arange(1, len(out) + 1)
    return out


def score_bankwise(models, views, g, cfg, X, seed=0):
    """
    Deployment-shaped scoring.

    Every bank applies a model to the only thing it holds -- its own subgraph
    and its own customers' features -- and the per-bank rankings are stitched
    into one population-wide ranking afterwards. Ranks are renormalised inside
    each bank first, because raw scores from different books are not on a
    comparable scale.

    Pass the same model object for every bank to evaluate a federated global
    model; pass each bank's own model to evaluate the siloed status quo. Both
    then see exactly the same data at inference, so the only thing that differs
    is what the weights learned from.
    """
    rows = []
    for b, (vg, owned) in views.items():
        model = models[b] if isinstance(models, dict) else models
        prob, recon, _ = model.score(vg.x, vg.adj)

        Xb = X[owned]
        iso = IsolationForest(
            n_estimators=200, contamination="auto", random_state=seed, n_jobs=-1
        ).fit(Xb)
        iso_b = _rank01(-iso.score_samples(Xb))

        risk = (
            W_HEAD * _rank01(prob.numpy()[owned])
            + W_RECON * _rank01(recon.numpy()[owned])
            + W_ISO * iso_b
        )
        rows.append(
            pd.DataFrame(
                {
                    "account_id": g.node_ids[owned],
                    "bank": b,
                    "head_prob": prob.numpy()[owned],
                    "recon_err": recon.numpy()[owned],
                    "iso_score": iso_b,
                    "risk": _rank01(risk),
                }
            )
        )

    out = pd.concat(rows).set_index("account_id").reindex(g.node_ids)
    out["bank"] = out.bank.fillna(pd.Series(g.bank_of, index=g.node_ids))
    out = out.fillna(0.0)
    # one final global rank so the alert queue is comparable across banks
    out["risk"] = _rank01(out.risk.values)
    return out


def embeddings(model, g):
    with torch.no_grad():
        z, _, _ = model(g.x, g.adj)
    return pd.DataFrame(z.numpy(), index=g.node_ids)
