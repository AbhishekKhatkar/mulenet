"""
Privacy / utility sweep.

    python scripts/dp_sweep.py

Retrains the federated model at several noise levels and plots what the
privacy guarantee costs in detection quality. This is the ablation that turns
"we added differential privacy" into an actual claim.

Takes a while -- one full federated run per noise level.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mulenet import (  # noqa: E402
    config, evaluate, federated, graph, preprocess, scoring, weak,
)

NOISE = [0.0, 0.001, 0.005, 0.01, 0.02, 0.05]


def main():
    cfg = config.load()
    root = Path(__file__).resolve().parents[1]
    art = config.resolve(cfg, "artifacts")

    acc = pd.read_csv(root / cfg.paths["raw"] / "accounts.csv")
    tx = pd.read_parquet(root / cfg.paths["processed"] / "transactions_clean.parquet")
    feats = pd.read_parquet(root / cfg.paths["processed"] / "features.parquet")

    y = acc.set_index("account_id").is_mule.reindex(feats.index).fillna(0).values.astype(int)
    tr, _, _ = preprocess.split(feats.index, y, cfg)
    fs = preprocess.FeatureSpace(cfg).fit(feats.iloc[tr])
    X = fs.transform(feats)
    g = graph.build(tx, feats, acc, fs)
    views = {b: graph.bank_view(g, b) for b in sorted(set(g.bank_of.tolist()))}

    pos, neg = weak.seeds(feats, g.bank_of)
    prior = weak.estimate_prior(pos)

    rows = []
    for s in NOISE:
        cfg.federated.dp_noise_std = s
        model, _ = federated.run(g, cfg, pos, neg, prior, seed=1, verbose=False)
        sc = scoring.score_bankwise(model, views, g, cfg, X)
        r = evaluate.summarise(y, sc.risk.values, label=f"dp={s}")
        r["noise_std"] = s
        rows.append(r)
        print(f"  noise {s:<6} PR-AUC {r['pr_auc']:.4f}  recall@1%fpr {r['recall@1%fpr']:.4f}")

    df = pd.DataFrame(rows)
    df.to_csv(art / "dp_sweep.csv", index=False)

    base = df.loc[df.noise_std == 0, "pr_auc"].iloc[0]
    df["pr_auc_retained"] = (df.pr_auc / base).round(4)
    print("\n" + df[["noise_std", "pr_auc", "recall@1%fpr", "pr_auc_retained"]].to_string(index=False))
    print(f"\nwritten to {art / 'dp_sweep.csv'}")


if __name__ == "__main__":
    main()
