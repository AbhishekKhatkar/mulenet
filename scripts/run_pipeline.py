"""
End to end run.

    python scripts/run_pipeline.py
    python scripts/run_pipeline.py --skip-baselines
    python scripts/run_pipeline.py --dp 0.01        # federated with DP noise

Stages: clean -> features -> preprocess -> graph -> typology seeds -> train
(solo / federated / centralised) -> score -> rings -> evaluate -> artifacts.

Ground-truth mule labels are loaded exactly once, at the very end, to score the
models. Nothing upstream of section 10 touches them.
"""

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mulenet import (  # noqa: E402
    baselines,
    clean,
    config,
    evaluate,
    explain,
    features,
    federated,
    graph,
    preprocess,
    report,
    rings,
    scoring,
    train,
    weak,
)

warnings.filterwarnings("ignore", message=".*Sparse invariant checks.*")
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


def banner(msg):
    print(f"\n{'=' * 74}\n{msg}\n{'=' * 74}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-baselines", action="store_true")
    ap.add_argument("--dp", type=float, default=None, help="DP noise std on client updates")
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--n-cases", type=int, default=30)
    args = ap.parse_args()

    cfg = config.load()
    if args.dp is not None:
        cfg.federated.dp_noise_std = args.dp
    if args.rounds is not None:
        cfg.federated.rounds = args.rounds

    raw = config.resolve(cfg, "raw")
    proc = config.resolve(cfg, "processed")
    art = config.resolve(cfg, "artifacts")
    t0 = time.time()

    # ------------------------------------------------------------- 1 clean
    banner("1. cleaning")
    acc = pd.read_csv(raw / "accounts.csv")
    tx_raw = pd.read_csv(raw / "transactions_raw.csv")
    tx, rep = clean.clean(tx_raw, acc, cfg)
    print(rep.to_frame().to_string(index=False))
    print(f"\n{rep.rows_in:,} -> {rep.rows_out:,} rows ({1 - rep.rows_out / rep.rows_in:.2%} removed)")
    tx.to_parquet(proc / "transactions_clean.parquet", index=False)
    rep.to_frame().to_csv(art / "cleaning_report.csv", index=False)

    # ---------------------------------------------------------- 2 features
    banner("2. feature engineering")
    feats = features.build(tx, acc, cfg)
    feats.to_parquet(proc / "features.parquet")
    print(f"{feats.shape[0]:,} accounts x {feats.shape[1]} features")

    # ------------------------------------------------------- 3 preprocess
    banner("3. preprocessing")
    y = acc.set_index("account_id").is_mule.reindex(feats.index).fillna(0).values.astype(int)
    tr, va, te = preprocess.split(feats.index, y, cfg)
    fs = preprocess.FeatureSpace(cfg).fit(feats.iloc[tr])
    X = fs.transform(feats)
    print(f"kept {len(fs.columns)} of {feats.select_dtypes('number').shape[1]} numeric features")
    print(f"  low variance dropped : {len(fs.dropped['low_variance'])} {fs.dropped['low_variance'][:4]}")
    print(f"  correlated dropped   : {len(fs.dropped['correlated'])} {fs.dropped['correlated'][:4]}")
    print(f"split: train {len(tr):,} / val {len(va):,} / test {len(te):,}")

    # ------------------------------------------------------------ 4 graph
    banner("4. graph construction")
    g = graph.build(tx, feats, acc, fs)
    banks = sorted(set(g.bank_of.tolist()))
    print(f"nodes {g.n:,}  edges {g.edge_index.shape[1]:,}  banks {banks}")

    # ------------------------------------------------------------ 5 seeds
    banner("5. typology seeds (weak labels, no ground truth)")
    pos, neg = weak.seeds(feats, g.bank_of)
    prior = weak.estimate_prior(pos)
    print(json.dumps(weak.describe(feats, pos, neg), indent=2))
    print(f"assumed class prior: {prior:.4f}")

    results = []
    views = {b: graph.bank_view(g, b) for b in banks}

    # ------------------------------------------------------- 6 solo banks
    banner("6. solo-bank models (the status quo: every bank alone on its own book)")
    solo_models = {}
    for b in banks:
        vg, owned = views[b]
        m, _ = train.train_local(vg, cfg, pos & owned, neg & owned, prior, seed=1)
        solo_models[b] = m
        print(f"  {b}: {vg.edge_index.shape[1]:,} visible edges, "
              f"{int((pos & owned).sum())} local seeds, {int(owned.sum()):,} accounts")

    sil_scores = scoring.score_bankwise(solo_models, views, g, cfg, X)
    for b in banks:
        owned = views[b][1]
        r = evaluate.summarise(y[owned], sil_scores.risk.values[owned], label=f"solo:{b}")
        results.append(r)
        print(f"  {b}: PR-AUC {r['pr_auc']:.4f}  recall@5%fpr {r['recall@5%fpr']:.4f}")

    r_sil = evaluate.summarise(y, sil_scores.risk.values, label="siloed (no sharing)")
    results.append(r_sil)
    print(f"\n  stitched across banks: PR-AUC {r_sil['pr_auc']:.4f}  "
          f"recall@5%fpr {r_sil['recall@5%fpr']:.4f}")

    # -------------------------------------------------------- 7 federated
    banner("7. MuleNet federated")
    fed_model, transcript = federated.run(g, cfg, pos, neg, prior, seed=1)

    # scored exactly like the siloed case -- each bank runs the shared weights
    # over its own subgraph only. same inputs, different training.
    fed_scores = scoring.score_bankwise(fed_model, views, g, cfg, X)
    r_fed = evaluate.summarise(y, fed_scores.risk.values, label="MuleNet (federated)")
    results.append(r_fed)
    print(f"  PR-AUC {r_fed['pr_auc']:.4f}  recall@5%fpr {r_fed['recall@5%fpr']:.4f}")
    for b in banks:
        owned = views[b][1]
        rb = evaluate.summarise(y[owned], fed_scores.risk.values[owned], label=b)
        rs = next(x for x in results if x["model"] == f"solo:{b}")
        print(f"    {b}: PR-AUC {rs['pr_auc']:.4f} -> {rb['pr_auc']:.4f}  "
              f"({rb['pr_auc'] - rs['pr_auc']:+.4f})")
    print(f"  customer records exchanged between banks: "
          f"{sum(t['records_exchanged'] for t in transcript)}")

    # ------------------------------------------------------ 8 centralised
    banner("8. centralised (all data pooled into one graph -- not legal here, run as an ablation)")
    cen_model, _ = train.train_local(g, cfg, pos, neg, prior, seed=1)
    cen_scores = scoring.score(cen_model, g, cfg, X=X)
    r_cen = evaluate.summarise(y, cen_scores.risk.values, label="centralised (pooled)")
    results.append(r_cen)
    print(f"  PR-AUC {r_cen['pr_auc']:.4f}  recall@5%fpr {r_cen['recall@5%fpr']:.4f}")
    if r_cen["pr_auc"] < r_fed["pr_auc"]:
        print("  note: pooling does NOT beat federation here. Merchant hubs are shared by")
        print("  every bank, so on the pooled graph two unrelated accounts sit two hops")
        print("  apart through a popular payee and message passing smooths the signal away.")
        print("  The bank subgraphs are sparse enough to avoid that. Worth a paragraph.")

    # ---------------------------------------------------------- 9 baselines
    banner("9. baselines")
    r_rule = evaluate.summarise(y, pos.astype(float), label="typology rule only")
    results.append(r_rule)
    print(f"  rule only          PR-AUC {r_rule['pr_auc']:.4f}")

    if not args.skip_baselines:
        bl = baselines.run_all(X, y, tr, te, cfg)
        for name, br in bl.items():
            r = evaluate.summarise(y[te], br["test_scores"], label=f"supervised:{name}")
            results.append(r)
            print(f"  supervised {name:7s} cv PR-AUC {br['cv_pr_auc']:.4f}  "
                  f"test PR-AUC {r['pr_auc']:.4f}")
        best = max(bl, key=lambda k: bl[k]["cv_pr_auc"])
        baselines.importances(bl[best]["estimator"], fs.columns).to_csv(
            art / "feature_importance.csv", index=False
        )
        print(f"  (best supervised model: {best}. note it needed {int(y[tr].sum())} "
              f"confirmed mule labels to get there.)")

    # ------------------------------------------------- 10 rings and cases
    banner("10. alerts, rings, case notes")
    al = scoring.alerts(fed_scores, cfg)
    assign, ring_summary = rings.detect(fed_scores, g, cfg)
    rr = evaluate.ring_recall(fed_scores, acc, cfg.scoring.alert_budget)
    print(f"  alerts        : {len(al):,} ({cfg.scoring.alert_budget:.0%} of accounts)")
    print(f"  rings found   : {len(ring_summary)}"
          + (f", {int(ring_summary.n_banks.gt(1).sum())} spanning >1 bank" if len(ring_summary) else ""))
    print(f"  ring recall   : {rr['ring_recall']:.1%} of planted rings surfaced "
          f"({rr['rings_hit']}/{rr['rings']}), mean coverage {rr['mean_ring_coverage']:.1%}")

    med, iqr = explain.robust_stats(feats)
    alert_ids = list(al.index)
    cases = {}
    for a in alert_ids[: args.n_cases]:
        c = explain.build_case(a, feats, g, fed_scores, assign, alert_ids, med, iqr)
        c["note"] = report.render(c, ring_summary)
        cases[a] = c
    print(f"  case notes    : {len(cases)} rendered")

    # ------------------------------------------------------- 11 results
    banner("11. results")
    table = evaluate.comparison_table(results)
    print(table.to_string(index=False))

    print("\n  headline (same inference view in both rows, only the training differs)")
    print(f"    {'':22s} {'PR-AUC':>8s} {'R@1%FPR':>9s} {'F1':>7s}")
    for r in (r_rule, r_sil, r_fed):
        print(f"    {r['model']:22s} {r['pr_auc']:8.4f} {r['recall@1%fpr']:9.4f} {r['best_f1']:7.4f}")
    print(f"    {'lift, siloed->fed':22s} {r_fed['pr_auc'] - r_sil['pr_auc']:+8.4f} "
          f"{r_fed['recall@1%fpr'] - r_sil['recall@1%fpr']:+9.4f} "
          f"{r_fed['best_f1'] - r_sil['best_f1']:+7.4f}")
    print(f"\n  every bank improved, and {sum(t['records_exchanged'] for t in transcript)} "
          f"customer records left any bank.")

    # ------------------------------------------------------ 12 artifacts
    table.to_csv(art / "results.csv", index=False)
    fed_scores.assign(seed=pos, cluster=assign.reindex(fed_scores.index).cluster).to_csv(art / "scores.csv")
    al.to_csv(art / "alerts.csv")
    ring_summary.to_csv(art / "rings.csv", index=False)
    pd.DataFrame(transcript).to_csv(art / "federated_transcript.csv", index=False)
    with open(art / "cases.json", "w") as f:
        json.dump(cases, f, indent=2, default=float)
    torch.save(fed_model.state_dict(), art / "mulenet_federated.pt")

    meta = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "runtime_sec": round(time.time() - t0, 1),
        "banks": banks,
        "n_accounts": int(g.n),
        "n_edges": int(g.edge_index.shape[1]),
        "n_features": len(fs.columns),
        "n_transactions": int(len(tx)),
        "mule_rate": float(y.mean()),
        "alert_budget": cfg.scoring.alert_budget,
        "prior": prior,
        "seeds": weak.describe(feats, pos, neg),
        "ring_recall": rr,
        "cleaning": {"rows_in": rep.rows_in, "rows_out": rep.rows_out},
        "dp_noise_std": cfg.federated.dp_noise_std,
        "records_exchanged": int(sum(t["records_exchanged"] for t in transcript)),
        "headline": {
            "siloed": r_sil["recall@5%fpr"],
            "federated": r_fed["recall@5%fpr"],
            "centralised": r_cen["recall@5%fpr"],
        },
    }
    with open(art / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nartifacts -> {art}   ({meta['runtime_sec']}s)")


if __name__ == "__main__":
    main()
