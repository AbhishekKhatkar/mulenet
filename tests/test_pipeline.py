"""
Smoke tests.

    pytest -q

These run the whole thing on a small config, so they are slow-ish (about a
minute) but they catch the failures that actually happen: a feature silently
becoming all-NaN, the bank views leaking edges they should not see, the seed
rule firing on nothing after a threshold change.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mulenet import (  # noqa: E402
    clean, config, evaluate, features, graph, preprocess, rings,
    report, scoring, simulate, train, weak, explain,
)


@pytest.fixture(scope="module")
def small():
    cfg = config.load()
    cfg.simulation.n_accounts = 2000
    cfg.simulation.n_days = 45
    cfg.simulation.n_rings = 15
    cfg.model.epochs = 25
    cfg.federated.rounds = 4

    acc, tx_raw = simulate.run(cfg)
    tx, rep = clean.clean(tx_raw, acc, cfg)
    feats = features.build(tx, acc, cfg)
    y = acc.set_index("account_id").is_mule.reindex(feats.index).fillna(0).values.astype(int)

    tr, _, _ = preprocess.split(feats.index, y, cfg)
    fs = preprocess.FeatureSpace(cfg).fit(feats.iloc[tr])
    X = fs.transform(feats)
    g = graph.build(tx, feats, acc, fs)
    return dict(cfg=cfg, acc=acc, tx_raw=tx_raw, tx=tx, rep=rep, feats=feats,
                y=y, fs=fs, X=X, g=g)


def test_simulator_produces_dirty_data(small):
    raw = small["tx_raw"]
    assert raw.isna().sum().sum() > 0, "no nulls -- cleaning stage has nothing to do"
    assert (raw.amount < 0).any()
    assert (raw.currency != "INR").any()
    assert raw.txn_id.duplicated().any() or raw.duplicated().any()


def test_cleaning_removes_and_reports(small):
    rep, tx = small["rep"], small["tx"]
    assert rep.rows_out < rep.rows_in
    assert sum(s["removed"] for s in rep.steps) > 0
    assert tx.amount_inr.min() >= small["cfg"].cleaning.amount_floor
    assert (tx.src_account != tx.dst_account).all()
    assert tx.amount_inr.notna().all()
    assert not tx.txn_id.duplicated().any()


def test_features_are_finite_and_aligned(small):
    f, acc = small["feats"], small["acc"]
    assert len(f) == len(acc)
    assert set(f.index) == set(acc.account_id)
    num = f.select_dtypes(include=[np.number])
    assert np.isfinite(num.values).all(), "non-finite values leaked into features"
    assert num.nunique().gt(1).sum() > 20, "too many constant features"


def test_flow_through_separates_mules(small):
    """the feature the whole model leans on has to actually work"""
    f, y = small["feats"], small["y"]
    auc = evaluate.summarise(y, f.ft_total.values, label="ft")["roc_auc"]
    assert auc > 0.80, f"ft_total ROC-AUC collapsed to {auc:.3f}"


def test_preprocess_has_no_leakage(small):
    """FeatureSpace is fit on train only, so transform must not depend on the rest"""
    fs, feats = small["fs"], small["feats"]
    a = fs.transform(feats)
    b = fs.transform(feats.iloc[:500])
    assert np.allclose(a[:500], b), "transform depends on the batch it is given"


def test_bank_view_hides_other_banks(small):
    g = small["g"]
    b = sorted(set(g.bank_of.tolist()))[0]
    vg, owned = graph.bank_view(g, b)

    src, dst = vg.edge_index.numpy()
    assert (g.bank_of[src] == b).all(), "view kept an edge from another bank"
    assert (g.bank_of[dst] == b).all()
    assert vg.edge_index.shape[1] < g.edge_index.shape[1]
    assert float(vg.x[~owned].abs().sum()) == 0.0, "features leaked for non-customers"


def test_seed_rule_is_precise_and_incomplete(small):
    feats, g, y = small["feats"], small["g"], small["y"]
    pos, neg = weak.seeds(feats, g.bank_of)
    assert pos.sum() > 0, "seed rule fired on nothing"
    assert neg.sum() > pos.sum()

    precision = y[pos].mean()
    recall = y[pos].sum() / max(y.sum(), 1)
    assert precision > 0.75, f"seed precision {precision:.2f} too low to bootstrap PU"
    assert recall < 0.95, "seed rule is not supposed to solve the problem on its own"


def test_model_beats_its_own_seed_rule(small):
    cfg, g, feats, y, X = (small[k] for k in ("cfg", "g", "feats", "y", "X"))
    pos, neg = weak.seeds(feats, g.bank_of)
    prior = weak.estimate_prior(pos)

    model, hist = train.train_local(g, cfg, pos, neg, prior, seed=0)
    assert hist[-1]["loss"] < hist[0]["loss"], "training did not reduce the loss"

    s = scoring.score(model, g, cfg, X=X)
    model_ap = evaluate.summarise(y, s.risk.values)["pr_auc"]
    rule_ap = evaluate.summarise(y, pos.astype(float))["pr_auc"]
    assert model_ap > rule_ap, f"model {model_ap:.3f} did not improve on rule {rule_ap:.3f}"


def test_federated_shares_no_records(small):
    from mulenet import federated

    cfg, g, feats = small["cfg"], small["g"], small["feats"]
    pos, neg = weak.seeds(feats, g.bank_of)
    _, transcript = federated.run(g, cfg, pos, neg, weak.estimate_prior(pos), verbose=False)

    assert len(transcript) > 0
    assert all(t["records_exchanged"] == 0 for t in transcript)
    assert all(t["weights_exchanged"] > 0 for t in transcript)


def test_rings_and_case_note(small):
    cfg, g, feats, y, X = (small[k] for k in ("cfg", "g", "feats", "y", "X"))
    pos, neg = weak.seeds(feats, g.bank_of)
    model, _ = train.train_local(g, cfg, pos, neg, weak.estimate_prior(pos), seed=0)
    s = scoring.score(model, g, cfg, X=X)

    al = scoring.alerts(s, cfg)
    assert len(al) == int(len(s) * cfg.scoring.alert_budget)

    assign, summary = rings.detect(s, g, cfg)
    med, iqr = explain.robust_stats(feats)
    acct = al.index[0]
    case = explain.build_case(acct, feats, g, s, assign, list(al.index), med, iqr)
    note = report.render(case, summary)

    assert acct in note
    assert "Recommended action" in note
    assert "Why it was flagged" in note

    net = rings.ego_network(g, acct, hops=2, cap=40)
    assert len(net["nodes"]) > 1
    assert len(net["edges"]) > 0, "ego network returned nodes with no edges"


def test_metrics_reject_accuracy(small):
    """a constant predictor must not look good on anything we report"""
    y = small["y"]
    r = evaluate.summarise(y, np.zeros(len(y)) + 0.5)
    assert r["pr_auc"] < 0.15
    assert r["best_f1"] < 0.2
    assert "accuracy" not in r
