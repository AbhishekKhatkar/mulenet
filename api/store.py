"""
Reads whatever the last pipeline run left in artifacts/ and keeps it in memory.

The API is deliberately read-only over the artifact directory rather than
talking to the models directly -- scoring 15k accounts takes about a minute and
nobody wants that inside a request handler. `reload()` picks up a fresh run
without restarting the server.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mulenet import config, graph, preprocess, rings  # noqa: E402


class Store:
    def __init__(self):
        self.ready = False
        self.error = None

    def reload(self):
        try:
            self._load()
            self.ready = True
            self.error = None
        except FileNotFoundError as e:
            self.ready = False
            self.error = f"{e}. run scripts/run_pipeline.py first."
        return self

    def _load(self):
        cfg = config.load()
        art = ROOT / cfg.paths["artifacts"]
        proc = ROOT / cfg.paths["processed"]
        raw = ROOT / cfg.paths["raw"]

        self.cfg = cfg
        self.meta = json.loads((art / "meta.json").read_text())
        self.results = pd.read_csv(art / "results.csv")
        self.cleaning = pd.read_csv(art / "cleaning_report.csv")
        self.scores = pd.read_csv(art / "scores.csv").set_index("account_id")
        self.alerts = pd.read_csv(art / "alerts.csv").set_index("account_id")
        self.rings = pd.read_csv(art / "rings.csv")
        self.transcript = pd.read_csv(art / "federated_transcript.csv")
        self.cases = json.loads((art / "cases.json").read_text())

        fi = art / "feature_importance.csv"
        self.importance = pd.read_csv(fi) if fi.exists() else pd.DataFrame()

        self.acc = pd.read_csv(raw / "accounts.csv")
        self.feats = pd.read_parquet(proc / "features.parquet")
        tx = pd.read_parquet(proc / "transactions_clean.parquet")

        # graph is rebuilt so the dashboard can draw arbitrary ego networks
        y = self.acc.set_index("account_id").is_mule.reindex(self.feats.index).fillna(0)
        tr, _, _ = preprocess.split(self.feats.index, y.values.astype(int), cfg)
        fs = preprocess.FeatureSpace(cfg).fit(self.feats.iloc[tr])
        self.graph = graph.build(tx, self.feats, self.acc, fs)
        self.tx = tx

    # ---- queries ---------------------------------------------------------
    def queue(self, bank=None, cluster=None, limit=100, offset=0):
        df = self.alerts
        if bank:
            df = df[df.bank == bank]
        if cluster is not None:
            df = df[df.cluster == cluster]
        total = len(df)
        page = df.iloc[offset : offset + limit].reset_index()
        return total, records(page)

    def account(self, account_id):
        if account_id not in self.scores.index:
            return None
        row = self.scores.loc[account_id]
        f = self.feats.loc[account_id]
        recent = self.tx[
            (self.tx.src_account == account_id) | (self.tx.dst_account == account_id)
        ].sort_values("ts", ascending=False).head(50)
        return {
            "account_id": account_id,
            "score": {k: _num(v) for k, v in row.items()},
            "features": {k: _num(v) for k, v in f.items()},
            "case": self.cases.get(account_id),
            "recent_transactions": recent.assign(
                direction=lambda d: (d.src_account == account_id).map({True: "out", False: "in"})
            )[["txn_id", "ts", "src_account", "dst_account", "amount_inr", "channel", "direction"]]
            .pipe(records),
        }

    def network(self, account_id, hops=2, cap=60):
        net = rings.ego_network(self.graph, account_id, hops=hops, cap=cap)
        risk = self.scores.risk.to_dict()
        clus = self.scores.cluster.to_dict() if "cluster" in self.scores else {}
        for n in net["nodes"]:
            n["risk"] = float(risk.get(n["id"], 0.0))
            c = clus.get(n["id"])
            n["cluster"] = None if c is None or pd.isna(c) else int(c)
            n["focus"] = n["id"] == account_id
        return net

    def ring(self, cluster):
        members = self.scores[self.scores.get("cluster").eq(cluster)] if "cluster" in self.scores else None
        summary = self.rings[self.rings.cluster == cluster]
        return {
            "summary": records(summary)[0] if len(summary) else None,
            "members": records(members.reset_index()) if members is not None else [],
        }


def _num(v):
    try:
        f = float(v)
        return None if not np.isfinite(f) else f
    except (TypeError, ValueError):
        return str(v)


def records(df):
    """
    DataFrame -> list of dicts that json.dumps will actually accept.

    NaN and inf are legal in a DataFrame and illegal in JSON, and starlette
    fails the whole response rather than the one field, so scrub before it gets
    there.
    """
    if df is None or len(df) == 0:
        return []
    return (
        df.replace([np.inf, -np.inf], np.nan)
        .astype(object)
        .where(pd.notna(df), None)
        .to_dict(orient="records")
    )


STORE = Store().reload()
