"""
Account graph construction.

Nodes are accounts, edges are aggregated transfers between a pair. Aggregating
first keeps the adjacency small enough to hold in memory and gives each edge a
few useful attributes (count, value, how fast the money moved).

`bank_view` is the important one for the federated experiment: it returns the
subgraph a single bank can actually see, which is only the edges where both
ends are its own customers. Every cross-bank hop is invisible to it, which is
exactly why solo detection fails.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch


@dataclass
class Graph:
    node_ids: np.ndarray
    x: torch.Tensor
    edge_index: torch.Tensor      # 2 x E, directed
    edge_attr: torch.Tensor       # E x 3
    adj: torch.Tensor             # sparse, symmetric normalised, with self loops
    bank_of: np.ndarray

    @property
    def n(self):
        return self.x.shape[0]


def _aggregate_edges(tx, pos):
    g = tx.groupby(["src_account", "dst_account"], sort=False)
    e = g.agg(
        n_txn=("amount_inr", "size"),
        value=("amount_inr", "sum"),
        first_ts=("ts", "min"),
        last_ts=("ts", "max"),
    ).reset_index()
    e["src"] = e.src_account.map(pos)
    e["dst"] = e.dst_account.map(pos)
    e = e.dropna(subset=["src", "dst"])
    e["src"] = e.src.astype(np.int64)
    e["dst"] = e.dst.astype(np.int64)
    e["span"] = (e.last_ts - e.first_ts).clip(lower=0)
    return e


def _norm_adj(edge_index, n, device="cpu"):
    """D^-1/2 (A + A^T + I) D^-1/2 as a sparse tensor"""
    src, dst = edge_index
    both = torch.cat([torch.stack([src, dst]), torch.stack([dst, src])], dim=1)
    loop = torch.arange(n, dtype=torch.long)
    both = torch.cat([both, torch.stack([loop, loop])], dim=1)

    vals = torch.ones(both.shape[1])
    deg = torch.zeros(n).scatter_add_(0, both[0], vals).clamp(min=1)
    dinv = deg.pow(-0.5)
    w = dinv[both[0]] * dinv[both[1]]

    return torch.sparse_coo_tensor(both, w, (n, n)).coalesce().to(device)


def build(tx, feats, acc, fs):
    """feats: raw feature frame indexed by account_id. fs: fitted FeatureSpace."""
    node_ids = feats.index.to_numpy()
    pos = pd.Series(np.arange(len(node_ids)), index=node_ids)

    x = torch.from_numpy(fs.transform(feats))

    e = _aggregate_edges(tx, pos)
    edge_index = torch.from_numpy(np.stack([e.src.values, e.dst.values]))

    attr = np.stack(
        [
            np.log1p(e.n_txn.values),
            np.log1p(e.value.values),
            np.log1p(e.span.values),
        ],
        axis=1,
    ).astype(np.float32)
    edge_attr = torch.from_numpy(attr)

    adj = _norm_adj(edge_index, len(node_ids))
    bank_of = acc.set_index("account_id").bank.reindex(node_ids).values

    return Graph(node_ids, x, edge_index, edge_attr, adj, bank_of)


def bank_view(g, bank):
    """
    The subgraph one bank holds. Nodes it does not own keep a feature row (it
    still sees the counterparty account number) but contribute no edges, so the
    model gets no behavioural signal about them.
    """
    owned = torch.from_numpy((g.bank_of == bank).astype(np.uint8)).bool()
    src, dst = g.edge_index
    keep = owned[src] & owned[dst]

    ei = g.edge_index[:, keep]
    ea = g.edge_attr[keep]
    adj = _norm_adj(ei, g.n)

    x = g.x.clone()
    x[~owned] = 0.0  # no visibility into other banks' customers

    return Graph(g.node_ids, x, ei, ea, adj, g.bank_of), owned.numpy()


def negative_edges(g, k, rng):
    """uniform negative sampling for the reconstruction loss"""
    n = g.n
    src = torch.from_numpy(rng.integers(0, n, size=k))
    dst = torch.from_numpy(rng.integers(0, n, size=k))
    mask = src != dst
    return torch.stack([src[mask], dst[mask]])
