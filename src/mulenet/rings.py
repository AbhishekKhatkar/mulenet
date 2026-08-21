"""
Grouping flagged accounts into rings.

A single flagged account is not actionable -- freezing it just tells the
operator to route around it. What the investigator needs is the whole
component, which is what community detection over the flagged subgraph gives.
"""

import networkx as nx
import numpy as np
import pandas as pd


def _flagged_subgraph(scores, g, threshold):
    hot = set(scores.index[scores.risk >= threshold])
    src, dst = g.edge_index.numpy()
    ids = g.node_ids

    G = nx.Graph()
    G.add_nodes_from(hot)
    w = g.edge_attr[:, 1].numpy()  # log value
    for i in range(len(src)):
        a, b = ids[src[i]], ids[dst[i]]
        if a in hot and b in hot:
            if G.has_edge(a, b):
                G[a][b]["weight"] += float(w[i])
            else:
                G.add_edge(a, b, weight=float(w[i]))
    return G


def detect(scores, g, cfg, threshold=None, min_size=3):
    if threshold is None:
        k = max(1, int(len(scores) * cfg.scoring.alert_budget))
        threshold = scores.risk.sort_values(ascending=False).iloc[k - 1]

    G = _flagged_subgraph(scores, g, threshold)
    if G.number_of_edges() == 0:
        return pd.DataFrame(columns=["account_id", "cluster"]).set_index("account_id"), pd.DataFrame()

    comms = nx.community.louvain_communities(G, weight="weight", seed=7)

    rows = []
    summary = []
    cid = 0
    for c in comms:
        if len(c) < min_size:
            continue
        members = sorted(c)
        sub = scores.loc[members]
        banks = sorted(set(sub.bank.dropna()))
        rows += [{"account_id": m, "cluster": cid} for m in members]
        summary.append(
            {
                "cluster": cid,
                "size": len(members),
                "banks": ",".join(banks),
                "n_banks": len(banks),
                "mean_risk": float(sub.risk.mean()),
                "max_risk": float(sub.risk.max()),
                "internal_edges": G.subgraph(members).number_of_edges(),
            }
        )
        cid += 1

    assign = pd.DataFrame(rows).set_index("account_id") if rows else pd.DataFrame(columns=["cluster"])
    summ = pd.DataFrame(summary).sort_values("mean_risk", ascending=False)
    return assign, summ


def _adjacency(g):
    """
    node -> [(neighbour, edge_row)], built once and cached on the Graph.

    Scanning all 480k edges per hop was fine on paper and unusable in a request
    handler, and truncating the node set afterwards silently threw away the
    edges that made the picture worth looking at.
    """
    if getattr(g, "_adj_list", None) is not None:
        return g._adj_list

    src, dst = g.edge_index.numpy()
    adj = {}
    for i in range(len(src)):
        adj.setdefault(int(src[i]), []).append((int(dst[i]), i))
        adj.setdefault(int(dst[i]), []).append((int(src[i]), i))
    object.__setattr__(g, "_adj_list", adj)
    return adj


def ego_network(g, account, hops=2, cap=60):
    """
    Subgraph around one account for the dashboard.

    Expands breadth first, and when the budget runs out it takes the neighbours
    with the most value flowing over them rather than an arbitrary slice, so
    what survives is the part of the picture that matters.
    """
    ids = g.node_ids
    pos = {a: i for i, a in enumerate(ids)}
    root = pos.get(account)
    if root is None:
        return {"nodes": [], "edges": []}

    adj = _adjacency(g)
    val = g.edge_attr[:, 1].numpy()
    cnt = g.edge_attr[:, 0].numpy()
    src, dst = g.edge_index.numpy()

    seen = {root}
    frontier = [root]
    for _ in range(hops):
        if len(seen) >= cap:
            break
        cand = {}
        for n in frontier:
            for nb, ei in adj.get(n, []):
                if nb not in seen:
                    cand[nb] = max(cand.get(nb, 0.0), float(val[ei]))
        if not cand:
            break
        ranked = sorted(cand, key=cand.get, reverse=True)[: cap - len(seen)]
        seen.update(ranked)
        frontier = ranked

    rows = {ei for n in seen for _, ei in adj.get(n, [])}
    edges = [
        {
            "source": ids[src[i]],
            "target": ids[dst[i]],
            "value": float(np.expm1(val[i])),
            "n_txn": int(round(np.expm1(cnt[i]))),
        }
        for i in sorted(rows)
        if int(src[i]) in seen and int(dst[i]) in seen
    ]
    nodes = [{"id": ids[i], "bank": str(g.bank_of[i])} for i in sorted(seen)]
    return {"nodes": nodes, "edges": edges}
