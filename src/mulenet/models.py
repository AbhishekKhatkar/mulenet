"""
Models, written directly on top of torch sparse ops.

torch_geometric would give the same layers, but it pins hard to a torch build
and is a pain to install on lab machines, and GraphSAGE aggregation is about
fifteen lines anyway.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SageLayer(nn.Module):
    def __init__(self, d_in, d_out, dropout=0.2):
        super().__init__()
        self.lin_self = nn.Linear(d_in, d_out)
        self.lin_neigh = nn.Linear(d_in, d_out, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, adj):
        agg = torch.sparse.mm(adj, x)
        return self.drop(self.lin_self(x) + self.lin_neigh(agg))


class Encoder(nn.Module):
    def __init__(self, d_in, hidden, embed, n_layers=2, dropout=0.2):
        super().__init__()
        dims = [d_in] + [hidden] * (n_layers - 1) + [embed]
        self.layers = nn.ModuleList(
            SageLayer(dims[i], dims[i + 1], dropout) for i in range(n_layers)
        )
        self.norm = nn.LayerNorm(embed)

    def forward(self, x, adj):
        h = x
        for i, layer in enumerate(self.layers):
            h = layer(h, adj)
            if i < len(self.layers) - 1:
                h = F.relu(h)
        return self.norm(h)


class GraphAutoEncoder(nn.Module):
    """
    Two reconstruction targets:
      - structure, via inner product on the embeddings
      - the node's own feature vector, via a small decoder MLP

    Trained with no labels at all. An account is anomalous when the model that
    learned "normal" cannot rebuild it.
    """

    def __init__(self, d_in, hidden=64, embed=32, n_layers=2, dropout=0.2):
        super().__init__()
        self.enc = Encoder(d_in, hidden, embed, n_layers, dropout)
        self.dec = nn.Sequential(
            nn.Linear(embed, hidden),
            nn.ReLU(),
            nn.Linear(hidden, d_in),
        )

    def forward(self, x, adj):
        z = self.enc(x, adj)
        return z, self.dec(z)

    @staticmethod
    def edge_logits(z, edge_index):
        src, dst = edge_index
        return (z[src] * z[dst]).sum(-1)

    def loss(self, x, adj, pos_edges, neg_edges):
        z, xhat = self(x, adj)

        pos = self.edge_logits(z, pos_edges)
        neg = self.edge_logits(z, neg_edges)
        l_struct = F.binary_cross_entropy_with_logits(
            pos, torch.ones_like(pos)
        ) + F.binary_cross_entropy_with_logits(neg, torch.zeros_like(neg))

        l_feat = F.mse_loss(xhat, x)
        return l_struct + l_feat, {"struct": float(l_struct), "feat": float(l_feat)}

    @torch.no_grad()
    def node_errors(self, x, adj, edge_index):
        """per-node reconstruction error, split into the two components"""
        self.eval()
        z, xhat = self(x, adj)
        n = x.shape[0]

        feat_err = ((xhat - x) ** 2).mean(dim=1)

        src, dst = edge_index
        logits = self.edge_logits(z, edge_index)
        e = F.binary_cross_entropy_with_logits(
            logits, torch.ones_like(logits), reduction="none"
        )
        acc = torch.zeros(n).scatter_add_(0, src, e).scatter_add_(0, dst, e)
        cnt = torch.zeros(n).scatter_add_(
            0, src, torch.ones_like(e)
        ).scatter_add_(0, dst, torch.ones_like(e)).clamp(min=1)
        struct_err = acc / cnt

        return struct_err, feat_err, z


def nnpu_risk(logits, pos_mask, prior, beta=0.0):
    """
    Non-negative PU risk (Kiryo et al., 2017).

    We have a small set of accounts the typology rule is confident about, and a
    large pool we know nothing about. Treating the pool as clean negatives
    biases the model badly, because a few percent of it really is positive.
    The estimator below subtracts that expected contamination out, and clamps
    the negative term at zero so an over-parameterised model cannot drive it
    negative and start fitting noise.
    """
    p = logits[pos_mask]
    u = logits[~pos_mask]
    if p.numel() == 0 or u.numel() == 0:
        return logits.sum() * 0.0

    sp = F.softplus
    risk_p_pos = sp(-p).mean()   # cost of calling a known positive negative
    risk_p_neg = sp(p).mean()    # same points, scored as negatives
    risk_u_neg = sp(u).mean()

    neg_risk = risk_u_neg - prior * risk_p_neg
    if neg_risk < -beta:
        # negative term has gone below zero: step back along it instead
        return -neg_risk
    return prior * risk_p_pos + neg_risk


class MuleNet(nn.Module):
    """
    Shared GraphSAGE trunk with two heads.

      - a decoder that rebuilds the node's own features (self-supervised)
      - a scoring head trained against the typology seeds under the PU risk

    Neither head ever sees a ground-truth label. The reconstruction term is
    what stops the scoring head from collapsing onto the seed rule: it has to
    keep an embedding that explains the account's whole behaviour, so accounts
    that sit next to seeds in the graph and look like them get pulled up too.
    """

    def __init__(self, d_in, hidden=64, embed=32, n_layers=2, dropout=0.2):
        super().__init__()
        self.enc = Encoder(d_in, hidden, embed, n_layers, dropout)
        self.dec = nn.Sequential(
            nn.Linear(embed, hidden), nn.ReLU(), nn.Linear(hidden, d_in)
        )
        self.head = nn.Sequential(
            nn.Linear(embed, hidden // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x, adj):
        z = self.enc(x, adj)
        return z, self.dec(z), self.head(z).squeeze(-1)

    def loss(self, x, adj, pos_mask, neg_mask, prior, w_recon=0.5, w_neg=0.3):
        z, xhat, logits = self(x, adj)

        l_recon = F.mse_loss(xhat, x)
        l_pu = nnpu_risk(logits, pos_mask, prior)

        # reliable negatives get an ordinary supervised push. cheap, and it
        # keeps the early epochs from wandering.
        if neg_mask.any():
            ln = logits[neg_mask]
            l_rn = F.binary_cross_entropy_with_logits(ln, torch.zeros_like(ln))
        else:
            l_rn = torch.zeros((), device=logits.device)

        total = l_pu + w_recon * l_recon + w_neg * l_rn
        return total, {
            "pu": float(l_pu.detach()),
            "recon": float(l_recon.detach()),
            "rn": float(l_rn.detach()),
        }

    @torch.no_grad()
    def score(self, x, adj):
        self.eval()
        z, xhat, logits = self(x, adj)
        recon_err = ((xhat - x) ** 2).mean(dim=1)
        return torch.sigmoid(logits), recon_err, z
