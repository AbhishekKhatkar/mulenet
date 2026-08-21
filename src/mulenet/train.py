import numpy as np
import torch

from .models import MuleNet


def make_model(g, cfg):
    m = cfg.model
    return MuleNet(
        d_in=g.x.shape[1],
        hidden=m.hidden_dim,
        embed=m.embed_dim,
        n_layers=m.n_layers,
        dropout=m.dropout,
    )


def train_local(g, cfg, pos, neg, prior, model=None, epochs=None, seed=0, verbose=False):
    """
    One training run on a single graph view.

    Used unchanged for the centralised model, each solo-bank model and each
    federated client, so the comparison in the results table is apples to
    apples. `pos` / `neg` are the typology seeds -- never ground truth.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = model or make_model(g, cfg)
    opt = torch.optim.Adam(
        model.parameters(), lr=cfg.model.lr, weight_decay=cfg.model.weight_decay
    )
    epochs = epochs or cfg.model.epochs

    pos_t = torch.from_numpy(np.asarray(pos, dtype=bool))
    neg_t = torch.from_numpy(np.asarray(neg, dtype=bool))
    if pos_t.sum() == 0:
        return model, []

    hist = []
    model.train()
    for ep in range(epochs):
        opt.zero_grad()
        loss, parts = model.loss(g.x, g.adj, pos_t, neg_t, prior)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        hist.append({"epoch": ep, "loss": float(loss.detach()), **parts})
        if verbose and ep % 25 == 0:
            print(f"    ep {ep:3d}  loss {float(loss):.4f}  pu {parts['pu']:.4f}")

    return model, hist


def clone_state(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}
