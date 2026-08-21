"""
FedAvg over bank-owned subgraphs.

Written by hand rather than with flwr on purpose: the whole claim of the
project is that no customer data crosses the wire, and that is much easier to
demonstrate to an examiner when the only thing being passed between client and
server is a state_dict you can print.

`transcript` records exactly what was exchanged each round so the dashboard can
show it.
"""

import numpy as np
import torch

from .graph import bank_view
from .train import make_model, train_local


def _weighted_average(states, weights):
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    out = {}
    for k in states[0]:
        if states[0][k].dtype.is_floating_point:
            stacked = torch.stack([s[k].float() for s in states])
            out[k] = (stacked * torch.tensor(w, dtype=torch.float32).view(-1, *([1] * (stacked.dim() - 1)))).sum(0)
        else:
            out[k] = states[0][k].clone()
    return out


def _clip_and_noise(delta, clip_norm, noise_std, rng):
    """per-client update clipping plus Gaussian noise. off by default."""
    total = torch.sqrt(sum((v.float() ** 2).sum() for v in delta.values()))
    scale = min(1.0, clip_norm / float(total + 1e-9))
    out = {}
    for k, v in delta.items():
        v = v.float() * scale
        if noise_std > 0:
            v = v + torch.from_numpy(
                rng.normal(0, noise_std, size=tuple(v.shape)).astype(np.float32)
            )
        out[k] = v
    return out


def run(g, cfg, pos, neg, prior, seed=0, verbose=True):
    """
    pos / neg are the typology seed masks over all nodes. Each client only gets
    to use the part of them covering its own customers -- it cannot compute a
    seed for an account whose behaviour it cannot see.
    """
    fed = cfg.federated
    rng = np.random.default_rng(seed)
    banks = sorted(set(g.bank_of.tolist()))[: fed.clients]

    views = {}
    for b in banks:
        vg, owned = bank_view(g, b)
        views[b] = (vg, owned)
        if verbose:
            print(
                f"  {b}: {int(owned.sum())} accounts, {vg.edge_index.shape[1]} internal edges, "
                f"{int((pos & owned).sum())} local seeds "
                f"({g.edge_index.shape[1] - vg.edge_index.shape[1]} edges invisible to it)"
            )

    global_model = make_model(g, cfg)
    global_state = {k: v.detach().clone() for k, v in global_model.state_dict().items()}

    transcript = []
    for rnd in range(fed.rounds):
        states, sizes, losses = [], [], []

        for b in banks:
            vg, owned = views[b]
            if vg.edge_index.shape[1] < 10 or (pos & owned).sum() < 3:
                continue

            local = make_model(g, cfg)
            local.load_state_dict(global_state)
            local, hist = train_local(
                vg,
                cfg,
                pos & owned,
                neg & owned,
                prior,
                model=local,
                epochs=fed.local_epochs,
                seed=seed + rnd,
            )

            state = {k: v.detach().clone() for k, v in local.state_dict().items()}
            delta = {k: state[k].float() - global_state[k].float() for k in state}
            delta = _clip_and_noise(delta, fed.clip_norm, fed.dp_noise_std, rng)
            states.append({k: global_state[k].float() + delta[k] for k in state})

            sizes.append(int(owned.sum()))
            losses.append(hist[-1]["loss"] if hist else float("nan"))

        if not states:
            break

        global_state = _weighted_average(states, sizes)
        payload_floats = sum(v.numel() for v in global_state.values())

        transcript.append(
            {
                "round": rnd,
                "clients": len(states),
                "mean_client_loss": float(np.nanmean(losses)),
                "weights_exchanged": payload_floats,
                "records_exchanged": 0,   # this is the point of the whole design
            }
        )
        if verbose and (rnd % 5 == 0 or rnd == fed.rounds - 1):
            print(f"  round {rnd:2d}  mean client loss {np.nanmean(losses):.4f}")

    global_model.load_state_dict(global_state)
    return global_model, transcript
