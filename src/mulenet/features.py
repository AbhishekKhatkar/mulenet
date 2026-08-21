"""
Account level feature engineering.

The whole premise of the project is that a mule is invisible in any single
transaction but obvious in the *timing* of a sequence of them, so most of what
is computed here is temporal rather than monetary.
"""

import numpy as np
import pandas as pd

DAY = 86400


def _events(tx):
    """one row per (account, transaction, direction). direction 0 = credit, 1 = debit."""
    cr = tx[["dst_account", "ts", "amount_inr", "src_account", "channel"]].copy()
    cr.columns = ["account", "ts", "amount", "peer", "channel"]
    cr["dir"] = 0

    db = tx[["src_account", "ts", "amount_inr", "dst_account", "channel"]].copy()
    db.columns = ["account", "ts", "amount", "peer", "channel"]
    db["dir"] = 1

    ev = pd.concat([cr, db], ignore_index=True)
    return ev.sort_values(["account", "ts"], kind="mergesort").reset_index(drop=True)


def _holding_times(ev):
    """
    For every debit, how long ago was the last credit on that account, and how
    close was the amount. This pair is the single strongest mule signal:
    money in, money out, minutes apart, 90-99% of it.
    """
    # ev is already sorted by (account, ts), so a forward fill of the credit
    # rows carries "last money in" down onto the debit rows
    last_in_ts = ev.ts.where(ev.dir == 0).groupby(ev.account).ffill()
    last_in_amt = ev.amount.where(ev.dir == 0).groupby(ev.account).ffill()

    out = ev[ev.dir == 1].copy()
    out["hold"] = out.ts - last_in_ts[out.index]
    out["pt_ratio"] = out.amount / last_in_amt[out.index].replace(0, np.nan)
    out = out[out.hold.notna() & (out.hold >= 0)]
    return out


def _flow_through(ev, bucket_sec=21600):
    """
    The signal that actually separates a mule from a busy account.

    A mule needs large money *in* and large money *out* inside the same short
    window. A salaried account has a big credit and small debits. A festival
    collection or a small trader has big credits and almost no debits. Taking
    min(in, out) per window kills both of those and leaves conduits standing.

    Ratio features are useless here on their own -- a rented account still runs
    its owner's ordinary traffic, so laundering is a minority of its rows and
    any ratio computed over the whole history gets diluted to nothing. Hence
    the windowing.
    """
    b = ev.assign(bucket=(ev.ts // bucket_sec).astype(np.int64))
    piv = b.pivot_table(
        index=["account", "bucket"],
        columns="dir",
        values="amount",
        aggfunc=["sum", "size"],
        fill_value=0.0,
    )
    piv.columns = [f"{a}_{'in' if c == 0 else 'out'}" for a, c in piv.columns]
    for c in ["sum_in", "sum_out", "size_in", "size_out"]:
        if c not in piv:
            piv[c] = 0.0

    piv["through"] = np.minimum(piv.sum_in, piv.sum_out)
    piv["balance"] = piv.through / np.maximum(piv.sum_in, piv.sum_out).replace(0, np.nan)

    g = piv.groupby(level="account")
    out = pd.DataFrame(
        {
            "ft_max": g.through.max(),
            "ft_total": g.through.sum(),
            "ft_buckets": g.through.apply(lambda s: int((s > 10000).sum())),
            "ft_balance_at_max": g.apply(
                lambda d: float(d.loc[d.through.idxmax(), "balance"]) if len(d) else 0.0
            ),
            "ft_share_of_volume": g.through.sum()
            / g.apply(lambda d: float(d.sum_in.sum() + d.sum_out.sum())).replace(0, np.nan),
            "burst_concentration": g.apply(
                lambda d: float(
                    (d.sum_in + d.sum_out).max() / max((d.sum_in + d.sum_out).sum(), 1)
                )
            ),
        }
    )
    return out


def _per_day_peaks(ev):
    ev = ev.assign(day=(ev.ts // DAY).astype(np.int64))
    grp = ev.groupby(["account", "dir", "day"])
    counts = grp.size().rename("n")
    peers = grp["peer"].nunique().rename("uniq")
    daily = pd.concat([counts, peers], axis=1).reset_index()

    piv = daily.pivot_table(
        index="account", columns="dir", values=["n", "uniq"], aggfunc="max", fill_value=0
    )
    piv.columns = [f"{a}_{'in' if b == 0 else 'out'}_day_max" for a, b in piv.columns]
    return piv


def build(tx, acc, cfg):
    f = cfg.features
    ev = _events(tx)

    g = ev.groupby(["account", "dir"])
    base = pd.DataFrame(
        {
            "n": g.size(),
            "amt_sum": g.amount.sum(),
            "amt_mean": g.amount.mean(),
            "amt_std": g.amount.std(),
            "amt_max": g.amount.max(),
            "peers": g.peer.nunique(),
        }
    ).unstack(fill_value=0)
    base.columns = [f"{a}_{'in' if b == 0 else 'out'}" for a, b in base.columns]

    feats = base.copy()

    # --- flow shape ------------------------------------------------------
    feats["pass_through"] = feats.amt_sum_out / feats.amt_sum_in.replace(0, np.nan)
    feats["net_flow"] = feats.amt_sum_in - feats.amt_sum_out
    feats["io_txn_ratio"] = feats.n_out / feats.n_in.replace(0, np.nan)
    feats["peer_novelty_out"] = feats.peers_out / feats.n_out.replace(0, np.nan)
    feats["peer_novelty_in"] = feats.peers_in / feats.n_in.replace(0, np.nan)
    feats["cv_out"] = feats.amt_std_out / feats.amt_mean_out.replace(0, np.nan)
    feats["cv_in"] = feats.amt_std_in / feats.amt_mean_in.replace(0, np.nan)

    # --- holding time ----------------------------------------------------
    hold = _holding_times(ev)
    hg = hold.groupby("account")
    feats["hold_median"] = hg.hold.median()
    feats["hold_min"] = hg.hold.min()
    feats["hold_p10"] = hg.hold.quantile(0.10)

    # counts, not ratios. see the note in _flow_through about dilution.
    feats["n_fast_out_10m"] = hg.hold.apply(lambda s: int((s < 600).sum()))
    feats["n_fast_out_1h"] = hg.hold.apply(lambda s: int((s < 3600).sum()))
    feats["fast_out_value"] = hold[hold.hold < 600].groupby("account").amount.sum()
    feats["fast_forward_ratio"] = hg.hold.apply(lambda s: float((s < 600).mean()))

    tight = hold[(hold.hold < 900) & hold.pt_ratio.between(0.75, 1.05)]
    feats["tight_passthrough_n"] = tight.groupby("account").size()

    # --- windowed flow-through ------------------------------------------
    feats = feats.join(_flow_through(ev))
    feats["ft_rel"] = feats.ft_max / (feats.amt_sum_in.replace(0, np.nan) / 90 + 1)

    # --- bursts ----------------------------------------------------------
    feats = feats.join(_per_day_peaks(ev))

    # --- activity rhythm -------------------------------------------------
    ag = ev.groupby("account")
    first_ts, last_ts = ag.ts.min(), ag.ts.max()
    feats["active_days"] = ag.ts.apply(lambda s: (s // DAY).nunique())
    feats["span_days"] = ((last_ts - first_ts) / DAY).clip(lower=1)
    feats["txn_per_active_day"] = (feats.n_in + feats.n_out) / feats.active_days

    gaps = ev.assign(gap=ev.groupby("account").ts.diff())
    feats["max_gap_days"] = gaps.groupby("account").gap.max() / DAY
    feats["dormancy_break"] = (
        feats.max_gap_days.fillna(0) * feats[["n_in_day_max", "n_out_day_max"]].max(axis=1)
    )

    hours = (ev.ts % DAY) // 3600
    night = ((hours >= f.night_start) & (hours <= f.night_end)).astype(int)
    feats["night_ratio"] = night.groupby(ev.account).mean()

    # --- amount hygiene --------------------------------------------------
    rnd = (ev.amount % f.round_amount_mod == 0).astype(int)
    feats["round_amount_ratio"] = rnd.groupby(ev.account).mean()

    # benford-ish check on the leading digit of outgoing amounts. structured
    # money tends to be flatter than the natural distribution.
    lead = ev.loc[ev.dir == 1, "amount"].astype(float)
    lead = (lead / 10 ** np.floor(np.log10(lead.clip(lower=1)))).astype(int).clip(1, 9)
    ben = lead.groupby(ev.loc[ev.dir == 1, "account"]).apply(_benford_gap)
    feats["benford_gap"] = ben

    # --- channel mix -----------------------------------------------------
    ch = pd.crosstab(ev.account, ev.channel, normalize="index")
    ch.columns = [f"ch_{c.lower()}" for c in ch.columns]
    feats = feats.join(ch)

    # --- cross-bank behaviour -------------------------------------------
    bank = acc.set_index("account_id").bank
    ev_bank_self = ev.account.map(bank)
    ev_bank_peer = ev.peer.map(bank)
    feats["cross_bank_ratio"] = (ev_bank_self != ev_bank_peer).astype(int).groupby(ev.account).mean()

    # --- static / KYC ----------------------------------------------------
    meta = acc.set_index("account_id")
    feats = feats.join(meta[["bank", "kind", "kyc_score", "opened_ts"]], how="left")
    feats["age_at_first_txn_days"] = (first_ts - feats.opened_ts) / DAY
    feats["account_age_days"] = (last_ts - feats.opened_ts) / DAY
    feats["is_merchant"] = (feats.kind == "merchant").astype(int)

    feats = feats.drop(columns=["opened_ts", "kind"])
    feats.index.name = "account_id"

    # accounts with no traffic at all still need a row for the graph
    feats = feats.reindex(acc.account_id.values)
    feats["bank"] = feats.bank.fillna(meta.bank)

    num = feats.select_dtypes(include=[np.number]).columns
    feats[num] = feats[num].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return feats


_BENFORD = np.log10(1 + 1 / np.arange(1, 10))


def _benford_gap(s):
    obs = np.bincount(s.values, minlength=10)[1:10].astype(float)
    if obs.sum() < 8:
        return 0.0
    obs = obs / obs.sum()
    return float(np.abs(obs - _BENFORD).sum())
