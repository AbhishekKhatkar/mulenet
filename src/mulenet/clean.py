"""
Cleaning stage.

Takes the raw extract and returns a table we are willing to build features on.
Every rule here exists because the raw dump actually violates it -- run
`python scripts/make_data.py` and look at data/raw/transactions_raw.csv first.

Nothing is dropped silently. `CleanReport` carries the counts so the numbers
can go straight into the thesis and the dashboard.
"""

from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd

REQUIRED = ["txn_id", "ts", "src_account", "dst_account", "amount"]


@dataclass
class CleanReport:
    rows_in: int = 0
    rows_out: int = 0
    steps: list = field(default_factory=list)

    def log(self, name, before, after, note=""):
        self.steps.append(
            {"step": name, "removed": before - after, "remaining": after, "note": note}
        )

    def to_frame(self):
        return pd.DataFrame(self.steps)

    def as_dict(self):
        return asdict(self)


def _coerce_types(df):
    df = df.copy()
    df["ts"] = pd.to_numeric(df["ts"], errors="coerce")
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    for c in ["txn_id", "src_account", "dst_account", "currency", "channel"]:
        if c in df:
            df[c] = df[c].astype("string").str.strip()
    return df


def _to_base_currency(df, cfg):
    fx = dict(cfg.cleaning.fx)
    base = cfg.cleaning.base_currency
    cur = df["currency"].fillna(base)
    unknown = ~cur.isin(fx)
    if unknown.any():
        # unrecognised currency code -> assume base, but keep a flag so the
        # feature stage can down-weight these
        cur = cur.where(~unknown, base)
    rate = cur.map(fx).astype(float)
    df = df.copy()
    df["amount_inr"] = (df["amount"] * rate).round(2)
    df["fx_converted"] = (cur != base).astype(int)
    df["currency_unknown"] = unknown.astype(int)
    return df


def _drop_near_duplicates(df, window=90):
    """
    Exact dupes are easy. The nastier case is the same transfer landing twice
    with a slightly different txn_id, which is what a retried batch job does.
    Same pair + same amount inside `window` seconds counts as one.
    """
    df = df.sort_values("ts", kind="mergesort")
    key = (
        df.src_account.astype(str)
        + "|"
        + df.dst_account.astype(str)
        + "|"
        + df.amount_inr.round(2).astype(str)
    )
    df = df.assign(_key=key)
    prev = df.groupby("_key")["ts"].shift(1)
    dup = (df["ts"] - prev) <= window
    return df.loc[~dup.fillna(False)].drop(columns="_key")


def clean(tx, acc, cfg):
    rep = CleanReport(rows_in=len(tx))
    df = _coerce_types(tx)

    # 1. rows missing something we cannot reconstruct
    n = len(df)
    df = df.dropna(subset=[c for c in REQUIRED if c != "amount"])
    rep.log("drop_missing_keys", n, len(df), "null txn_id / ts / account")

    # 2. accounts that are not in the master. happens with closed or
    #    inter-bank suspense accounts in a real extract.
    n = len(df)
    known = set(acc.account_id)
    df = df[df.src_account.isin(known) & df.dst_account.isin(known)]
    rep.log("drop_unknown_account", n, len(df))

    # 3. currency normalisation before anything numeric
    df = _to_base_currency(df, cfg)

    # 4. sign errors. these are a known debit/credit mapping bug, so recover
    #    them rather than throwing away real transactions.
    neg = (df.amount_inr < 0).sum()
    df.loc[df.amount_inr < 0, "amount_inr"] = df.loc[df.amount_inr < 0, "amount_inr"].abs()
    rep.log("fix_negative_amount", len(df) + int(neg), len(df), f"{neg} sign-flipped rows repaired")

    # 5. impute the amounts that are still missing, using the median for that
    #    channel. dropping them would bias the graph towards active accounts.
    miss = df.amount_inr.isna()
    if miss.any():
        med = df.groupby("channel")["amount_inr"].transform("median")
        df["amount_imputed"] = miss.astype(int)
        df["amount_inr"] = df.amount_inr.fillna(med).fillna(df.amount_inr.median())
    else:
        df["amount_imputed"] = 0
    rep.log("impute_amount", len(df), len(df), f"{int(miss.sum())} imputed from channel median")

    # 6. missing channel -> explicit category, not a guess
    df["channel"] = df["channel"].fillna("UNKNOWN")

    # 7. sub-rupee noise. penny tests and rounding artefacts, no signal.
    n = len(df)
    df = df[df.amount_inr >= cfg.cleaning.amount_floor]
    rep.log("drop_below_floor", n, len(df), f"< {cfg.cleaning.amount_floor} INR")

    # 8. timestamps outside the observation window
    n = len(df)
    lo, hi = df.ts.quantile(0.0), df.ts.quantile(0.9999)
    valid_hi = acc.opened_ts.max() + cfg.simulation.n_days * 86400 + 86400
    df = df[(df.ts >= acc.opened_ts.min()) & (df.ts <= valid_hi)]
    rep.log("drop_bad_timestamp", n, len(df), "future / pre-epoch rows")

    # 9. self transfers
    if cfg.cleaning.drop_self_loops:
        n = len(df)
        df = df[df.src_account != df.dst_account]
        rep.log("drop_self_loop", n, len(df))

    # 10. duplicates
    n = len(df)
    df = df.drop_duplicates(subset=["txn_id"])
    rep.log("drop_exact_duplicate", n, len(df), "same txn_id")
    n = len(df)
    df = _drop_near_duplicates(df)
    rep.log("drop_near_duplicate", n, len(df), "same pair+amount within 90s")

    # 11. winsorise the extreme tail instead of deleting it. a few genuine
    #     corporate transfers live up there and deleting them removes real
    #     edges from the graph.
    cap = df.amount_inr.quantile(cfg.cleaning.amount_cap_quantile)
    over = int((df.amount_inr > cap).sum())
    df["amount_capped"] = (df.amount_inr > cap).astype(int)
    df["amount_inr"] = df.amount_inr.clip(upper=cap)
    rep.log("winsorise_tail", len(df), len(df), f"{over} rows capped at {cap:,.0f}")

    df = df.sort_values("ts").reset_index(drop=True)
    rep.rows_out = len(df)
    return df, rep
