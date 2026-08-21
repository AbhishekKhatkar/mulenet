"""
Multi-bank transaction simulator.

Produces a raw, deliberately messy transaction dump plus an account master.
The mess (dupes, nulls, bad currencies, negative amounts) is intentional --
the cleaning stage in clean.py is supposed to deal with it, same as it would
have to on a real core-banking extract.

Ground truth (is_mule, ring_id) is written to the account master but must only
ever be used for evaluation. Nothing downstream trains on it.
"""

import numpy as np
import pandas as pd

SIM_START = 1735689600  # 2025-01-01 00:00:00 UTC
DAY = 86400

BANK_CODES = ["HDFC", "SBIN", "PYTM", "ICIC", "AXIS", "KOTK", "YESB", "IDFB"]
CHANNELS = ["UPI", "IMPS", "NEFT", "RTGS", "CARD"]
CHANNEL_P = [0.62, 0.18, 0.12, 0.02, 0.06]

# laundering shapes we plant. weights roughly follow what FIU typology notes describe
RING_TYPES = ["chain", "fan_in", "fan_out", "scatter_gather", "cycle"]
RING_TYPE_P = [0.30, 0.24, 0.18, 0.20, 0.08]


def _diurnal_offsets(rng, n):
    """seconds-within-day, biased towards waking hours but not zero at night"""
    hours = rng.choice(
        np.arange(24),
        size=n,
        p=_hour_weights(),
    )
    return hours * 3600 + rng.integers(0, 3600, size=n)


def _hour_weights():
    w = np.array(
        [0.6, 0.4, 0.3, 0.3, 0.4, 0.8, 1.6, 2.6, 3.6, 4.8, 5.4, 5.6,
         5.2, 4.6, 4.4, 4.6, 5.0, 5.6, 6.0, 5.6, 4.6, 3.4, 2.0, 1.2]
    )
    return w / w.sum()


def build_accounts(cfg, rng):
    n = cfg.simulation.n_accounts
    n_banks = min(cfg.simulation.n_banks, len(BANK_CODES))
    banks = BANK_CODES[:n_banks]

    # banks are not equal in size, mirrors the real skew where payments banks
    # hold a lot of low-value accounts
    share = rng.dirichlet(np.ones(n_banks) * 4.0)
    bank_idx = rng.choice(n_banks, size=n, p=share)

    kinds = rng.choice(
        ["personal", "merchant", "employer"],
        size=n,
        p=[1 - cfg.simulation.merchant_ratio - 0.01, cfg.simulation.merchant_ratio, 0.01],
    )

    # account age. most accounts predate the window, some are opened during it
    opened_day = np.where(
        rng.random(n) < 0.82,
        -rng.integers(30, 2200, size=n),
        rng.integers(0, cfg.simulation.n_days, size=n),
    )

    acc = pd.DataFrame(
        {
            "account_id": [f"{banks[b]}{i:07d}" for i, b in enumerate(bank_idx)],
            "bank": [banks[b] for b in bank_idx],
            "kind": kinds,
            "opened_ts": SIM_START + opened_day * DAY,
            "kyc_score": np.clip(rng.normal(0.78, 0.14, size=n), 0.05, 1.0).round(3),
            "is_mule": 0,
            "ring_id": -1,
        }
    )
    return acc


def _social_graph(rng, personal_idx, k=8):
    """each personal account keeps a small set of regular p2p counterparties"""
    n = len(personal_idx)
    peers = rng.integers(0, n, size=(n, k))
    return personal_idx[peers]


def normal_traffic(cfg, acc, rng):
    n_days = cfg.simulation.n_days
    idx = np.arange(len(acc))
    personal = idx[acc.kind.values == "personal"]
    merchants = idx[acc.kind.values == "merchant"]
    employers = idx[acc.kind.values == "employer"]

    # merchant popularity is heavy tailed, a handful of merchants take most volume
    m_pop = rng.pareto(1.4, size=len(merchants)) + 1.0
    m_pop = m_pop / m_pop.sum()

    frames = []

    # --- retail spending -------------------------------------------------
    n_retail = int(len(personal) * n_days * 0.34)
    src = rng.choice(personal, size=n_retail)
    dst = rng.choice(merchants, size=n_retail, p=m_pop)
    day = rng.integers(0, n_days, size=n_retail)
    amt = np.round(rng.lognormal(5.9, 1.05, size=n_retail), 2)
    frames.append(_frame(src, dst, day, amt, rng, n_retail))

    # --- salary credits --------------------------------------------------
    pay_days = np.arange(0, n_days, 30) + 1
    for d in pay_days:
        n_pay = int(len(personal) * 0.55)
        who = rng.choice(personal, size=n_pay, replace=False)
        emp = rng.choice(employers, size=n_pay)
        amt = np.round(rng.lognormal(10.4, 0.45, size=n_pay), 2)
        day = np.full(n_pay, d) + rng.integers(0, 2, size=n_pay)
        frames.append(_frame(emp, who, day, amt, rng, n_pay, channel="NEFT"))

    # --- p2p between regulars -------------------------------------------
    circle = _social_graph(rng, personal)
    n_p2p = int(len(personal) * n_days * 0.09)
    pick = rng.integers(0, len(personal), size=n_p2p)
    src = personal[pick]
    dst = circle[pick, rng.integers(0, circle.shape[1], size=n_p2p)]
    day = rng.integers(0, n_days, size=n_p2p)
    amt = np.round(rng.lognormal(7.1, 0.9, size=n_p2p), 2)
    frames.append(_frame(src, dst, day, amt, rng, n_p2p))

    # --- occasional large legitimate transfers ---------------------------
    # rent deposits, second-hand vehicle sales, family transfers. without these
    # the detector can separate mules on amount alone, which is not the problem
    # we are trying to solve.
    n_big = int(len(personal) * 0.30)
    src = rng.choice(personal, size=n_big)
    dst = rng.choice(personal, size=n_big)
    day = rng.integers(0, n_days, size=n_big)
    amt = np.round(rng.lognormal(11.3, 0.75, size=n_big), 2)
    frames.append(_frame(src, dst, day, amt, rng, n_big, channel="IMPS"))

    # a minority of ordinary accounts genuinely run hot for a few days
    # (wedding, festival collection, small unregistered trader)
    n_hot = int(len(personal) * 0.02)
    hot = rng.choice(personal, size=n_hot, replace=False)
    for h in hot:
        d0 = int(rng.integers(0, n_days - 2))
        k = int(rng.integers(15, 60))
        peers = rng.choice(personal, size=k)
        a = np.round(rng.lognormal(9.6, 0.6, size=k), 2)
        frames.append(_frame(peers, np.full(k, h), np.full(k, d0), a, rng, k))

    tx = pd.concat(frames, ignore_index=True)
    tx = tx[tx.src_idx != tx.dst_idx]
    return tx


def _frame(src, dst, day, amt, rng, n, channel=None):
    ts = SIM_START + day * DAY + _diurnal_offsets(rng, n)
    ch = (
        np.full(n, channel)
        if channel
        else rng.choice(CHANNELS, size=n, p=CHANNEL_P)
    )
    return pd.DataFrame(
        {"src_idx": src, "dst_idx": dst, "ts": ts, "amount": amt, "channel": ch}
    )


def plant_rings(cfg, acc, rng):
    """
    Inject laundering rings. Returns the mule transactions and marks the
    participating accounts in `acc` in place.
    """
    sim = cfg.simulation
    idx = np.arange(len(acc))
    personal = idx[acc.kind.values == "personal"]
    merchants = idx[acc.kind.values == "merchant"]

    # mules are usually recently opened accounts, so weight the draw that way
    age = (SIM_START - acc.opened_ts.values[personal]) / DAY
    w = 1.0 / np.sqrt(np.clip(age, 1, None) + 30)
    w = w / w.sum()

    rows = []
    used = set()
    ring_id = 0

    for _ in range(sim.n_rings):
        size = int(rng.integers(sim.ring_size_min, sim.ring_size_max + 1))
        cand = rng.choice(personal, size=size * 3, replace=False, p=w)
        mules = [c for c in cand if c not in used][:size]
        if len(mules) < 3:
            continue
        for m in mules:
            used.add(m)

        rtype = rng.choice(RING_TYPES, p=RING_TYPE_P)
        start_day = int(rng.integers(3, sim.n_days - 3))
        t0 = SIM_START + start_day * DAY + int(rng.integers(0, DAY))

        # victims are ordinary accounts outside the ring. amounts are chosen to
        # sit inside the ordinary salary/transfer band -- operators structure
        # deliberately, so value alone must not give the ring away.
        n_vic = int(rng.integers(3, 9))
        victims = rng.choice([p for p in personal if p not in used], size=n_vic, replace=False)
        pot = np.round(rng.lognormal(10.2, 0.55, size=n_vic), 2)

        rows += _emit_ring(rtype, mules, victims, pot, t0, merchants, rng, sim)

        acc.loc[mules, "is_mule"] = 1
        acc.loc[mules, "ring_id"] = ring_id
        ring_id += 1

    tx = pd.DataFrame(rows, columns=["src_idx", "dst_idx", "ts", "amount", "channel"])
    return tx


def _hop(rng):
    """holding time between receiving and forwarding. mules move fast."""
    return int(rng.gamma(2.0, 90.0)) + 20  # seconds, median ~3 min


UPI_CAP = 100000.0  # per-transaction P2P ceiling operators structure around


def _structured(amount, rng):
    """
    Break a forward into transfers that individually look unremarkable.
    Real operators do this to stay under per-transaction limits and reporting
    thresholds, and it is the reason amount-based rules do not work.
    """
    if amount <= UPI_CAP * 0.9:
        return [round(amount, 2)]
    n = int(np.ceil(amount / (UPI_CAP * float(rng.uniform(0.45, 0.85)))))
    w = rng.dirichlet(np.ones(n) * 6.0)
    parts = np.round(amount * w, 2)
    return [float(p) for p in parts if p > 100]


def _forward(out, src, dst, amount, t, rng, commission=(0.0, 0.0)):
    """
    Move `amount` from src to dst, minus the mule's cut, structured into
    however many transfers it takes. Returns the amount that landed and the
    timestamp of the last leg.
    """
    keep = float(rng.uniform(*commission))
    amount = amount * (1.0 - keep)
    tt = t
    landed = 0.0
    for p in _structured(amount, rng):
        tt += _hop(rng)
        out.append((src, dst, tt, round(p, 2), _ch(rng, p)))
        landed += p
    return landed, tt


def _emit_ring(rtype, mules, victims, pot, t0, merchants, rng, sim):
    out = []
    entry = mules[0]
    exits = mules[-1]
    cut = (0.02, 0.08)  # mule keeps a commission at each hop

    # victims fund the entry account, spread over a few hours rather than
    # all at once
    t = t0
    for v, p in zip(victims, pot):
        t += int(rng.gamma(2.0, 900.0)) + 60
        for part in _structured(float(p), rng):
            t += int(rng.gamma(1.5, 60.0)) + 15
            out.append((v, entry, t, round(part, 2), _ch(rng, part)))

    total = float(pot.sum())
    cash_out = rng.choice(merchants, size=max(2, len(mules) // 2))

    if rtype == "chain":
        cur, amt, tt = entry, total, t
        for nxt in mules[1:]:
            amt, tt = _forward(out, cur, nxt, amt, tt, rng, cut)
            cur = nxt
        for c in cash_out:
            _forward(out, cur, c, amt / len(cash_out), tt, rng)

    elif rtype == "fan_out":
        tt, amt = t, total
        for m in mules[1:]:
            got, tt2 = _forward(out, entry, m, amt / (len(mules) - 1), tt, rng, cut)
            _forward(out, m, rng.choice(cash_out), got, tt2, rng, cut)
            tt = tt2

    elif rtype == "fan_in":
        tt = t
        for m in mules[:-1]:
            _, tt = _forward(out, m, exits, total / (len(mules) - 1), tt, rng, cut)
        _forward(out, exits, rng.choice(cash_out), total * 0.94, tt, rng)

    elif rtype == "scatter_gather":
        mid = mules[1:-1] or mules[1:]
        tt = t
        got = {}
        for m in mid:
            got[m], tt = _forward(out, entry, m, total / len(mid), tt, rng, cut)
        for m in mid:
            _, tt = _forward(out, m, exits, got[m], tt, rng, cut)
        _forward(out, exits, rng.choice(cash_out), total * 0.88, tt, rng)

    else:  # cycle
        cur, amt, tt = entry, total, t
        for nxt in mules[1:] + [entry]:
            amt, tt = _forward(out, cur, nxt, amt, tt, rng, cut)
            cur = nxt
        _forward(out, entry, rng.choice(cash_out), amt, tt, rng)

    return out


def _ch(rng, amt):
    if amt >= 200000:
        return "RTGS" if rng.random() < 0.4 else "IMPS"
    return "UPI" if rng.random() < 0.7 else "IMPS"


def add_dirt(cfg, tx, rng):
    """
    Make the extract look like something that actually came out of a bank.
    Everything added here is recoverable or droppable by clean.py.
    """
    d = cfg.simulation.dirt
    tx = tx.copy()
    tx["currency"] = "INR"

    n = len(tx)

    # a slice of the file is reported in foreign currency
    k = int(n * d.bad_currency_rate)
    if k:
        sel = rng.choice(n, size=k, replace=False)
        cur = rng.choice(["USD", "EUR", "AED"], size=k)
        tx.loc[tx.index[sel], "currency"] = cur
        fx = {"USD": 87.4, "EUR": 94.1, "AED": 23.8}
        tx.loc[tx.index[sel], "amount"] = (
            tx.loc[tx.index[sel], "amount"].values / np.array([fx[c] for c in cur])
        ).round(2)

    # duplicated rows from a re-run of the extract job. about half come back
    # with the original txn_id (a straight double load) and half with a fresh
    # one (a retried batch), which is why clean.py needs two separate rules.
    k = int(n * d.duplicate_rate)
    if k:
        dup = tx.iloc[rng.choice(n, size=k, replace=False)].copy()
        retried = rng.random(k) < 0.5
        dup.loc[retried, "txn_id"] = [
            f"R{i:08d}" for i in range(int(retried.sum()))
        ]
        tx = pd.concat([tx, dup], ignore_index=True)

    # nulls in optional columns
    k = int(len(tx) * d.null_rate)
    if k:
        sel = rng.choice(len(tx), size=k, replace=False)
        col = rng.choice(["channel", "amount"], size=k, p=[0.7, 0.3])
        for i, c in zip(sel, col):
            tx.iat[i, tx.columns.get_loc(c)] = np.nan

    # sign errors from a debit/credit mapping bug
    k = int(len(tx) * d.negative_amount_rate)
    if k:
        sel = rng.choice(len(tx), size=k, replace=False)
        tx.loc[tx.index[sel], "amount"] = -tx.loc[tx.index[sel], "amount"].abs()

    # timestamps in the future, classic timezone/epoch mix-up
    k = int(len(tx) * d.future_timestamp_rate)
    if k:
        sel = rng.choice(len(tx), size=k, replace=False)
        tx.loc[tx.index[sel], "ts"] = tx.loc[tx.index[sel], "ts"] + 400 * DAY

    # counterparty missing entirely, or pointing at an internal suspense
    # account that never appears in the customer master
    k = int(len(tx) * d.orphan_rate)
    if k:
        sel = rng.choice(len(tx), size=k, replace=False)
        half = len(sel) // 2
        tx.loc[tx.index[sel[:half]], "dst_account"] = np.nan
        tx.loc[tx.index[sel[half:]], "dst_account"] = [
            f"SUSPENSE{i:05d}" for i in range(len(sel) - half)
        ]

    # penny tests and rounding artefacts
    k = int(len(tx) * d.penny_rate)
    if k:
        sel = rng.choice(len(tx), size=k, replace=False)
        tx.loc[tx.index[sel], "amount"] = np.round(rng.uniform(0.01, 0.99, size=k), 2)

    return tx.sample(frac=1.0, random_state=1).reset_index(drop=True)


def run(cfg):
    rng = np.random.default_rng(cfg.simulation.seed)

    acc = build_accounts(cfg, rng)
    normal = normal_traffic(cfg, acc, rng)
    mule = plant_rings(cfg, acc, rng)

    normal["label"] = 0
    mule["label"] = 1
    tx = pd.concat([normal, mule], ignore_index=True)

    # ids are assigned before the mess is added, so a duplicated row really
    # does carry a duplicated id
    ids = acc.account_id.values
    tx["src_account"] = ids[tx.src_idx.values.astype(int)]
    tx["dst_account"] = ids[tx.dst_idx.values.astype(int)]
    tx["txn_id"] = [f"T{i:09d}" for i in range(len(tx))]
    tx = tx.drop(columns=["src_idx", "dst_idx"])

    tx = add_dirt(cfg, tx, rng)
    tx = tx[["txn_id", "ts", "src_account", "dst_account", "amount", "currency", "channel", "label"]]

    return acc, tx
