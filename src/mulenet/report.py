"""
Renders the evidence from explain.py into a case note.

Template based by default. An LLM can be dropped in behind `polish()` to
rewrite it, but the demo must not depend on a network call, so the template
output has to stand on its own.
"""

PHRASES = {
    "ft_total": "{value:,.0f} of throughput, i.e. money that arrived and left again inside the same 6h window",
    "ft_max": "{value:,.0f} moved through in a single 6h window",
    "ft_buckets": "{value:.0f} separate windows with heavy money in and money straight back out",
    "ft_balance_at_max": "in its busiest window {value:.0%} of everything received was forwarded on",
    "ft_rel": "peak throughput is {value:.0f}x this account's own normal daily volume",
    "ft_share_of_volume": "{value:.0%} of all activity on this account is pass-through",
    "n_fast_out_1h": "{value:.0f} transfers sent within an hour of receiving money",
    "n_fast_out_10m": "{value:.0f} transfers sent within ten minutes of receiving money",
    "fast_out_value": "{value:,.0f} forwarded within ten minutes of arriving",
    "burst_concentration": "{value:.0%} of all activity is concentrated in one 6h window",
    "hold_median": "median holding time of {value:.0f}s between money in and money out (population median {population_median:.0f}s)",
    "hold_min": "fastest forward of {value:.0f}s",
    "hold_p10": "10th percentile holding time of {value:.0f}s",
    "fast_forward_ratio": "{value:.0%} of debits leave within 10 minutes of a credit",
    "tight_passthrough_ratio": "{value:.0%} of debits match a recent credit at 80-102% of the amount",
    "tight_passthrough_n": "{value:.0f} tight pass-through pairs",
    "pass_through": "pass-through ratio of {value:.2f} (almost everything received is forwarded)",
    "peer_novelty_out": "{value:.0%} of outgoing transfers go to a first-time counterparty",
    "peer_novelty_in": "{value:.0%} of incoming transfers come from a first-time counterparty",
    "n_in_day_max": "up to {value:.0f} credits in a single day",
    "n_out_day_max": "up to {value:.0f} debits in a single day",
    "uniq_in_day_max": "credits from {value:.0f} distinct sources in one day",
    "uniq_out_day_max": "debits to {value:.0f} distinct destinations in one day",
    "account_age_days": "account is only {value:.0f} days old",
    "age_at_first_txn_days": "first transaction {value:.0f} days after opening",
    "night_ratio": "{value:.0%} of activity between midnight and 5am",
    "round_amount_ratio": "{value:.0%} of amounts are round numbers",
    "cross_bank_ratio": "{value:.0%} of counterparties are at other banks",
    "dormancy_break": "long dormancy followed by a burst of activity",
    "max_gap_days": "dormant for {value:.0f} days before reactivating",
    "benford_gap": "leading-digit distribution deviates from Benford by {value:.2f}",
    "cv_out": "outgoing amounts are unusually uniform" ,
    "kyc_score": "weak KYC score of {value:.2f}",
    "txn_per_active_day": "{value:.1f} transactions per active day",
    "amt_sum_in": "total credits of {value:,.0f}",
    "amt_sum_out": "total debits of {value:,.0f}",
}


def _band(risk):
    if risk >= 0.99:
        return "CRITICAL"
    if risk >= 0.97:
        return "HIGH"
    if risk >= 0.93:
        return "MEDIUM"
    return "LOW"


def _driver_line(d):
    tmpl = PHRASES.get(d["feature"])
    if tmpl is None:
        return f"{d['feature']} = {d['value']:,.2f} (median {d['population_median']:,.2f})"
    return tmpl.format(**d)


def render(case, ring_summary=None):
    st = case.get("structure", {})
    band = _band(case["risk"])

    lines = []
    lines.append(f"CASE NOTE  ·  {case['account_id']}  ·  {case['bank']}")
    lines.append("=" * 64)
    lines.append(f"Risk score : {case['risk']:.3f}  ({band})")
    lines.append(
        f"Components : model {case['head_prob']:.3f} · reconstruction {case['recon_err']:.3f} · feature-space {case['iso_score']:.3f}"
    )
    if st.get("cluster") is not None:
        lines.append(f"Ring       : cluster {st['cluster']}")
    lines.append("")

    lines.append("Why it was flagged")
    lines.append("-" * 64)
    if case["drivers"]:
        for d in case["drivers"]:
            lines.append(f"  - {_driver_line(d)}")
    else:
        lines.append("  - no single feature dominates; flagged on graph structure alone")
    lines.append("")

    lines.append("Network")
    lines.append("-" * 64)
    lines.append(
        f"  - {st.get('n_in_neighbours', 0)} distinct senders, "
        f"{st.get('n_out_neighbours', 0)} distinct recipients"
    )
    fn = st.get("flagged_neighbours", [])
    if fn:
        shown = ", ".join(fn[:6]) + (f" (+{len(fn) - 6} more)" if len(fn) > 6 else "")
        lines.append(
            f"  - {len(fn)} counterparties already flagged "
            f"({st.get('flagged_neighbour_share', 0):.0%} of the neighbourhood): {shown}"
        )
    if st.get("cross_bank"):
        lines.append(f"  - money crosses into {', '.join(st['cross_bank'])}")
    lines.append("")

    if ring_summary is not None and st.get("cluster") is not None:
        r = ring_summary[ring_summary.cluster == st["cluster"]]
        if len(r):
            r = r.iloc[0]
            lines.append("Ring")
            lines.append("-" * 64)
            lines.append(
                f"  - cluster {int(r.cluster)}: {int(r['size'])} accounts across "
                f"{int(r.n_banks)} banks ({r.banks})"
            )
            lines.append(f"  - mean risk {r.mean_risk:.3f}, {int(r.internal_edges)} internal transfers")
            lines.append("")

    lines.append("Recommended action")
    lines.append("-" * 64)
    lines.append(_action(band, st))
    lines.append("")
    lines.append(
        "Generated by MuleNet. Model output is decision support, not a decision; "
        "confirm against source records before any account action."
    )
    return "\n".join(lines)


def _action(band, st):
    cl = st.get("cluster")
    if band in ("CRITICAL", "HIGH"):
        if cl is not None:
            return (
                f"  Hold outgoing credit transfers on the full cluster {cl} pending review, "
                "pull 90 days of statements for every member, and prepare an STR."
            )
        return "  Hold outgoing credit transfers, pull 90 days of statements, prepare an STR."
    if band == "MEDIUM":
        return "  Queue for level-2 review within 24h. Re-run KYC and check device/IP overlap with flagged accounts."
    return "  Monitor. Re-score after 7 days of further activity."


def polish(text, client=None):
    """
    Hook for an LLM rewrite. Left unwired on purpose -- if the API is down
    mid-viva the template above is what gets shown.
    """
    if client is None:
        return text
    raise NotImplementedError("wire your LLM client here")
