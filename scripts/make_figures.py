"""
Figures for the report.

    python scripts/make_figures.py

Reads artifacts/ and data/processed/ from the last run and writes PNGs to
artifacts/figures/. Nothing here retrains anything.
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mulenet import config  # noqa: E402

plt.rcParams.update({
    "figure.dpi": 130,
    "font.size": 9,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

BLUE, GREY, RED = "#2b6cb0", "#8a949f", "#c53030"


def fig_cleaning(art, out):
    df = pd.read_csv(art / "cleaning_report.csv")
    df = df[df.removed > 0].sort_values("removed")
    if df.empty:
        return
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.barh(df.step, df.removed, color=BLUE)
    for i, (v, s) in enumerate(zip(df.removed, df.step)):
        ax.text(v, i, f" {v:,}", va="center", fontsize=8)
    ax.set_xlabel("rows removed")
    ax.set_title("Cleaning: what came out of the raw extract")
    fig.tight_layout()
    fig.savefig(out / "cleaning.png")
    plt.close(fig)


def fig_results(art, out):
    df = pd.read_csv(art / "results.csv")
    keep = ["typology rule only", "siloed (no sharing)", "MuleNet (federated)",
            "centralised (pooled)"]
    df = df[df.model.isin(keep)].set_index("model").reindex(keep).dropna(how="all")

    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    x = np.arange(len(df))
    w = 0.38
    ax.bar(x - w / 2, df.pr_auc, w, label="PR-AUC", color=BLUE)
    ax.bar(x + w / 2, df["recall@1%fpr"], w, label="recall @1% FPR", color=GREY)
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace(" (", "\n(") for m in df.index], fontsize=8)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False)
    ax.set_title("Detection quality (same inference view, different training)")
    fig.tight_layout()
    fig.savefig(out / "results.png")
    plt.close(fig)


def fig_per_bank(art, out):
    df = pd.read_csv(art / "results.csv")
    solo = df[df.model.str.startswith("solo:")].copy()
    if solo.empty:
        return
    solo["bank"] = solo.model.str.split(":").str[-1]
    fed = df[df.model == "MuleNet (federated)"].pr_auc.iloc[0]

    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    x = np.arange(len(solo))
    ax.bar(x, solo.pr_auc, 0.55, color=GREY, label="bank alone")
    ax.axhline(fed, color=BLUE, lw=1.6, ls="--", label="federated (population)")
    ax.set_xticks(x)
    ax.set_xticklabels(solo.bank)
    ax.set_ylabel("PR-AUC")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Each bank on its own vs the shared model")
    fig.tight_layout()
    fig.savefig(out / "per_bank.png")
    plt.close(fig)


def fig_federated(art, out):
    df = pd.read_csv(art / "federated_transcript.csv")
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    ax.plot(df["round"], df.mean_client_loss, color=BLUE, lw=1.8)
    ax.set_xlabel("federated round")
    ax.set_ylabel("mean client loss")
    ax.set_title(
        f"Federated training · {int(df.weights_exchanged.iloc[0]):,} floats/round, "
        f"{int(df.records_exchanged.sum())} customer records"
    )
    fig.tight_layout()
    fig.savefig(out / "federated.png")
    plt.close(fig)


def fig_feature_separation(proc, raw, out):
    feats = pd.read_parquet(proc / "features.parquet")
    acc = pd.read_csv(raw / "accounts.csv")
    y = acc.set_index("account_id").is_mule.reindex(feats.index).fillna(0).values.astype(int)

    cols = ["ft_total", "n_fast_out_1h", "ft_balance_at_max", "account_age_days"]
    cols = [c for c in cols if c in feats.columns]
    fig, axes = plt.subplots(1, len(cols), figsize=(3.0 * len(cols), 2.9))
    for ax, c in zip(np.atleast_1d(axes), cols):
        a = feats[c].values[y == 0]
        b = feats[c].values[y == 1]
        lo, hi = np.percentile(np.concatenate([a, b]), [1, 99])
        bins = np.linspace(lo, hi, 40)
        ax.hist(a, bins=bins, density=True, alpha=0.65, color=GREY, label="normal")
        ax.hist(b, bins=bins, density=True, alpha=0.65, color=RED, label="mule")
        ax.set_title(c, fontsize=9)
        ax.set_yticks([])
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Where mules separate from ordinary accounts", y=1.02, fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "feature_separation.png", bbox_inches="tight")
    plt.close(fig)


def fig_pr_curve(art, raw, out):
    sc = pd.read_csv(art / "scores.csv").set_index("account_id")
    acc = pd.read_csv(raw / "accounts.csv").set_index("account_id")
    y = acc.is_mule.reindex(sc.index).fillna(0).values.astype(int)

    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    for col, name, colour in [("risk", "MuleNet risk", BLUE),
                              ("head_prob", "PU head alone", GREY),
                              ("iso_score", "isolation forest alone", RED)]:
        if col not in sc:
            continue
        p, r, _ = precision_recall_curve(y, sc[col].values)
        ax.plot(r, p, label=name, lw=1.6, color=colour)
    ax.axhline(y.mean(), ls=":", color="k", lw=1, label=f"base rate ({y.mean():.1%})")
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Precision-recall")
    fig.tight_layout()
    fig.savefig(out / "pr_curve.png")
    plt.close(fig)


def fig_rings(art, out):
    df = pd.read_csv(art / "rings.csv")
    if df.empty:
        return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.9))
    a1.hist(df["size"], bins=15, color=BLUE)
    a1.set_xlabel("accounts in ring")
    a1.set_title("Ring sizes")
    counts = df.n_banks.value_counts().sort_index()
    a2.bar(counts.index.astype(str), counts.values, color=BLUE)
    a2.set_xlabel("banks spanned")
    a2.set_title("Cross-bank reach")
    fig.tight_layout()
    fig.savefig(out / "rings.png")
    plt.close(fig)


def main():
    cfg = config.load()
    root = Path(__file__).resolve().parents[1]
    art = root / cfg.paths["artifacts"]
    proc = root / cfg.paths["processed"]
    raw = root / cfg.paths["raw"]
    out = art / "figures"
    out.mkdir(parents=True, exist_ok=True)

    fig_cleaning(art, out)
    fig_results(art, out)
    fig_per_bank(art, out)
    fig_federated(art, out)
    fig_feature_separation(proc, raw, out)
    fig_pr_curve(art, raw, out)
    fig_rings(art, out)

    meta = json.loads((art / "meta.json").read_text())
    print(f"figures for run {meta['generated_at']} -> {out}")
    for p in sorted(out.glob("*.png")):
        print(f"  {p.name}")


if __name__ == "__main__":
    main()
