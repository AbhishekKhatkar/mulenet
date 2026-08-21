"""
Generate the raw multi-bank extract.

    python scripts/make_data.py

Writes data/raw/{accounts,transactions_raw}.csv. The transaction file is meant
to be messy; scripts/run_pipeline.py cleans it.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mulenet import config, simulate  # noqa: E402


def main():
    cfg = config.load()
    raw = config.resolve(cfg, "raw")

    acc, tx = simulate.run(cfg)

    acc.to_csv(raw / "accounts.csv", index=False)
    tx.to_csv(raw / "transactions_raw.csv", index=False)

    n_mule = int(acc.is_mule.sum())
    print(f"accounts     : {len(acc):,} across {acc.bank.nunique()} banks")
    print(f"  mules      : {n_mule:,} ({n_mule / len(acc):.2%}) in {acc.ring_id.max() + 1} rings")
    print(f"transactions : {len(tx):,}")
    print(f"  laundering : {int(tx.label.sum()):,} ({tx.label.mean():.3%})")
    print(f"  nulls      : {int(tx.isna().sum().sum()):,} cells")
    print(f"  non-INR    : {int((tx.currency != 'INR').sum()):,} rows")
    print(f"  negatives  : {int((tx.amount < 0).sum()):,} rows")
    print(f"\nwritten to {raw}")


if __name__ == "__main__":
    main()
