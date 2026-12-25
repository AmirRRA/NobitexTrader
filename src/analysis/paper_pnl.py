"""
Roadmap 6.9: how much of the paper-trading loss came from the price moves, and how much from fees?

results/ holds the wallet records of the two paper runs (May to June 2026). For every closed trade
the wallet kept the money put in, the two prices and the profit after fees. Here that profit is
split into two parts (this is called PnL attribution):

  gross = what the price move alone earned
  fees  = what the wallet charged, 0.25% on entry and 0.25% on exit
  net   = gross - fees, the profit in the wallet record

All three are in IRT. The two *_pct columns are in percent of the money put in.

Run from the repo root:
    python src/analysis/paper_pnl.py
"""

import json
from pathlib import Path

import pandas as pd

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
RUNS = {"A": "paper_run_a.json", "B": "paper_run_b.json"}


def load_trades():
    """One row per closed trade: run, reason, entry_price, exit_price, invested, net."""
    rows = []
    for run, file_name in RUNS.items():
        wallet = json.loads((RESULTS_DIR / file_name).read_text(encoding="utf-8"))
        rows += [{"run": run, **event} for event in wallet["history"] if event["type"] == "SELL"]
    trades = pd.DataFrame(rows).rename(columns={"invested_irt": "invested", "pnl_irt": "net"})
    return trades[["run", "reason", "entry_price", "exit_price", "invested", "net"]]


def show(trades, column):
    """Print the totals of the trades, one row per value of `column`."""
    groups = trades.groupby(column)
    table = groups[["gross", "fees", "net"]].sum()
    table.insert(0, "closed", groups.size())
    table.insert(1, "winners", groups["net"].agg(lambda net: (net > 0).sum()))
    table["gross_pct"] = 100 * table["gross"] / groups["invested"].sum()
    table["net_pct"] = 100 * table["net"] / groups["invested"].sum()
    formats = {name: "{:,.0f}".format for name in ("gross", "fees", "net")}
    formats |= {name: "{:.3f}".format for name in ("gross_pct", "net_pct")}
    print()
    print(table.to_string(formatters=formats))


def main():
    trades = load_trades()

    # TODO 1 (you): what the price move alone earned on each trade, in IRT
    trades["gross"] = ...

    # TODO 2 (you): what the fees took from each trade, in IRT
    trades["fees"] = ...

    show(trades, "run")
    show(trades, "reason")

    # TODO 3 (you): which part of the total loss is fees? 0.4 means 40%
    fee_share = ...
    print(f"\nPart of the loss that is fees: {fee_share:.1%}")


if __name__ == "__main__":
    main()
