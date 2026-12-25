# NobitexTrader

Machine-learning trading pipeline for **USDT/IRT on Nobitex** (15-minute candles), with a paper-trading bot, and a post-mortem of why it lost money.

> **Status:** the strategy is **not profitable** and stays offline. Paper trading (May to June 2026, 454 trades) lost about 0.5% per trade, and fees were 95% of that loss. Before fees it made roughly nothing.
> The root causes are documented in **[POSTMORTEM.md](POSTMORTEM.md)**. Each fix is a separate commit with its effect measured. One action item is open, an exposure cap, because it only matters for a new live run.
> The code state that was paper traded is tagged [`v0-as-run`](../../tree/v0-as-run).

## Key findings

1. The backtest charged 0.05% per trade; the paper wallet charged 0.25% per side. Costs were 10x too low. Fixing this alone moved the backtest win rate from 53% to 18%, the paper win rate.
2. Triple-barrier labels ignored costs: a 2 x ATR take-profit (about 0.3% to 1.2%) often did not cover a 0.5% round trip. For 75% of the candles labelled as a profit it could not.
3. Training/serving skew: 29 of the 45 model features were constants in live trading. Replaying the live features cut the signals from 14.9 to 1.7 per day, and the entries were no better than random ones.
4. Look-ahead bias: pivot-based features were placed 5 to 10 bars before they could be known. Removing it cut the model's edge over random entry by about a fifth.
5. The test set was used for hyperparameter tuning and early stopping. A separate validation set cut the edge by about another fifth.
6. After the fixes, and with labels wide enough to cover the fee, the model still beats random entry in walk-forward tests over five periods. It adds only 0.1% to 0.2% per trade, though, and a taker round trip costs 0.5%.

## Pipeline

```
MetaTrader / Nobitex candles
  -> episodes (split at gaps > 12h), gap and calendar features      src/feature_engeneering.py
  -> RSI, EMA, ATR, pivots, regular/hidden divergences             src/indicators.py
  -> triple-barrier labels (TP 2 ATR, SL 1 ATR, 48 bars)          src/trade.py
  -> LightGBM + Optuna, threshold analysis, walk-forward helper    src/model.py
  -> concurrent-position backtest with MT5-style report            src/trade.py
  -> paper-trading bot on Nobitex candles                          live_trade/
```

## Layout

| Path | Content |
|---|---|
| `src/main.py` | Training and backtest entry point |
| `src/commons/get_data.py` | Download full candle history from the Nobitex UDF API |
| `src/features.py` | Feature pipeline shared by training and the live bot |
| `src/indicators.py`, `src/feature_engeneering.py` | Feature engineering |
| `src/model.py` | LightGBM training, Optuna search, threshold analysis, walk-forward validation |
| `src/trade.py` | Triple-barrier labelling and backtest |
| `src/baseline.py` | Random-entry baseline (permutation test) for the backtest |
| `src/analysis/` | Scripts behind the post-mortem's numbers: paper PnL split into price moves and fees, live feature replay, label costs and grid, walk-forward |
| `results/` | Wallet records of the two paper-trading runs |
| `tests/` | Look-ahead (truncation) and window-parity tests |
| `live_trade/` | Data fetcher, live feature engineering, paper wallet, trading loop |

## Running

Requires Python 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python src/commons/get_data.py   # downloads Nobitex history into data/
uv run python src/main.py               # expects a MetaTrader export at data/USDTIRT/meta-trader/USDTIRT-15.csv
uv run python src/analysis/paper_pnl.py # fees and price moves in the paper loss, from results/
uv run mlflow ui --workers 1            # one record per main.py run: http://127.0.0.1:5000, Model training, usdtirt-15m
uv run pytest -q
```

Data files and trained models are not part of the repository. `paper_pnl.py` and the tests run on a fresh clone without them.

## Author

Amir Rastegar. Feedback on the post-mortem is welcome via issues.
