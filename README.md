# NobitexTrader

Machine-learning trading pipeline for **USDT/IRT on Nobitex** (15-minute candles), with a paper-trading bot, and a post-mortem of why it lost money.

> **Status:** the strategy is **not profitable** and stays offline. Paper trading (May to June 2026, 454 trades) lost about 0.5% per trade, almost exactly the round-trip fee, so its gross edge was about zero.
> The root causes are documented in **[POSTMORTEM.md](POSTMORTEM.md)**. Fixes are tracked as action items there and land as separate commits.
> The code state that was paper traded is tagged [`v0-as-run`](../../tree/v0-as-run).

## Key findings

1. The backtest charged 0.05% per trade; the paper wallet charged 0.25% per side. Costs were 10x too low.
2. Triple-barrier labels ignored costs: a 2 x ATR take-profit (about 0.3% to 1.2%) often did not cover a 0.5% round trip.
3. Training/serving skew: 29 of the 45 model features were constants in live trading.
4. Look-ahead bias: pivot-based features were placed 5 to 10 bars before they could be known.
5. The test set was used for hyperparameter tuning and early stopping.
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
| `src/analysis/` | Scripts behind the post-mortem's numbers: live feature replay, label costs and grid, walk-forward |
| `results/` | Wallet records of the two paper-trading runs |
| `tests/` | Look-ahead (truncation) and window-parity tests |
| `live_trade/` | Data fetcher, live feature engineering, paper wallet, trading loop |

## Running

Requires Python 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python src/commons/get_data.py   # downloads Nobitex history into data/
uv run python src/main.py               # expects a MetaTrader export at data/USDTIRT/meta-trader/USDTIRT-15.csv
uv run mlflow ui --workers 1            # one record per main.py run: http://127.0.0.1:5000, Model training, usdtirt-15m
uv run pytest -q
```

Data files and trained models are not part of the repository. The wallet records of the paper runs are in `results/`.

## Author

Amir Rastegar. Feedback on the post-mortem is welcome via issues.
