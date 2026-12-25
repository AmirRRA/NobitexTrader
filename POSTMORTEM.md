# Post-mortem: USDT/IRT ML strategy, backtest vs paper trading

| | |
|---|---|
| Status | Root causes identified and measured (section 3). After the fixes, and with labels wide enough to cover the fee, the model still picks better entries than chance, but by less than a round trip costs, so it stays offline. RC3 was measured by replaying the live feature code on the test episode; the paper period itself cannot be replayed (no 15-minute data for May-June 2026). |
| Code analysed | tag [`v0-as-run`](../../tree/v0-as-run) |
| Paper trading | 2026-05-15 to 2026-06-13, Nobitex USDT/IRT, 15-minute candles |
| Last updated | 2026-12-26 |

## 1. Summary

A LightGBM classifier with triple-barrier labels was trained on 15-minute USDT/IRT candles to predict long entries. Offline evaluation looked usable, so the model was paper traded against live Nobitex candles for about four weeks.

Paper trading lost money: 454 closed trades over two runs, with 82 winners (18%). Per trade, the realised loss was about 0.5%, which is almost exactly the round-trip trading fee. Before fees, the strategy made roughly nothing.

The gap between backtest and paper trading has five root causes. The backtest assumed costs 10 times lower than the paper wallet charged. The label rewarded moves that were too small to pay those costs. Features available offline were missing or different in live trading. Some offline features looked into the future. And the model was tuned on its own test set. Two smaller factors made it worse: the fill model and unlimited stacking of positions.

After the fixes, and with labels wide enough to cover the fee, the model was tested walk-forward over five periods. It still picks better entries than chance, but its choice adds only 0.1% to 0.2% per trade, and a round trip costs 0.5%. The model stays offline.

This is a blameless review. The aim is to explain the result with evidence and fix the process, not to defend or blame the strategy.

## 2. Setup

| Item | Value |
|---|---|
| Market | USDT/IRT spot, long only |
| Timeframe | 15 minutes |
| Training data | MetaTrader export of USDT/IRT 15m candles (`data/USDTIRT/meta-trader/USDTIRT-15.csv`). The source was not recorded; section 3 shows it is Nobitex data with timestamps in Tehran time (UTC+3:30) |
| Live data | Nobitex public UDF candles, last 300 bars per cycle (`live_trade/datafetcher.py`) |
| Features | 45: candle shape, log returns, RSI and EMA/ATR derivatives, pivot divergence flags, gap and calendar features |
| Label | Triple barrier: take-profit 2 x ATR(14), stop-loss 1 x ATR(14), time stop 48 bars (12 hours). Label 1 if the take-profit is hit first. |
| Model | LightGBM binary classifier, hyperparameters from Optuna, decision threshold 0.65 |
| Train/test split | By "episode" (continuous segments split at gaps over 12 hours): first 7 episodes train, the rest test |
| Backtest | `run_tbm_backtest_concurrent`: entry at next bar open, exit at the barrier price, fee 0.05% per trade |
| Paper wallet | 40,000,000 IRT, 1% of free balance per entry, fee 0.25% per side, TP/SL from the ATR of the last closed candle |

## 3. Expected vs realised

Paper-trading results from the wallet state files:

| Run | Period | Closed trades | Winners | Realised PnL (IRT) | Realised PnL / capital |
|---|---|---|---|---|---|
| A | 2026-05-15 to 2026-05-30 | 21 | 4 (19%) | -37,390 | -0.09% |
| B | 2026-05-30 to 2026-06-13 | 433 | 78 (18%) | -855,875 | -2.14% |

Run B ended with 13 positions still open. Run A used a decision threshold of 0.65. Run B's threshold was not recorded. A first recollection of 0.80 or 0.90 cannot be right, because run B produced 20 times more trades per day than run A; the owner now believes it was 0.50. The only surviving prediction log (`paper_trading.log`, 75 non-zero predictions on 2026-05-11 and 2026-05-12, before both runs) supports a lower threshold but not the full ratio: 27 predictions were at or above 0.50, 17 at or above 0.65, and none at or above 0.80. In that sample, lowering the threshold from 0.65 to 0.50 gives about 1.6 times more signals.

The re-run backtest below gives a better reference. On the test episode (106 days), the model signals about 15 times per day at 0.65, 33 at 0.55 and 45 at 0.50. Run B's 32 trades per day fit a threshold of about 0.50 to 0.55. Run A's 1.4 trades per day are about 10 times fewer than the backtest predicts at 0.65, so run A, not run B, is the outlier. The RC3 replay below explains it: the as-run live features give 1.7 signals per day on the test episode instead of 14.9. The comparison is approximate, because the backtest covers a different period.

Per trade, run B lost on average 1,977 IRT on stakes of about 325,000 to 400,000 IRT, or about **-0.5%**. The paper wallet charges 0.25% on entry and 0.25% on exit, so a round trip costs about **0.50%**. In other words, **the strategy's gross edge was about zero**, and the result is the fees.

### Where the paper loss came from (action item 9)

`src/analysis/paper_pnl.py` reads the wallet records in `results/` and splits the result of every closed trade into the price move and the fees:

| Run | Closed trades | Price moves (IRT) | Fees (IRT) | Net (IRT) |
|---|---|---|---|---|
| A | 21 | +4,401 | 41,791 | -37,390 |
| B | 433 | -47,636 | 808,238 | -855,875 |

| Exit | Closed trades | Winners after fees | Price move, average | Net, average |
|---|---|---|---|---|
| Take-profit | 139 | 76 | +0.59% | +0.09% |
| Stop-loss | 262 | 0 | -0.41% | -0.91% |
| Time stop | 53 | 6 | +0.27% | -0.23% |

- **Fees are 95% of the loss.** The price moves alone lost about 43,000 IRT, or 0.03% of the money traded. The fees took about 850,000 IRT, or 0.5%.
- **63 of the 139 take-profit exits lost money.** The price reached the target, but the target was closer than the round-trip fee (RC2).

### Backtest re-run with the paper wallet's costs (action item 1)

The original backtest report was not saved (section 6). The as-run code uses fixed LightGBM parameters and trains deterministically, so re-running it reproduces the model and its report. Test episode: 2026-01-12 to 2026-04-28 (ending two weeks before paper trading), threshold 0.65, 1,000 per trade on 10,000 capital.

| Backtest | Trades | Win rate | Net profit | Profit factor | Average per trade |
|---|---|---|---|---|---|
| As run: fee 0.05% per trade | 1,605 | 52.7% | +1,436 (+14.4%) | 1.61 | +0.09% |
| Fee 0.25% per side (commit `9a12e18`) | 1,605 | 17.8% | -5,788 (-57.9%) | 0.11 | -0.36% |
| Paper trading, run B (for reference) | 433 | 18.0% | | | about -0.5% |

- **The cost fix alone moves the backtest win rate from 53% to 18%, the paper win rate.** RC1 explains most of the gap between backtest and paper trading.
- **At least 547 of the 832 take-profit exits lose money after fees.** This measures RC2: two thirds of the trades labelled "profit" are losers.
- The change was predicted before the run: 1,605 trades times about 4.5 of extra fees each gives -7,200. The measured change was -7,224.
- The backtest still shows a gross edge of about +0.14% per trade, while paper trading showed about zero. The remaining gap is consistent with RC3, RC4 and the fill model, and is measured by the later action items.
- Over the test episode USDT/IRT rose 16.2% (buy and hold, before fees). A long-only strategy collects part of this drift, so the model was compared with random entries (commit `a3c6076`): the model's signals were shuffled 100 times, keeping the same number of trades, barriers and period. Random entries made **+0.032%** gross per trade (std 0.010%), which is the drift. The model made **+0.139%**, and none of the 100 random runs reached it (about 10 standard deviations above the random mean).
- So in the backtest the model's entry timing is far better than chance, while in paper trading its gross edge was about zero. RC4 (look-ahead) and RC5 (test set used for early stopping and tuning) inflate the backtest; RC3 (serving skew) removes the signal live. Re-running this baseline after each fix measures how much of the timing edge each cause explains (action items 3 to 6).
- Even taken at face value, +0.139% gross per trade is far below the 0.5% round-trip cost.

### Look-ahead fix (action items 3 and 4)

Commit `ab5621f` stores each pivot at the bar where it is confirmed, with the price and RSI of the pivot bar, and removes the compensating shift. A truncation test (features computed on data cut at bar t must equal the full-data features before t) failed on the old code and passes on the new one. The model was retrained with the same parameters:

| Test episode, threshold 0.65 | Before | After |
|---|---|---|
| ROC-AUC | 0.632 | 0.613 |
| Trades | 1,605 | 1,479 |
| Gross return per trade | +0.139% | +0.116% |
| Above random entries (+0.032%) | +0.107% | +0.084% |

Removing the look-ahead cut the backtest's timing edge over random entries by about a fifth. The rest, still about 8 standard deviations above random, is not explained by RC4. It is still measured on a test set that chose the early-stopping round (RC5), and it still has to survive RC3.

### Validation set and purge (action item 5, first part)

Commit `b8cede4` splits the pre-test rows in time order: the last 20% become a validation set for early stopping and the threshold table, and the test episode is only scored. The last 48 rows before each boundary are dropped (purge), because their triple-barrier labels look into the next set.

| Test episode, threshold 0.65 | Test used for selection | Validation + purge |
|---|---|---|
| ROC-AUC on test | 0.613 | 0.599 (validation: 0.638) |
| Trades | 1,479 | 1,633 |
| Gross return per trade | +0.116% | +0.098% |
| Above random entries (+0.032%) | +0.084% | +0.066% |

Summary of the backtest's timing edge over random entries:

| Stage | Edge per trade |
|---|---|
| As run | +0.107% |
| Look-ahead fixed (RC4) | +0.084% |
| Validation set and purge (RC5) | +0.066% |
| Window-dependent gap counters dropped (RC3) | +0.076% |

RC4 and RC5 together explain about 40% of the backtest edge. The rest is still about 6 standard deviations above random entries. The LightGBM hyperparameters were originally tuned on the test set and have not been re-tuned, and the result covers a single test period; walk-forward validation is the second part of action item 5.

Paper trading on Nobitex showed a gross edge of about zero. With RC4 and RC5 measured, the remaining explanations were RC3 (live features) and a change of market (training data from another source). Action item 6 tests both; the data-source check below rules out the second.

### Shared feature pipeline and window parity (action item 6, first part)

Commit `e80125d` makes training and the live bot build features through one function (`src/features.py`), so the six zero-filled live features of RC3 are now computed, and a feature the model expects but the pipeline does not produce raises an error instead of becoming 0. A window-parity test (commit `b16c94f`) compares the last row's model features computed from the full history with those computed from only the last W candles, as the live bot does. RSI and EMA features differ by less than 0.00001 with a 300-candle window, but `candles_since_gap` counts from the start of the data: it reaches about 18,000 in training and never exceeds about 276 live. `gap_distance_norm` is the same counter through `tanh`. Both were removed from the model (45 to 43 features):

| Test episode, threshold 0.65 | 45 features | 43 features |
|---|---|---|
| ROC-AUC on test | 0.599 (validation 0.638) | 0.605 (validation 0.635) |
| Trades | 1,633 | 1,253 |
| Gross return per trade | +0.098% | +0.107% |
| Above random entries | +0.066% | +0.076% |

The counter acted as a clock: it told the model where in an episode a bar was, which does not carry over to a new period.

### Training data source and clock (action item 6, second part)

The training data was assumed to come from a forex broker's MetaTrader server. `src/analysis/align_sources.py` (commit `10446b2`) compares it with Nobitex 15m candles from the archive (2026-04-21 to 2026-04-28, 671 candles, unix timestamps in UTC), which overlap the export's last week. It correlates 15m log returns over clock shifts of -8 to +8 hours in 15-minute steps, then compares closes at the best shift. Returns are used instead of prices because two trending price series correlate at almost any shift, while 15m returns have almost no autocorrelation.

| Measure | Result |
|---|---|
| Best shift (export clock minus UTC) | +3.5 hours |
| Return correlation at the best shift | 1.000 (670 returns) |
| Largest absolute correlation at any other shift | 0.13 |
| Identical closes at the best shift | 99.85% of 671 candles (largest difference 0.03%) |

The export is Nobitex's own price series with timestamps in Tehran time (UTC+3:30), not a broker's quote stream. The live bot also converts Nobitex timestamps to Tehran time (`live_trade/datafetcher.py`), so the clock is the same in training and live. A change of market does not explain the paper result.

Correction (2026-12-21): an earlier version of this section concluded that the calendar features (`hour`, `day_of_week`, `is_weekend`) match between training and live. Only the clock matches. The as-run bot never computed these features and fed 0 for all three (RC3 item 1), as the replay below shows. Since commit `e80125d` the live bot computes them through the shared pipeline.

### Replay of the as-run live features (action item 6, third part)

The paper period cannot be replayed: the MetaTrader source no longer lists USDT/IRT, and the Nobitex API serves 15-minute candles only for the last 7 days. RC3 does not need the paper period, though. The deployed model (`data/deployed/`, 45 features, the model paper traded in May-June) was run on the test episode with two feature sets built from the same candles (`src/analysis/rc3_*.py`):

- **(a) training features**: the features the model was trained and backtested on.
- **(b) as-run live features**: the frozen v0 live code (`src/analysis/v0/`) on a rolling 300-candle window, predicting on the last closed candle, as the bot did.

10,160 of the 10,179 test candles were replayed; the other 19 (filler rows without a raw candle, or the edge of the data) get no live signal. Threshold 0.65.

| | (a) Training features | (b) As-run live features | Paper run A |
|---|---|---|---|
| Signals per day | 14.9 | 1.7 | 1.4 |
| Median predicted probability | 0.487 | 0.428 | |

The live features alone explain the drop from about 15 signals per day to the paper bot's 1.4. A per-feature comparison found the broken features:

| Feature group | Training | As-run live |
|---|---|---|
| Gap counters (`candles_since_gap`, `gap_distance_norm`) | computed from the start of the data | always 0 |
| Calendar (`hour`, `day_of_week`, `is_weekend`) | computed | always 0: every candle looked like Monday 00:00 |
| Divergence values (3 features) | NaN in about 90% of rows (no divergence) | NaN filled with 0; different where training has a value |
| Divergence flags (20 features) | rare events | rare events at different candles (training pivots used look-ahead, RC4) |
| RSI, ATR, EMA, log returns | | equal or nearly equal |

Ablation measured each group's effect on the signal count, in both directions:

| Feature group | Fix one group in (b): share of the gap recovered | Break one group in (a): share of the gap lost |
|---|---|---|
| Gap counters | 1.92 | 0.87 |
| Calendar | 0.09 | -0.94 |
| Divergence values | -0.01 | 0.02 |
| Divergence flags | 0.01 | 0.03 |
| All four groups | 1.00 | 1.00 |

- **The gap counters cause most of the drop.** They count candles from the start of the data, so a 300-candle window cannot compute them (section 3, window parity). Zeroing them alone cuts the signals by 87%.
- **The zeroed calendar pushes the other way.** "Monday 00:00" raises the predicted probability and partly hides the gap effect. The effects are not additive (trees and a threshold).
- **The divergence features do not change the signal count**, in either direction.
- By LightGBM split count, the bot zero-filled the model's 1st (`candles_since_gap`, 556 splits), 2nd (`hour`, 306) and 4th (`day_of_week`, 262) most used features. A counter of candles since the last data gap as the top feature is itself a red flag: it encodes when a bar is, not what the market is doing.

Both signal sets through the v0 backtest (TP 2 ATR, SL 1 ATR, 48 bars) and the random-entry baseline (100 shuffles of the signal column, gross):

| Signals | Fee per side | Trades | Win rate | Avg return per trade | Profit factor |
|---|---|---|---|---|---|
| (a) Training | 0 | 1,605 | 52.8% | +0.139% | 2.14 |
| (a) Training | 0.25% | 1,605 | 17.8% | -0.36% | 0.11 |
| (b) As-run live | 0 | 177 | 38.4% | +0.030% | 1.16 |
| (b) As-run live | 0.25% | 177 | 22.6% | -0.47% | 0.10 |

| Signals | Model, gross | Random entries, mean (std) | Random runs at or above the model | Model vs random |
|---|---|---|---|---|
| (a) Training | +0.139% | +0.032% (0.010%) | 0 of 100 | +10.9 sd |
| (b) As-run live | +0.030% | +0.031% (0.030%) | 51 of 100 | -0.04 sd |

- **The serving skew removed the model's entire timing edge.** With the training features the entries are about 11 standard deviations better than random. With the as-run live features they are indistinguishable from random entries, which matches paper trading's gross edge of about zero.
- **Fixing the skew alone would not have made the strategy profitable.** Even with correct features, the gross edge of +0.139% per trade is far below the 0.5% round-trip cost: statistically significant, economically not. That is RC1 and RC2, and it is why action item 2 (net-of-cost labels) comes next.
- The replay covers the test episode, not the paper period, and the as-run model, before the look-ahead and validation fixes. The current model no longer uses the gap counters, and the shared pipeline computes the calendar features live.

### Net-of-cost labels and walk-forward (action item 2, and the second part of item 5)

The question: is there a take-profit, stop-loss and time limit that this model can trade at a profit after fees?

**The original label cannot pay the fee.** 75% of the candles it calls a profit have a take-profit closer than the 0.5% round trip (`src/analysis/label_costs.py`). At the median candle its break-even win rate is above 100%: on a typical candle, even a perfect model would lose.

**Wider barriers can, but they are hit less often.** `src/analysis/label_grid.py` tried take-profits of 2 to 12 ATR, with the stop-loss at half of that, and time limits of 48 to 384 bars, on the pre-test candles only. In none of the 24 settings does a random entry win often enough to pay the fee, so the model has to make up the difference. Time limits of 384 bars came closest but were dropped: only about 20 such trades fit into the validation period one after the other, too few to tell skill from luck. Take-profits of 6, 8 and 10 ATR with 192 bars (48 hours) went on.

**A single validation period was misleading.** On the last 20% of the pre-test candles the 10 ATR label seemed to pay: the model's picks won 58.3% of the time and needed 54.9% (`src/analysis/label_candidates.py`). That was 23 separate trades in one period, so the three labels were tested walk-forward. The second half of the pre-test candles was cut into five blocks of about 41 days. Each block was judged with a model trained only on earlier candles, with a purge of 192 bars and early stopping on the end of the training data. In each block the model trades the 10% of candles it rates highest.

Average win rates over the five blocks (`src/analysis/label_walk_forward.py`):

| Take-profit / stop-loss | Random entry | Model | Blocks where the model wins more often |
|---|---|---|---|
| 6 / 3 ATR | 38.7% | 47.4% | 5 of 5 |
| 8 / 4 ATR | 34.9% | 45.9% | 5 of 5 |
| 10 / 5 ATR | 30.3% | 41.7% | 5 of 5 |

Average returns per trade over the same blocks. They come from the backtest, which closes a trade that runs out of time at the market price (`src/analysis/label_walk_forward_net.py`). The last two rows were added later, to check whether even wider barriers pay the fee:

| Take-profit / stop-loss | Random entry, gross | Model, gross | Added by the model | Model after fees | Blocks with a profit after fees |
|---|---|---|---|---|---|
| 6 / 3 ATR | +0.15% | +0.27% | +0.12% | -0.23% | 2 of 5 |
| 8 / 4 ATR | +0.24% | +0.42% | +0.18% | -0.08% | 2 of 5 |
| 10 / 5 ATR | +0.31% | +0.47% | +0.16% | -0.03% | 2 of 5 |
| 14 / 7 ATR | +0.41% | +0.51% | +0.09% | +0.01% | 2 of 5 |
| 20 / 10 ATR | +0.48% | +0.66% | +0.18% | +0.15% | 3 of 5 |

- **The model picks better candles than chance, but not by enough.** Its choice adds 0.09% to 0.18% per trade, about a fifth to a third of the 0.5% round trip. By return it is ahead of random entry in 20 of the 25 cases.
- **The profitable blocks belong to the market.** They are the same two blocks for every label (at 20 ATR a third one breaks even), and USDT/IRT rose most in them (17% and 28%, against 3% to 10% in the other three). Entering at every candle already earned 0.4% to 1.1% per trade there, before fees. The single validation period looked profitable because it ends with the 28% rise.
- **Wider barriers raise the return, not the edge.** From 6 to 20 ATR the model's average after fees goes from -0.23% to +0.15%. The increase comes from the market: random entry goes from 0.15% to 0.48%, while the part added by the model stays between 0.09% and 0.18%. At 20 ATR, 63% of the trades run out of time, so the strategy is close to holding USDT for two days, in a period in which USDT/IRT rose 80%. In the two blocks where random entry earned almost nothing (-0.03% and +0.09%), the same trades lost money after fees (-0.08% and -0.39%). Holding USDT captures that rise with a single fee and no model.
- **Limits.** Each block holds only 11 to 18 separate trades, so the size of the edge is uncertain. The top 10% is taken from the scores of the whole block, which a live bot would not know in advance. The LightGBM parameters were tuned for the original label, on the test episode, and were not re-tuned.
- **A lower fee level does not rescue it.** At its base level Nobitex charges 0.25% per side, for market and limit orders alike ([fee table](https://nobitex.ir/pricing/), read on 2026-12-26). At its cheapest level, which needs more than 80 billion toman of volume in 30 days, a round trip costs 0.27% with market orders and 0.16% with limit orders. The model adds 0.09% to 0.18%, so even there it would at best break even, and only with limit orders.
- **Decision.** At no width does the model's own edge pay the taker fee, so the test episode was not used and the model stays offline. `src/main.py` keeps the original label, so its results stay comparable with the tables above.

## 4. Root causes

### RC1. The backtest cost model was 10 times too low

- `src/trade.py`, `run_tbm_backtest_concurrent(fee=0.0005)`: the fee is subtracted **once** per trade, so a round trip costs 0.05%.
- `live_trade/tradingbot.py`, `PaperWallet(fee_rate=0.0025)`: the paper wallet charges 0.25% **per side**, 0.50% per round trip.
- The backtest also has no spread or slippage term.

**Effect.** Any strategy whose average gross profit per trade is below 0.5% looks profitable in the backtest and loses in paper trading.

### RC2. The label ignores costs

The take-profit barrier is 2 x ATR(14). During the paper period, ATR on 15-minute USDT/IRT was about 220 to 1,080 IRT on a price of about 170,000 to 180,000 IRT, so **0.13% to 0.6%**. The take-profit was therefore about **0.26% to 1.2%**, mostly below or near the 0.5% round-trip cost, while every stop-loss lost the full cost on top of the move.

Evidence from the paper wallet: the first trade of run A hit its take-profit with a gross gain of +0.39% and closed at **-0.11%** net. Over both runs, 63 of the 139 take-profit exits closed with a net loss (section 3).

**Effect.** Label 1 ("profit") includes trades that lose money after fees. A perfect classifier for this label would still lose. The label must be defined on net returns. Measured in section 3 (net-of-cost labels and walk-forward).

### RC3. Training/serving skew: live features differ from training features

The live pipeline (`live_trade/featureengineer.py`) re-implements feature engineering instead of sharing the training pipeline, and the two diverged:

1. **Six features are never computed live and are filled with 0**: `was_missing`, `candles_since_gap`, `gap_distance_norm`, `hour`, `day_of_week`, `is_weekend`. They come from `process_episodes`, which only the training script calls. `FeatureEngineer.prepare_data` fills missing expected columns with 0. So every live bar looked to the model like Monday 00:00, right after a data gap.
2. **The 5-bar shift is not applied live.** Training calls `fix_data_leakage`, which shifts the pivot and divergence columns (22 of the 45 model features) forward by 5 bars. The live pipeline does not.
3. **The 23 divergence features are always empty at the live prediction bar.** `calculate_pivot_features` writes each pivot 5 rows *before* the extremum (see RC4). The highest row that can receive a pivot is therefore `n - 6`. The bot predicts on row `n - 2`, the last closed candle, so its 20 divergence flags are always `False` and its 3 divergence slopes are always 0.
4. ~~**Different markets.**~~ Ruled out (section 3, "Training data source and clock"). The MetaTrader export was assumed to be a forex broker's quote stream; it is Nobitex data in Tehran time, the same market and clock as live.

**Effect.** In live trading, 29 of the 45 features were constants. The model was effectively running on 16 features in combinations it had not seen in training. Measured in section 3 (replay): signals dropped from 14.9 to 1.7 per day, mostly because of the zeroed gap counters, and the remaining entries were no better than random.

### RC4. Look-ahead bias in the pivot features

`argrelextrema(..., order=5)` finds bar `p` as a pivot if it is the extreme of bars `p-5` to `p+5`. That is only known at bar `p+5`.

- `calculate_pivot_features` stores the pivot at `df.index[highs_idx - lookback]`, which is bar `p-5`, 10 bars before it can be known. The stored value is also the high or low of bar `p-5`, not the pivot price.
- `fix_data_leakage` then shifts these columns forward by 5 bars, so the pivot lands on bar `p`. That is still **5 bars before** it can be known. The intended fix moved the index in the wrong direction first.
- `div_price_slope_atr_norm` is computed from those pivots but is in neither the shift list nor the drop list, so it keeps a 10-bar look-ahead. It is one of the 45 model features.
- For the first five pivots, `highs_idx - lookback` is negative and silently wraps to the end of the DataFrame.

**Effect.** Offline metrics (AUC, precision, backtest) were inflated by information that does not exist in real time. This is consistent with RC3: the leaked signal disappears live, which matches the near-zero gross edge. Measured in section 3: about a fifth of the backtest's timing edge over random entries.

### RC5. The test set was used for tuning

- `optimize_lgbm` scores Optuna trials by AUC on `X_test`.
- `train_and_evaluate_lgbm` uses `X_test` as the early-stopping set.
- The decision threshold (0.65) appears to have been picked from `analyze_thresholds`, which also runs on the test set.
- There is no purge or embargo between train and test, although each label looks 48 bars ahead.
- `walk_forward_validation` exists but was not run (commented out in `src/main.py`).

**Effect.** The reported test performance is an in-sample number. There was no honest out-of-sample estimate before going to paper trading.

## 5. Contributing factors

**Fill model mismatch.** The backtest exits at the exact barrier price whenever a bar's high or low touches it. The paper bot checks exits once per 15 minutes against the last price, so stops are filled late. Example from run B, 2026-06-11: an entry at 178,601 IRT with ATR 328 had its stop at 178,273 (-0.18%). It was closed at 177,560, a gross loss of **-0.58%**, about 3 times the planned loss. Entries also differ: next bar's open in the backtest, the last price in paper trading.

**Unlimited position stacking.** Each cycle with a signal opens a new position, with no cap on concurrent positions or total exposure. Consecutive signals stack correlated positions that are stopped out together: **8 stop-losses** closed in the same candle on 2026-06-02 20:15, and **12** on 2026-06-12 05:15.

## 6. Why it was not caught earlier

- **No cost check.** Fees were not compared with the expected gross profit per trade or with the exchange's fee schedule.
- **No feature parity test.** Nobody compared the live feature vector with the offline one computed on the same candles. A single comparison would have shown 29 constant features.
- **No honest hold-out.** Tuning and evaluation used the same data, and walk-forward validation was not run.
- **No experiment tracking.** The backtest report behind the go-live decision was not saved. Run B's threshold was not recorded, and the remembered value cannot explain its trade count. The training data source was not recorded either. The saved feature list (`feature_columns.pkl`) does not match what the current code produces (for example `zscore_price_24` and `shadow_imbalance` are produced but absent), so the deployed model came from an earlier code version that is not identifiable. The prepared training file (`data/MThistory_USDTIRT.csv`, dated 2026-05-04) also came from an earlier version of `prepare_data_mt.py`: it stores timestamps in seconds and lacks columns the current code adds. Regenerating it with the current code gives millisecond timestamps, and `main.py` then fails (`OutOfBoundsDatetime`). The backtest in section 3 could only be reproduced with the archived file. Since commit `e80125d`, training reads the MetaTrader export directly through the shared feature pipeline, which reproduces the archived file exactly, and the intermediate file is no longer used.
- **No shadow comparison of fills.** Paper exits were never compared with the backtest's assumed exit prices.

## 7. Lessons

1. Put the real cost model into the backtest and into the label from day one. On USDT/IRT with taker fees of about 0.25% per side, short-horizon taker strategies need an average gross move well above 0.5% to survive.
2. Use one feature pipeline for training and serving, and test parity on identical inputs.
3. A feature that needs future bars to exist must be placed at the bar where it becomes known, never earlier. Test this explicitly by truncating data and checking that past feature values do not change.
4. Keep the test set untouched until the final evaluation. Tune on a separate validation set, with purge and embargo sized to the label horizon.
5. Record every run: code version, data version, parameters, threshold, and the report that justified it.
6. Model execution realistically: fill prices, polling frequency, exposure limits.
7. Cost structure points elsewhere: if taker edges are eaten by fees, the maker side is where to look next: resting limit orders earn the spread instead of paying it, and their fee is lower once the monthly volume is high enough.
8. Judge a model against random entry in the same period, and over several periods. In a rising market a long-only model looks profitable with little or no skill.

## 8. Action items

| # | Action | Measures | Status |
|---|---|---|---|
| 1 | Align backtest costs with the paper wallet (0.25% per side) and re-run | Whether the backtest reproduces the paper loss (RC1) | Done (`9a12e18`, section 3); paper-period replay waits for item 6 |
| 2 | Define labels on net returns (barriers net of round-trip costs) | Effect of RC2 | Done (section 3): wider barriers cover the fee, the model's edge does not |
| 3 | Fix pivot placement so pivots appear at `p + order`; add a truncation test for look-ahead | Effect of RC4 | Done (`ab5621f`) |
| 4 | Re-evaluate with the fixed features and compare with the original offline metrics | Size of the look-ahead inflation | Done (section 3): AUC 0.632 to 0.613, edge over random 0.107% to 0.084% per trade |
| 5 | Split train / validation / test; tune and early-stop on validation only; add purge and embargo; run walk-forward | Honest out-of-sample performance (RC5) | Done (section 3): validation and purge `b8cede4`, walk-forward `src/analysis/label_walk_forward.py`. The LightGBM parameters were not re-tuned, because the model stays offline |
| 6 | Share one feature pipeline between training and live; add a parity test on identical candles | RC3 | Done: shared pipeline `e80125d`, window-parity test `b16c94f`, same market and clock confirmed `10446b2`, replay of the as-run live features (section 3, `src/analysis/rc3_*.py`) |
| 7 | Exposure cap (max concurrent positions / max inventory) | Clustered losses | Open; required before any new live run |
| 8 | Experiment tracking (MLflow): code, data, parameters, metrics per run | Reproducibility | Done (`054a1cc`): every `src/main.py` run records its commit, data file and date range, parameters and results |
| 9 | Publish paper-wallet records and an analysis script | Section 3 reproducible from the repo | Done (`0bdf51f`): records in `results/`, script `src/analysis/paper_pnl.py` |
