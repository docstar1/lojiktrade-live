# Live Forward Scanner Status

Last run: 2026-12-10T04:35:40.744932+00:00

## Account
- Equity: $98.17 (target $1000.00)
- Risk %: 3.0% (max 3.0%)
- Open positions: 0 / 3 (max 1 per market bucket)
- Pending orders: 3
- Closed trades: 3
- Block stats: {'consecutive_losses': 0, 's_min_current': 2.6, 'min_rr_current': 1.8, 'blocked': False, 'cooldowns': [{'symbol': 'BEL.NS', 'direction': 'short', 'tf': '1d', 'until': '2026-12-05 00:00:00+00:00'}], 'min_rr': 1.8, 'monthly_dd_pct': 0.014379760801405026}
- Dynamic thresholds: s_min 2.6 | min_rr 1.8

## Open Positions
_None_

## Pending Orders
| Symbol | Market | TF | Arch | Dir | Limit | Stop | Target | Score |
|---|---|---|---|---|---|---|---|---|
| BEL.NS | IndiaNSE | 1h | P3_SWEEP | short | 420.6500 | 422.6652 | 416.4181 | 3.26 |
| HAL.NS | IndiaNSE | 1h | F3_BREAKOUT | long | 5529.6622 | 5430.3464 | 5748.1568 | 3.15 |
| TCS.NS | IndiaNSE | 1h | MA7_TRUE | long | 2651.3538 | 2604.9138 | 2744.2338 | 2.95 |

## Recent Closed Trades
| Symbol | Market | TF | Arch | Dir | PnL R | Reason |
|---|---|---|---|---|---|---|
| HAL.NS | IndiaNSE | 1d | MA7_TRUE | long | -0.1317 | TIME_FLAT_EXIT |
| BEL.NS | IndiaNSE | 1d | P3_SWEEP | short | -1.0596 | stop |
| BAJFINANCE.NS | IndiaNSE | 1d | MA7_TRUE | long | 0.5993 | TIME_PROFIT_HARVEST |


## Two-pot plan (2026-11-09)
- Pot 1 (income): buyable 3-leg sleeve - 50% Nifty ETF + 25% gold ETF + 25% S&P 500 in rupees (Indian index fund-of-fund; no USD, no oil), rebalanced monthly. Tracked by pot1.py in ledger.json under 'pot1'. Tested +10.9%/yr, maxDD -13% (5y).
- Pot 2 (growth): this engine, risk per trade raised 1.5% -> 3.0% per the 5-year walk-forward ($100 -> $235 at 3.0%, maxDD ~$14; 6% collapses). Raise to 4.5% only after live results confirm the backtest.
- Harvest floor raised 0.15R -> 0.50R (5y: banking at 0.15R cut winners). Soros gate dropped (5y: it blocked 917 of ~1,040 entries and cut $177 to $110).
- Pool restricted to IndiaNSE symbols (2026-11-09, cost model): US/crypto/FX legs stay out; existing non-NSE positions keep being managed until they close.