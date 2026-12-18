# rh_agent: limit guard and backtest harness

Tools for the Robinhood trading agent. Standalone Python (3.11+, standard library only); it does not
import or modify NautilusTrader, so it runs without building the Rust engine.

- `rh-guard`: checks one proposed order against the owner's Section 3 limits before it is placed.
- `rh-backtest`: tests long-only daily-bar strategies on US equities and ETFs with spread,
  slippage, stop gaps, sale fees and the same dollar limits, using anchored walk-forward.

The owner's limits live in [`limits.toml`](limits.toml). Only the owner changes that file.

## Setup

```bash
cd rh_agent
uv venv && uv pip install -e '.[test]'
uv run pytest
```

Without installing: `PYTHONPATH=src python -m rh_agent.cli ...` and
`PYTHONPATH=src python -m rh_agent.backtest.cli ...`.

## Limit guard

### Workflow at each run

1. `rh-guard snapshot --ledger state/ledger.json --equity <portfolio equity>` at the start of every
   run, before any order. The first snapshot of a New York date sets the day's starting equity,
   the first of an ISO week sets the week's, and the ledger keeps the peak and latches the kill
   switch.
2. For each order, write `state.json`, `order.json` and `market.json` from fresh Robinhood data
   (`get_portfolio`, positions, open orders, today's orders, `trading://market-hours`, quote,
   tradability), then run
   `rh-guard check --ledger state/ledger.json --state state.json --order order.json --market market.json`.
3. Act on the exit code: `0` allowed, `2` the owner's yes is required, `1` blocked, `3` bad or
   missing input (treated as blocked).

The answer lists `violations` (limit breaches), `approvals_needed` (why it cannot be placed
without the owner) and `computed` values (max loss, loss budget, exposure after the order).

### What it enforces

| Rule | Source |
| --- | --- |
| Max loss per trade $10, computed at the planned stop (equities) or premium / spread max loss (options), plus sale fees | Section 3 |
| A trade's max loss also fits inside what is left of the daily, weekly and drawdown limits | agent-derived reading of "stop for the day" |
| Daily loss $25, weekly loss $40: no new positions once hit | Section 3 |
| Kill switch at $70 below peak: latched, no new positions until the owner resets it | Section 3 |
| Position $40, sleeve caps A $40 / B $10 / C $20 / D $80 / E $150 (ETF dip basket), news position $10 | Section 3 |
| Gross $200, net long $150, cash floor $50, no margin | Section 3 |
| 10 open orders, 10 orders per day | Section 3 |
| Equities, ETFs, options only; crypto, forex, futures, commodities banned; no shorting | Section 3 |
| Liquidity: $20M ADV ($50M news), spread at most 0.10%; options OI 500+, spread at most 10% of mid | Section 3 |
| Regular session only; placing outside regular hours needs the owner's yes; missing market hours blocks | Section 3, 4.2 |
| Orders above $20 need the owner's yes ($40 for sleeve E) | Section 3 |
| Options: limit only; long single leg OTM, delta 0.15 to 0.35, 21 to 60 DTE; two-leg same-expiry verticals; nothing inside 7 days | Section 7 (agent-derived option rules) |
| Sleeves B and C enter with limit orders; market orders only in A and D; stop orders only to exit | Section 4.5 |
| News entries capped at 1% above the pre-news price | Section 7B |
| After a loss limit, exits must be limit orders | Section 4.10 |
| Opening equity orders need a planned protective stop | Section 10 |
| Quote older than 60 s, halted or untradable instrument blocks | Section 4.8 (60 s is agent-derived) |
| Sleeve modes: PROPOSE blocks placement, CONFIRM needs the owner's yes, unknown reads as PROPOSE | Section 2 |
| New strategies are not placed until the owner lists them in `[strategies] approved` | Section 5A |

### Input shapes

Money and quantities are strings (or JSON numbers, which are read as exact decimals). Times carry
a UTC offset.

```json
// state.json
{"as_of": "2026-12-18T15:00:00+00:00", "equity": "200", "cash": "200",
 "positions": [{"symbol": "SPY", "sleeve": "D", "kind": "equity", "quantity": "0.05",
                "market_value": "35.00"},
               {"symbol": "SPY", "sleeve": "C", "kind": "option", "quantity": "1",
                "market_value": "6.00", "exposure": "6.01", "direction": 1}],
 "open_orders": 1, "orders_today": 2,
 "market_session": {"regular_open": "2026-12-18T14:30:00+00:00",
                    "regular_close": "2026-12-18T21:00:00+00:00"}}

// order.json (equity)
{"sleeve": "D", "symbol": "SPY", "asset_class": "etf", "side": "buy", "intent": "open",
 "order_type": "limit", "quantity": "0.025", "limit_price": "700.00", "stop_price": "680.00",
 "strategy": "trend_sma"}

// order.json (vertical spread): limit_price is the net price per share
{"sleeve": "C", "symbol": "SPY", "asset_class": "option", "side": "buy", "intent": "open",
 "order_type": "limit", "quantity": "1", "limit_price": "0.06", "price_effect": "debit",
 "strategy": "...", "legs": [
   {"option_type": "call", "side": "buy", "strike": "700", "expiration": "2027-01-29"},
   {"option_type": "call", "side": "sell", "strike": "701", "expiration": "2027-01-29"}]}

// market.json; options add "underlying_price" and one entry per leg in "legs":
// {"bid": "...", "ask": "...", "open_interest": 2000}
{"quote_time": "2026-12-18T14:59:50+00:00", "bid": "699.98", "ask": "700.00",
 "avg_daily_dollar_volume": "30000000000", "tradable": true, "halted": false}
```

Option position `exposure` is its remaining max loss; `direction` is `1` for bullish, `-1` for
bearish. These count toward the size, sleeve, gross and net caps.

### What it cannot do

The guard only protects orders that are run through it. Robinhood trade approval is off on the
agent account, so nothing outside the agent stops an order that skips the guard. The ledger and
`limits.toml` are files the agent can write to. Stronger enforcement would need a proxy that holds
the order-placing credentials, or turning Robinhood trade approval on.

## Backtest harness

```bash
# Save get_equity_historicals output (interval "day", adjustment_type "split") to a file, then:
rh-backtest convert --json historicals.json --out data
rh-backtest run --csv data/SPY.csv --dividends data/SPY_dividends.csv \
    --strategy trend_sma --param lookback=200 --param atr_mult=3
rh-backtest walkforward --csv data/SPY.csv --dividends data/SPY_dividends.csv \
    --strategy trend_sma --grid lookback=50,100,150,200 --grid atr_mult=2,3,4
```

Use `adjustment_type="split"`. Robinhood's `"all"` adjustment subtracts dividends additively and
turns old prices negative; the loader rejects non-positive prices. Credit dividends with a CSV of
`ex_dividend_date,amount` (Alpha Vantage `DIVIDENDS`).

Model:

- Decide at the close, fill at the next open. A test checks that changing future bars never
  changes past equity.
- Costs: half spread 5 bps (the widest the liquidity filter allows), 2 bps slippage per fill, 10
  bps more on stop fills, stop gaps fill at the open, SEC fee $20.60 per million on sales (from
  2026-04-04), FINRA TAF $0.000195 per share (max $9.79), each rounded up to the cent (assumed).
- Limits: $40 position (or sleeve cap), $10 risk at the stop, $50 cash floor, weekly loss stop,
  drawdown kill switch. Optional vol-targeted sizing (`--vol-target`, dollars of daily vol).
- Walk-forward: for each test year, choose the grid point with the best in-sample Sharpe on all
  earlier years, then trade only that year. Each test year starts at $200. The report gives the
  number of variants tried, each year's chosen parameters, the whole grid's out-of-sample spread,
  and a passive $40 buy-and-hold benchmark under the same costs.

Limits of the model: daily bars only (the daily loss limit cannot bind intraday), single symbol
per run, long-only equities, no options backtesting yet, fills assume the open price was available.

## Sources for fee values

- SEC Section 31 fee rate advisory, fiscal 2026:
  https://www.sec.gov/rules-regulations/fee-rate-advisories/2026-2
- FINRA TAF schedule: https://www.finra.org/rules-guidance/rule-filings/sr-finra-2024-019/fee-adjustment-schedule

## Portfolio research (optional, numpy + pandas)

`rh_agent.research` runs broad strategy searches on a daily total-return panel: synthetic
daily-reset leveraged sleeves, T-bill cash and borrowing, turnover costs, anchored walk-forward
selection per family, block-bootstrap p-values against SPY, and cost and execution-delay stress.
It is research only and never touches the account or the limits.

```bash
uv pip install -e '.[research]'
python -m rh_agent.research.run panel.pkl out/      # all families, walk-forward, summary.csv
python -m rh_agent.research.robust panel.pkl out/   # variant share, 1-3x costs, +1 day lag, fixed specs
```

`panel.pkl` holds `R` (daily total returns), `rf` (daily T-bill), `vix`, `close` and `open`;
`rh_agent.research.data.load_panel` builds the price frames from saved `get_equity_historicals`
responses.
