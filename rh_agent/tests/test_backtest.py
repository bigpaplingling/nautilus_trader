from __future__ import annotations

import json
import math
from dataclasses import replace
from datetime import date, timedelta

import pytest

from rh_agent.backtest.costs import CostModel
from rh_agent.backtest.data import Bar, load_robinhood_json
from rh_agent.backtest.engine import BacktestConfig, run_backtest
from rh_agent.backtest.metrics import compute_stats
from rh_agent.backtest.strategies import MeanRevRSI, Strategy, TrendSMA, rsi, sma
from rh_agent.backtest.walkforward import walk_forward
from rh_agent.limits import load_limits

COSTS = CostModel(half_spread_bps=5, slippage_bps=2, stop_slippage_bps=10)


def make_bars(closes, start=date(2020, 1, 1), opens=None, lows=None):
    bars = []
    d = start
    for i, c in enumerate(closes):
        while d.weekday() >= 5:
            d += timedelta(days=1)
        o = opens[i] if opens else c
        lo = lows[i] if lows else min(o, c) * 0.999
        bars.append(Bar(d, o, max(o, c) * 1.001, lo, c, 1_000_000))
        d += timedelta(days=1)
    return bars


class Scripted(Strategy):
    """Long on the listed bar indexes; fixed stop distance."""

    name = "scripted"

    def __init__(self, long_on, distance=1.0):
        super().__init__()
        self.long_on = set(long_on)
        self.distance = distance

    @property
    def warmup(self):
        return 0

    def prepare(self, bars):
        pass

    def wants_long(self, t, in_position):
        return t in self.long_on

    def stop_distance(self, t):
        return self.distance


def config(**kw):
    return BacktestConfig.from_limits(load_limits(), "D", **kw)


def test_entry_fills_next_open_with_costs():
    bars = make_bars([100, 100, 100, 100], opens=[100, 100, 101, 100])
    res = run_backtest(bars, Scripted({1}, distance=5.0), config(), COSTS)
    trade = res.trades[0]
    assert trade.entry_date == bars[2].date
    assert trade.entry_price == pytest.approx(101 * 1.0007)
    assert trade.exit_date == bars[3].date  # signal exit at the next open
    assert trade.exit_price == pytest.approx(100 * (1 - 0.0007))
    assert trade.reason == "signal"


def test_position_cap_and_risk_sizing():
    bars = make_bars([100] * 5)
    res = run_backtest(bars, Scripted({1}, distance=1.0), config(), COSTS)
    assert res.trades[0].shares * res.trades[0].entry_price == pytest.approx(40, rel=1e-6)
    # A 50-point stop on a $100 stock risks half the position, so the $10 limit caps it near $20.
    res = run_backtest(bars, Scripted({1}, distance=50.0), config(), COSTS)
    t = res.trades[0]
    assert t.risk <= 10.0
    assert t.shares * t.entry_price < 21


def test_cash_floor_limits_size():
    bars = make_bars([100] * 5)
    res = run_backtest(bars, Scripted({1}), config(starting_cash=70.0), COSTS)
    assert res.trades[0].shares * res.trades[0].entry_price == pytest.approx(20, rel=1e-3)


def test_stop_gap_fills_at_open_not_stop():
    # Enter at the open of bar 2 (~100); bar 3 gaps to 90, far below the 98 stop.
    bars = make_bars([100, 100, 100, 91, 91], opens=[100, 100, 100, 90, 91])
    res = run_backtest(bars, Scripted({1, 2, 3}, distance=2.0), config(), COSTS)
    trade = res.trades[0]
    assert trade.reason == "stop"
    assert trade.exit_price == pytest.approx(90 * (1 - 0.0017))
    assert trade.pnl < -trade.risk  # the gap lost more than the planned risk


def test_kill_switch_stops_new_entries():
    closes = [100, 100, 100, 60, 60, 60, 60, 60]
    bars = make_bars(closes, opens=closes)
    res = run_backtest(
        bars,
        Scripted({0, 1, 2, 3, 5, 6}, distance=60.0),
        config(max_drawdown=5.0),
        COSTS,
    )
    assert res.kill_switch_date == bars[3].date
    assert len(res.trades) == 1
    assert res.blocked_entries.get("kill switch", 0) > 0


def test_dividends_are_credited():
    bars = make_bars([100] * 6)
    divs = {bars[3].date: 1.0}
    res = run_backtest(bars, Scripted({1, 2, 3, 4}), config(), COSTS, divs)
    assert res.trades[0].dividends == pytest.approx(res.trades[0].shares * 1.0)


def test_no_lookahead_future_changes_do_not_alter_the_past():
    closes = [100 + 10 * math.sin(i / 7) + i * 0.05 for i in range(400)]
    bars = make_bars(closes)
    altered = bars[:300] + [replace(b, close=b.close * 3, high=b.high * 3) for b in bars[300:]]
    for strat in (TrendSMA(lookback=50), MeanRevRSI(trend=50)):
        a = run_backtest(bars, strat, config(), COSTS)
        b = run_backtest(altered, type(strat)(**strat.params), config(), COSTS)
        assert a.equity[:300] == b.equity[:300]


def test_indicators():
    assert sma([1, 2, 3, 4], 2)[1:] == [1.5, 2.5, 3.5]
    up = rsi([float(i) for i in range(20)], 2)
    assert up[-1] == 100.0
    assert math.isnan(up[0])


def test_trading_window_and_end_close():
    bars = make_bars([100] * 30)
    cfg = config(trade_start=bars[10].date, trade_end=bars[20].date)
    res = run_backtest(bars, Scripted(set(range(30))), cfg, COSTS)
    assert res.dates[0] == bars[10].date and res.dates[-1] == bars[20].date
    assert res.trades[-1].reason == "end of test"
    stats = compute_stats(res)
    assert stats.trades == 1 and stats.pnl < 0  # flat prices: costs make it a loss


def test_walk_forward_runs_on_synthetic_years():
    closes = [100 * (1.0003**i) + 5 * math.sin(i / 11) for i in range(252 * 6)]
    bars = make_bars(closes, start=date(2015, 1, 1))
    folds = walk_forward(bars, "trend_sma", {"lookback": [20, 50]}, config(), COSTS)
    assert [f.test_year for f in folds] == sorted({b.date.year for b in bars})[3:]
    assert all(f.chosen["lookback"] in (20, 50) for f in folds)
    assert all(len(f.grid_oos_pnl) == 2 for f in folds)


def test_robinhood_loader(tmp_path):
    bar = {
        "begins_at": "2026-12-08T00:00:00Z",
        "open_price": "10",
        "close_price": "11",
        "high_price": "12",
        "low_price": "9",
        "volume": 100,
    }
    gap = dict(bar, begins_at="2026-12-09T00:00:00Z", interpolated=True)
    payload = {"data": {"results": [{"symbol": "X", "interval": "day", "bars": [bar, gap]}]}}
    path = tmp_path / "x.json"
    path.write_text(json.dumps(payload))
    assert len(load_robinhood_json(path)["X"]) == 1
    bad = dict(bar, low_price="-1")
    payload["data"]["results"][0]["bars"] = [bad]
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="non-positive"):
        load_robinhood_json(path)


def test_sale_fee_rounding():
    assert COSTS.sale_fees(40.0, 0.05) == pytest.approx(0.02)
    assert CostModel(round_fees_up_to_cent=False).sale_fees(40.0, 0.05) < 0.002
