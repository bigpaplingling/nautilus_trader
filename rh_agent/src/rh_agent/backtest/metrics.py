"""Performance statistics for a backtest, plus a passive benchmark under the same costs."""

from __future__ import annotations

import math
from dataclasses import dataclass

from rh_agent.backtest.costs import CostModel
from rh_agent.backtest.data import Bar
from rh_agent.backtest.engine import BacktestResult

TRADING_DAYS = 252


@dataclass(frozen=True)
class Stats:
    start: str
    end: str
    pnl: float
    return_on_start_pct: float
    sharpe: float  # annualized from daily equity changes, zero risk-free rate, in-window only
    max_drawdown: float  # dollars
    trades: int
    hit_rate: float
    avg_win: float
    avg_loss: float
    worst_trade: float
    fees: float
    friction: float  # spread and slippage paid
    exposure_pct: float
    stops_hit: int
    kill_switch: str | None

    def as_row(self) -> dict[str, object]:
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


def compute_stats(result: BacktestResult) -> Stats:
    eq = result.equity
    if not eq:
        return Stats("", "", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, None)
    start_equity = result.config.starting_cash
    changes = [eq[0] - start_equity] + [eq[i] - eq[i - 1] for i in range(1, len(eq))]
    mean = sum(changes) / len(changes)
    var = sum((c - mean) ** 2 for c in changes) / max(len(changes) - 1, 1)
    sharpe = mean / math.sqrt(var) * math.sqrt(TRADING_DAYS) if var > 0 else 0.0

    peak, max_dd = start_equity, 0.0
    for e in eq:
        peak = max(peak, e)
        max_dd = max(max_dd, peak - e)

    pnls = [t.pnl for t in result.trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    return Stats(
        start=result.dates[0].isoformat(),
        end=result.dates[-1].isoformat(),
        pnl=eq[-1] - start_equity,
        return_on_start_pct=(eq[-1] / start_equity - 1) * 100,
        sharpe=sharpe,
        max_drawdown=max_dd,
        trades=len(pnls),
        hit_rate=len(wins) / len(pnls) if pnls else 0.0,
        avg_win=sum(wins) / len(wins) if wins else 0.0,
        avg_loss=sum(losses) / len(losses) if losses else 0.0,
        worst_trade=min(pnls) if pnls else 0.0,
        fees=sum(t.fees for t in result.trades),
        friction=sum(t.friction for t in result.trades),
        exposure_pct=result.days_in_market / len(eq) * 100,
        stops_hit=sum(1 for t in result.trades if t.reason == "stop"),
        kill_switch=result.kill_switch_date.isoformat() if result.kill_switch_date else None,
    )


def passive_benchmark(
    bars: list[Bar],
    dollars: float,
    costs: CostModel,
    start_index: int,
    end_index: int,
    dividends: dict | None = None,
) -> float:
    """P&L of buying ``dollars`` of the asset at the first open and selling at the last close.

    It ignores the per-trade loss limit (no stop), so it is a yardstick, not an allowed trade.
    """
    dividends = dividends or {}
    fill = costs.buy_fill(bars[start_index].open)
    shares = dollars / fill
    divs = sum(
        shares * dividends[b.date]
        for b in bars[start_index + 1 : end_index + 1]
        if b.date in dividends
    )
    exit_fill = costs.sell_fill(bars[end_index].close)
    return shares * (exit_fill - fill) - costs.sale_fees(shares * exit_fill, shares) + divs
