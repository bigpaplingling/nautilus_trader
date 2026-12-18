"""Single-symbol, long-only, daily-bar backtest engine that obeys the owner's dollar limits.

Timing: the strategy decides at the close of day ``t``; entries and signal exits fill at the
open of day ``t + 1``. A protective stop rests from the moment of entry. If a day's low touches
it, the position exits at the stop or at the open if the open already gapped below it, less
spread, slippage and extra stop slippage. Fees on sales follow ``CostModel``.

Limits applied to every simulated entry: per-position cap (and sleeve cap), per-trade loss at the
stop, cash floor, no margin, weekly loss stop, and the drawdown kill switch. With daily bars, the
daily loss limit can only be checked at the close, so it never blocks the next day's entry; the
live guard enforces it intraday.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date

from rh_agent.backtest.costs import CostModel
from rh_agent.backtest.data import Bar
from rh_agent.backtest.strategies import Strategy
from rh_agent.limits import Limits


@dataclass(frozen=True)
class BacktestConfig:
    starting_cash: float = 200.0
    max_position: float = 40.0
    max_loss_per_trade: float = 10.0
    min_cash: float = 50.0
    max_daily_loss: float = 20.0
    max_weekly_loss: float = 25.0
    max_drawdown: float = 30.0
    # Vol-targeted sizing (KB principle 4): position dollars <= target / trailing daily vol.
    vol_target_daily_dollars: float | None = None
    fractional: bool = True
    min_order_dollars: float = 1.0
    trade_start: date | None = None
    trade_end: date | None = None

    @classmethod
    def from_limits(cls, limits: Limits, sleeve: str = "D", **overrides: object) -> BacktestConfig:
        cap = min(limits.max_position, limits.sleeve_caps[sleeve])
        base = {
            "max_position": float(cap),
            "max_loss_per_trade": float(limits.max_loss_per_trade),
            "min_cash": float(limits.min_cash),
            "max_daily_loss": float(limits.max_daily_loss),
            "max_weekly_loss": float(limits.max_weekly_loss),
            "max_drawdown": float(limits.max_drawdown_from_peak),
        }
        base.update(overrides)
        return cls(**base)  # type: ignore[arg-type]


@dataclass
class Trade:
    entry_date: date
    entry_price: float
    shares: float
    stop: float
    exit_date: date | None = None
    exit_price: float | None = None
    reason: str = ""
    fees: float = 0.0
    dividends: float = 0.0
    # Dollars lost to spread and slippage versus the reference prices (open, close or stop).
    friction: float = 0.0

    @property
    def pnl(self) -> float:
        if self.exit_price is None:
            return 0.0
        gross = self.shares * (self.exit_price - self.entry_price)
        return gross - self.fees + self.dividends

    @property
    def risk(self) -> float:
        return self.shares * (self.entry_price - self.stop)


@dataclass
class BacktestResult:
    symbol: str
    strategy: str
    params: dict[str, object]
    config: BacktestConfig
    dates: list[date] = field(default_factory=list)
    equity: list[float] = field(default_factory=list)
    trades: list[Trade] = field(default_factory=list)
    days_in_market: int = 0
    kill_switch_date: date | None = None
    blocked_entries: dict[str, int] = field(default_factory=dict)


def _iso_week(d: date) -> tuple[int, int]:
    iso = d.isocalendar()
    return iso[0], iso[1]


def run_backtest(
    bars: list[Bar],
    strategy: Strategy,
    config: BacktestConfig,
    costs: CostModel | None = None,
    dividends: dict[date, float] | None = None,
    symbol: str = "",
    vol: list[float] | None = None,
) -> BacktestResult:
    costs = costs or CostModel()
    dividends = dividends or {}
    strategy.prepare(bars)
    result = BacktestResult(symbol, strategy.name, dict(strategy.params), config)

    window = [
        i
        for i, b in enumerate(bars)
        if (config.trade_start is None or b.date >= config.trade_start)
        and (config.trade_end is None or b.date <= config.trade_end)
    ]
    if not window:
        return result
    first, last = window[0], window[-1]

    cash = config.starting_cash
    trade: Trade | None = None
    pending: tuple[str, float, float] | None = None  # (action, shares, stop distance)
    peak = cash
    week_key = _iso_week(bars[first].date)
    week_start_equity = cash
    prev_equity = cash
    kill = False
    blocked = result.blocked_entries

    def close_trade(day: date, reference: float, reason: str, *, stop: bool = False) -> None:
        nonlocal cash, trade
        assert trade is not None
        fill = costs.sell_fill(reference, stop=stop)
        proceeds = trade.shares * fill
        fee = costs.sale_fees(proceeds, trade.shares)
        cash += proceeds - fee
        trade.exit_date, trade.exit_price, trade.reason = day, fill, reason
        trade.fees += fee
        trade.friction += trade.shares * (reference - fill)
        result.trades.append(trade)
        trade = None

    for t in range(first, last + 1):
        bar = bars[t]

        if trade is not None and bar.date in dividends:
            amount = trade.shares * dividends[bar.date]
            cash += amount
            trade.dividends += amount

        # Orders decided at yesterday's close fill at today's open.
        if pending is not None:
            action, shares, distance = pending
            pending = None
            if action == "exit" and trade is not None:
                close_trade(bar.date, bar.open, "signal")
            elif action == "enter" and trade is None and not kill:
                fill = costs.buy_fill(bar.open)
                cap = min(config.max_position, cash - config.min_cash)
                if shares * fill > cap:
                    shares = cap / fill if config.fractional else math.floor(cap / fill)
                if shares > 0 and shares * fill >= config.min_order_dollars:
                    cost = shares * fill + costs.buy_fees()
                    cash -= cost
                    trade = Trade(
                        bar.date,
                        fill,
                        shares,
                        stop=fill - distance,
                        fees=costs.buy_fees(),
                        friction=shares * (fill - bar.open),
                    )

        # The resting protective stop.
        if trade is not None and bar.low <= trade.stop:
            close_trade(bar.date, min(bar.open, trade.stop), "stop", stop=True)

        if t == last and trade is not None:
            close_trade(bar.date, bar.close, "end of test")

        equity = cash + (trade.shares * bar.close if trade is not None else 0.0)
        result.dates.append(bar.date)
        result.equity.append(equity)
        if trade is not None:
            result.days_in_market += 1

        # Loss counters, evaluated at the close.
        key = _iso_week(bar.date)
        if key != week_key:
            week_key, week_start_equity = key, prev_equity
        peak = max(peak, equity)
        if not kill and peak - equity >= config.max_drawdown:
            kill = True
            result.kill_switch_date = bar.date
        week_stop = week_start_equity - equity >= config.max_weekly_loss
        prev_equity = equity

        # Decide at the close.
        if t >= strategy.warmup and t < last:
            in_position = trade is not None
            want = strategy.wants_long(t, in_position)
            if in_position and not want:
                pending = ("exit", 0.0, 0.0)
            elif not in_position and want:
                reason = None
                distance = strategy.stop_distance(t)
                if kill:
                    reason = "kill switch"
                elif week_stop:
                    reason = "weekly loss limit"
                elif not distance > 0 or math.isnan(distance):
                    reason = "no stop distance"
                if reason is None:
                    ref = bar.close
                    budget = config.max_loss_per_trade - costs.sale_fees(config.max_position, 1.0)
                    dollars = min(
                        config.max_position,
                        cash - config.min_cash,
                        budget / distance * ref,
                    )
                    if config.vol_target_daily_dollars is not None and vol is not None:
                        v = vol[t]
                        if v > 0 and not math.isnan(v):
                            dollars = min(dollars, config.vol_target_daily_dollars / v)
                    if dollars < config.min_order_dollars:
                        reason = "size below minimum"
                    else:
                        shares = dollars / ref if config.fractional else math.floor(dollars / ref)
                        if shares <= 0:
                            reason = "less than one whole share"
                        else:
                            pending = ("enter", shares, distance)
                if reason is not None:
                    blocked[reason] = blocked.get(reason, 0) + 1

    return result
