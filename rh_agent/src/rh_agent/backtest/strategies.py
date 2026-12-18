"""Causal indicators and example strategies.

Every indicator value at index ``t`` uses bars ``0..t`` only, and the engine acts on a decision
made at the close of ``t`` no earlier than the open of ``t + 1``, so there is no look-ahead.

The two strategies here are [agent-derived] examples of the simplest trend and mean-reversion
rules. They are untested hypotheses until a walk-forward run says otherwise.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Any

from rh_agent.backtest.data import Bar

NAN = float("nan")


def sma(values: list[float], n: int) -> list[float]:
    out = [NAN] * len(values)
    total = 0.0
    for i, x in enumerate(values):
        total += x
        if i >= n:
            total -= values[i - n]
        if i >= n - 1:
            out[i] = total / n
    return out


def wilder(values: list[float], n: int) -> list[float]:
    """Wilder smoothing seeded with a simple mean of the first ``n`` values."""
    out = [NAN] * len(values)
    if len(values) < n:
        return out
    avg = sum(values[:n]) / n
    out[n - 1] = avg
    for i in range(n, len(values)):
        avg = (avg * (n - 1) + values[i]) / n
        out[i] = avg
    return out


def atr(bars: list[Bar], n: int = 14) -> list[float]:
    tr = [bars[0].high - bars[0].low]
    for prev, b in zip(bars, bars[1:], strict=False):
        tr.append(max(b.high - b.low, abs(b.high - prev.close), abs(b.low - prev.close)))
    return wilder(tr, n)


def rsi(closes: list[float], n: int) -> list[float]:
    out = [NAN] * len(closes)
    if len(closes) <= n:
        return out
    gains = [0.0] + [max(closes[i] - closes[i - 1], 0.0) for i in range(1, len(closes))]
    losses = [0.0] + [max(closes[i - 1] - closes[i], 0.0) for i in range(1, len(closes))]
    avg_gain = wilder(gains[1:], n)
    avg_loss = wilder(losses[1:], n)
    for i in range(n, len(closes)):
        g, lo = avg_gain[i - 1], avg_loss[i - 1]
        out[i] = 100.0 if lo == 0 else 100.0 - 100.0 / (1.0 + g / lo)
    return out


def realized_vol(closes: list[float], n: int = 20) -> list[float]:
    """Trailing standard deviation of daily log returns (not annualized). Lags regime changes."""
    out = [NAN] * len(closes)
    rets = [NAN] + [math.log(closes[i] / closes[i - 1]) for i in range(1, len(closes))]
    for i in range(n, len(closes)):
        window = rets[i - n + 1 : i + 1]
        mean = sum(window) / n
        out[i] = math.sqrt(sum((r - mean) ** 2 for r in window) / (n - 1))
    return out


class Strategy(ABC):
    name: str = "strategy"

    def __init__(self, **params: Any) -> None:
        self.params = params

    @property
    @abstractmethod
    def warmup(self) -> int: ...

    @abstractmethod
    def prepare(self, bars: list[Bar]) -> None:
        """Precompute causal indicators for the whole series."""

    @abstractmethod
    def wants_long(self, t: int, in_position: bool) -> bool:
        """Decision at the close of bar ``t``."""

    @abstractmethod
    def stop_distance(self, t: int) -> float:
        """Protective stop distance in price units, decided at the close of bar ``t``."""


class TrendSMA(Strategy):
    """Long while the close is above its N-day average; protective stop at k x ATR(14)."""

    name = "trend_sma"

    def __init__(self, lookback: int = 200, atr_mult: float = 3.0) -> None:
        super().__init__(lookback=int(lookback), atr_mult=float(atr_mult))
        self.lookback = int(lookback)
        self.atr_mult = float(atr_mult)

    @property
    def warmup(self) -> int:
        return max(self.lookback, 15)

    def prepare(self, bars: list[Bar]) -> None:
        self.closes = [b.close for b in bars]
        self.avg = sma(self.closes, self.lookback)
        self.atr = atr(bars, 14)

    def wants_long(self, t: int, in_position: bool) -> bool:
        return self.closes[t] > self.avg[t]

    def stop_distance(self, t: int) -> float:
        return self.atr_mult * self.atr[t]


class MeanRevRSI(Strategy):
    """Buy short-term oversold dips inside a long-term uptrend; exit on the rebound.

    Entry: RSI(n) below ``entry`` and close above SMA(200). Exit: RSI(n) above ``exit``, or the
    close falls below SMA(200), or the protective stop at k x ATR(14).
    """

    name = "meanrev_rsi"

    def __init__(
        self,
        rsi_period: int = 2,
        entry: float = 10.0,
        exit: float = 70.0,
        trend: int = 200,
        atr_mult: float = 3.0,
    ) -> None:
        super().__init__(
            rsi_period=int(rsi_period),
            entry=float(entry),
            exit=float(exit),
            trend=int(trend),
            atr_mult=float(atr_mult),
        )
        self.rsi_period = int(rsi_period)
        self.entry = float(entry)
        self.exit = float(exit)
        self.trend = int(trend)
        self.atr_mult = float(atr_mult)

    @property
    def warmup(self) -> int:
        return max(self.trend, self.rsi_period + 1, 15)

    def prepare(self, bars: list[Bar]) -> None:
        self.closes = [b.close for b in bars]
        self.rsi = rsi(self.closes, self.rsi_period)
        self.avg = sma(self.closes, self.trend)
        self.atr = atr(bars, 14)

    def wants_long(self, t: int, in_position: bool) -> bool:
        uptrend = self.closes[t] > self.avg[t]
        if in_position:
            return uptrend and self.rsi[t] <= self.exit
        return uptrend and self.rsi[t] < self.entry

    def stop_distance(self, t: int) -> float:
        return self.atr_mult * self.atr[t]


STRATEGIES: dict[str, type[Strategy]] = {
    TrendSMA.name: TrendSMA,
    MeanRevRSI.name: MeanRevRSI,
}
