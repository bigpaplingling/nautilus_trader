"""Daily bar loading: Robinhood historicals JSON, plain CSV, and dividend CSV.

Use split-adjusted bars (``adjustment_type="split"``) from Robinhood. Its ``"all"`` adjustment
subtracts dividends additively, which pushes old prices toward or below zero and distorts every
percentage return. Credit dividends separately with ``load_dividends``.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

CSV_FIELDS = ("date", "open", "high", "low", "close", "volume")


@dataclass(frozen=True)
class Bar:
    date: date
    open: float
    high: float
    low: float
    close: float
    volume: float


def _validate(symbol: str, bars: list[Bar]) -> list[Bar]:
    bars.sort(key=lambda b: b.date)
    for prev, cur in zip(bars, bars[1:], strict=False):
        if cur.date == prev.date:
            raise ValueError(f"{symbol}: duplicate bar for {cur.date}")
    for b in bars:
        if min(b.open, b.high, b.low, b.close) <= 0:
            raise ValueError(f"{symbol}: non-positive price on {b.date}; check the adjustment type")
        if b.high < max(b.open, b.close, b.low) or b.low > min(b.open, b.close):
            raise ValueError(f"{symbol}: inconsistent OHLC on {b.date}")
    return bars


def load_robinhood_json(path: str | Path) -> dict[str, list[Bar]]:
    """Parse a saved ``get_equity_historicals`` day-bar response. Gap-fill bars are dropped."""
    with open(path, encoding="utf-8") as f:
        payload = json.load(f)
    out: dict[str, list[Bar]] = {}
    for result in payload["data"]["results"]:
        if result.get("interval") not in (None, "day"):
            raise ValueError(f"expected day bars, got {result.get('interval')}")
        bars = [
            Bar(
                date=date.fromisoformat(raw["begins_at"][:10]),
                open=float(raw["open_price"]),
                high=float(raw["high_price"]),
                low=float(raw["low_price"]),
                close=float(raw["close_price"]),
                volume=float(raw["volume"]),
            )
            for raw in result["bars"]
            if not raw.get("interpolated")
        ]
        out[result["symbol"]] = _validate(result["symbol"], bars)
    return out


def write_csv(bars: list[Bar], path: str | Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_FIELDS)
        for b in bars:
            writer.writerow([b.date.isoformat(), b.open, b.high, b.low, b.close, b.volume])


def load_csv(path: str | Path) -> list[Bar]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    bars = [
        Bar(
            date=date.fromisoformat(r["date"]),
            open=float(r["open"]),
            high=float(r["high"]),
            low=float(r["low"]),
            close=float(r["close"]),
            volume=float(r["volume"]),
        )
        for r in rows
    ]
    return _validate(Path(path).stem, bars)


def load_dividends(path: str | Path) -> dict[date, float]:
    """Read a CSV with ``ex_dividend_date`` and ``amount`` columns (Alpha Vantage DIVIDENDS)."""
    with open(path, newline="", encoding="utf-8") as f:
        return {
            date.fromisoformat(r["ex_dividend_date"]): float(r["amount"])
            for r in csv.DictReader(f)
            if r.get("amount") not in (None, "", "None")
        }
