"""Build a daily total-return panel from saved Robinhood ``get_equity_historicals`` responses.

Robinhood's ``adjustment_type="all"`` subtracts dividends additively, so the dividend paid in a month
is recovered as the change in ``split - all`` between consecutive monthly closes, and credited on
the last trading day of that month (a small timing error versus the true ex-date).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def _bars(result: dict) -> list[dict]:
    return [b for b in result["bars"] if not b.get("interpolated")]


def load_panel(raw_dir: str | Path, monthly_all: set[str], monthly_split: set[str]) -> dict:
    """Read every saved response in ``raw_dir``.

    ``monthly_all`` / ``monthly_split`` name the files (by substring) that hold monthly bars with
    the ``all`` and ``split`` adjustments; responses do not echo their adjustment type.
    """
    o, c, mon_all, mon_split, index = {}, {}, {}, {}, {}
    for path in sorted(Path(raw_dir).glob("*.txt")) + sorted(Path(raw_dir).glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        for r in payload["data"]["results"]:
            sym, bars = r["symbol"], _bars(r)
            if "close_value" in (bars[0] if bars else {}):
                index.setdefault(sym, {}).update(
                    {b["begins_at"][:10]: float(b["close_value"]) for b in bars}
                )
            elif r.get("interval") == "day":
                o.setdefault(sym, {}).update({b["begins_at"][:10]: float(b["open_price"]) for b in bars})
                c.setdefault(sym, {}).update({b["begins_at"][:10]: float(b["close_price"]) for b in bars})
            elif any(tag in path.name for tag in monthly_all):
                mon_all.setdefault(sym, {}).update({b["begins_at"][:7]: float(b["close_price"]) for b in bars})
            elif any(tag in path.name for tag in monthly_split):
                mon_split.setdefault(sym, {}).update({b["begins_at"][:7]: float(b["close_price"]) for b in bars})

    def frame(d: dict) -> pd.DataFrame:
        df = pd.DataFrame(d)
        df.index = pd.to_datetime(df.index)
        return df.sort_index()

    close, opn = frame(c), frame(o)
    div = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    for sym in close.columns:
        if sym not in mon_all or sym not in mon_split:
            continue
        gap = (pd.Series(mon_split[sym]) - pd.Series(mon_all[sym])).dropna().sort_index()
        paid = (gap.shift(1) - gap).dropna()
        px = close[sym].dropna()
        last_day = px.groupby(px.index.to_period("M")).apply(lambda s: s.index[-1])
        for month, amount in paid.items():
            p = pd.Period(month, "M")
            if amount > 1e-6 and p in last_day.index:
                div.loc[last_day[p], sym] += amount
    return {"close": close, "open": opn, "div": div, "index": frame(index) if index else None}


def total_returns(close: pd.DataFrame, div: pd.DataFrame) -> pd.DataFrame:
    return (close + div) / close.shift(1) - 1


def daily_rf(monthly_pct: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """Daily risk-free return from monthly 3-month T-bill yields in percent (month-start labelled)."""
    m = monthly_pct.copy()
    m.index = m.index.to_period("M")
    per = index.to_period("M")
    vals = m.reindex(per).ffill().to_numpy()
    vals = np.where(np.isnan(vals), m.iloc[-1], vals)
    return pd.Series(vals / 100 / 252, index=index)
