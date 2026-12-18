"""Dollar-level simulator for the ETF dip basket under the owner's dollar limits.

Each trading day, at the close: exits first (signal exit, or a protective stop that triggered
intraday), then entries into free slots. Slot size is a fixed number of dollars. Loss limits block
new entries (they never force exits): a daily loss beyond ``daily_stop`` blocks entries for the rest
of that day and the next; a weekly loss beyond ``weekly_stop`` blocks entries until the next week;
a drawdown from peak beyond ``kill`` latches all new entries off (the owner must reset it, so in the
backtest the strategy stays in cash afterwards).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from rh_agent.research.short_horizon import BASKET, SPREAD_BPS
from rh_agent.research.strategies import rsi

SALE_FEE_MIN = 0.02  # SEC + TAF, each rounded up to at least $0.01


@dataclass
class BasketConfig:
    rule: str = "low"  # "low" (n-day lowest close) or "rsi" (RSI(2) below threshold)
    param: float = 5  # n days for "low", RSI threshold for "rsi"
    exit_rsi: float = 70  # used by "rsi"
    trend: bool = False
    slots: int = 4
    slot_dollars: float | None = None  # None = (equity - cash_floor) / slots, re-sized at each entry
    stop: float | None = None  # protective stop as a fraction below entry, e.g. 0.15
    max_days: int = 10
    start_cash: float = 200.0
    cash_floor: float = 50.0
    daily_stop: float | None = None
    weekly_stop: float | None = None
    kill: float | None = None
    universe: list[str] = field(default_factory=lambda: list(BASKET))


def run(cfg: BasketConfig, close, high, low, opn, div, rf, start="2008-01-01"):
    u = cfg.universe
    C, Hh, L, O = (x[u].loc[start:] for x in (close, high, low, opn))
    D = div[u].reindex(C.index).fillna(0.0) if div is not None else C * 0
    full = close[u]
    if cfg.rule == "low":
        entry_sig = (full <= full.rolling(int(cfg.param)).min()).loc[start:]
        exit_sig = (C > Hh.shift(1))
    else:
        r2 = full.apply(lambda s: rsi(s, 2))
        entry_sig = (r2 < cfg.param).loc[start:]
        exit_sig = (r2 > cfg.exit_rsi).loc[start:]
    if cfg.trend:
        entry_sig &= (full > full.rolling(200).mean()).loc[start:]
    cash = cfg.start_cash
    pos = {}  # sym -> [shares, entry_price, days]
    eq_hist, trades = [], []
    peak, killed = cfg.start_cash, False
    day_start_eq, week_start_eq, block_until = cfg.start_cash, cfg.start_cash, None
    idx = C.index
    rfv = rf.reindex(idx).fillna(0.0).to_numpy()
    prev_week = None
    for i, t in enumerate(idx):
        # interest on idle cash, dividends on holdings
        cash *= 1 + rfv[i]
        for s, p in pos.items():
            cash += p[0] * D.at[t, s]
        # protective stops intraday
        for s in list(pos):
            sh, ep, dd = pos[s]
            if cfg.stop is not None:
                lvl = ep * (1 - cfg.stop)
                if L.at[t, s] <= lvl:
                    px = min(O.at[t, s], lvl) * (1 - (SPREAD_BPS.get(s, 3.0) / 2 + 10) / 1e4)  # 10 bp stop slippage
                    cash += sh * px - SALE_FEE_MIN
                    trades.append((t, s, sh * (px - ep) - SALE_FEE_MIN, "stop"))
                    del pos[s]
        # signal exits at close
        for s in list(pos):
            pos[s][2] += 1
            if exit_sig.at[t, s] or pos[s][2] >= cfg.max_days:
                px = C.at[t, s] * (1 - (SPREAD_BPS.get(s, 3.0) / 2 + 1) / 1e4)
                sh, ep, _ = pos.pop(s)
                cash += sh * px - SALE_FEE_MIN
                trades.append((t, s, sh * (px - ep) - SALE_FEE_MIN, "exit"))
        eq = cash + sum(p[0] * C.at[t, s] for s, p in pos.items())
        # limit bookkeeping
        wk = t.isocalendar()[:2]
        if wk != prev_week:
            week_start_eq, prev_week = eq_hist[-1][1] if eq_hist else eq, wk
        day_open_eq = eq_hist[-1][1] if eq_hist else eq
        peak = max(peak, eq)
        if cfg.kill is not None and peak - eq >= cfg.kill:
            killed = True
        blocked = killed
        if cfg.daily_stop is not None and day_open_eq - eq >= cfg.daily_stop:
            block_until = i + 1
        if cfg.weekly_stop is not None and week_start_eq - eq >= cfg.weekly_stop:
            blocked = True
        if block_until is not None and i <= block_until:
            blocked = True
        # entries
        if not blocked:
            for s in u:
                if len(pos) >= cfg.slots:
                    break
                if s in pos or not entry_sig.at[t, s] or np.isnan(C.at[t, s]):
                    continue
                eq_now = cash + sum(p[0] * C.at[t, x] for x, p in pos.items())
                target = cfg.slot_dollars if cfg.slot_dollars else (eq_now - cfg.cash_floor) / cfg.slots
                dollars = min(target, cash - cfg.cash_floor)
                if dollars < 5:
                    break
                px = C.at[t, s] * (1 + (SPREAD_BPS.get(s, 3.0) / 2 + 1) / 1e4)
                pos[s] = [dollars / px, px, 0]
                cash -= dollars
        eq = cash + sum(p[0] * C.at[t, s] for s, p in pos.items())
        eq_hist.append((t, eq))
    e = pd.Series([x[1] for x in eq_hist], index=[x[0] for x in eq_hist])
    tr = pd.DataFrame(trades, columns=["date", "symbol", "pnl", "kind"])
    return e, tr, killed


def summarize(e: pd.Series, tr: pd.DataFrame, rf: pd.Series) -> dict:
    yrs = len(e) / 252
    ret = e.pct_change().dropna()
    ex = ret - rf.reindex(ret.index).fillna(0)
    dd = (e - e.cummax())
    yearly = e.groupby(e.index.year).last().diff()
    yearly.iloc[0] = e.groupby(e.index.year).last().iloc[0] - e.iloc[0]
    return {
        "end_equity": round(e.iloc[-1], 2), "cagr": round((e.iloc[-1] / e.iloc[0]) ** (1 / yrs) - 1, 4),
        "sharpe": round(ex.mean() / ex.std() * np.sqrt(252), 3) if ex.std() > 0 else 0.0,
        "max_dd_dollars": round(dd.min(), 2), "max_dd_pct": round((e / e.cummax() - 1).min(), 4),
        "trades_per_week": round(len(tr) / (yrs * 52), 2), "win_rate": round((tr.pnl > 0).mean(), 3) if len(tr) else 0,
        "avg_trade": round(tr.pnl.mean(), 3) if len(tr) else 0, "worst_trade": round(tr.pnl.min(), 2) if len(tr) else 0,
        "worst_day": round(e.diff().min(), 2), "worst_week": round(e.resample("W").last().diff().min(), 2),
        "years_up": f"{int((yearly > 0).sum())}/{len(yearly)}", "stops": int((tr.kind == "stop").sum()) if len(tr) else 0,
    }
