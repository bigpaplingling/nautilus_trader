"""Frequent-trading families for a small account (F13-F16): ETF dip-buying baskets, weekly ETF
rotation, and model-priced weekly index put credit spreads.

Execution choices modelled:
- ``close``: trade at the signal day's close (needs an order placed minutes before the close from a
  near-close estimate of the signal).
- ``next_open``: decide at the close, trade at the next day's open.
- ``next_close``: decide at the close, trade at the next day's close.

Small-account costs: a per-side spread/slippage in bps plus the regulatory sale fees (SEC + FINRA
TAF), which round up to at least $0.01 each per sale, so they cost relatively more on a $20-$40 order.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from rh_agent.research.strategies import rsi

# Liquid ETFs (all pass the project's $20M ADV and 0.10% spread filter)
BASKET = ["SPY", "QQQ", "IWM", "DIA", "MDY", "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]
SECTORS = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]
SPREAD_BPS = {"SPY": 1.0, "QQQ": 1.0, "IWM": 1.5, "DIA": 1.5, "MDY": 3.0}  # per side; sectors default 3


def small_account_cost_bps(symbol: str, order_dollars: float) -> float:
    """Per-side cost in bps of an order of ``order_dollars``: half spread + 1 bp slippage, plus the
    two $0.01-minimum sale fees spread over the round trip (so half of $0.02 per side)."""
    fees = 0.01 / order_dollars * 1e4  # $0.02 per round trip -> $0.01 per side on average
    return SPREAD_BPS.get(symbol, 3.0) / 2 + 1.0 + fees


def simulate_exec(weights: pd.DataFrame, close: pd.DataFrame, opn: pd.DataFrame, R: pd.DataFrame,
                  rf: pd.Series, how: str, cost_bps: dict[str, float]) -> pd.Series:
    """Portfolio daily returns for target ``weights`` (row t = decided at close t) under ``how``."""
    cols = list(weights.columns)
    W = weights.reindex(R.index).ffill().fillna(0.0)
    r_cc = R[cols].fillna(0.0)  # close-to-close total return
    if how == "close":
        held = W.shift(1).fillna(0.0)
        gross = (held * r_cc).sum(axis=1)
        trade = (W - W.shift(1)).abs().shift(1).fillna(0.0)
    elif how == "next_close":
        held = W.shift(2).fillna(0.0)
        gross = (held * r_cc).sum(axis=1)
        trade = (W.shift(1) - W.shift(2)).abs().shift(1).fillna(0.0)
    elif how == "next_open":
        on = (opn[cols] / close[cols].shift(1) - 1).fillna(0.0)  # overnight, dividends ignored
        intra = (close[cols] / opn[cols] - 1).fillna(0.0)
        div_part = (r_cc - (close[cols] / close[cols].shift(1) - 1)).fillna(0.0)
        old, new = W.shift(2).fillna(0.0), W.shift(1).fillna(0.0)
        gross = (old * (on + div_part)).sum(axis=1) + (new * intra).sum(axis=1)
        trade = (new - old).abs()
    else:
        raise ValueError(how)
    c = pd.Series({k: cost_bps.get(k, 5.0) for k in cols}) / 1e4
    tc = (trade * c).sum(axis=1)
    cash = (1 - held.sum(axis=1)) if how != "next_open" else (1 - W.shift(1).fillna(0).sum(axis=1))
    return gross + cash.clip(lower=0) * rf - tc


def _slots(signal_in: pd.DataFrame, signal_out: pd.DataFrame, max_slots: int) -> pd.DataFrame:
    """Stateful basket: each asset enters on ``signal_in`` and leaves on ``signal_out``; at most
    ``max_slots`` positions, each 1/max_slots of equity. New entries beyond free slots are skipped."""
    cols = signal_in.columns
    si, so = signal_in.to_numpy(), signal_out.to_numpy()
    pos = np.zeros(si.shape)
    held = np.zeros(len(cols), bool)
    for i in range(len(si)):
        held &= ~so[i]
        free = max_slots - held.sum()
        if free > 0:
            cand = np.where(si[i] & ~held)[0]
            for j in cand[:free]:
                held[j] = True
        pos[i] = held / max_slots
    return pd.DataFrame(pos, index=signal_in.index, columns=cols)


def rsi2_basket(close, high, low, entry, exit_, trend, slots, universe=BASKET):
    c = close[universe]
    r2 = c.apply(lambda s: rsi(s, 2))
    up = c > c.rolling(200).mean() if trend else pd.DataFrame(True, index=c.index, columns=universe)
    return _slots((r2 < entry) & up & c.notna(), r2 > exit_, slots)


def ibs_basket(close, high, low, thr, trend, exit_ibs, slots, universe=BASKET):
    """Internal bar strength (close - low) / (high - low): buy a close near the day's low."""
    c, h, lo = close[universe], high[universe], low[universe]
    ibs = (c - lo) / (h - lo).replace(0, np.nan)
    up = c > c.rolling(200).mean() if trend else pd.DataFrame(True, index=c.index, columns=universe)
    return _slots((ibs < thr) & up & c.notna(), (ibs > exit_ibs) | (c > h.shift(1)), slots)


def lowest_close_basket(close, high, low, n, trend, slots, universe=BASKET):
    """Buy an n-day lowest close; exit on a close above the prior day's high or after the slot logic."""
    c, h = close[universe], high[universe]
    entry = c <= c.rolling(n).min()
    up = c > c.rolling(200).mean() if trend else pd.DataFrame(True, index=c.index, columns=universe)
    return _slots(entry & up & c.notna(), c > h.shift(1), slots)


def weekly_rotation(R, universe, lb_weeks, top, mode):
    """Every Friday (last trading day of the week) hold ``top`` sectors ranked by the last
    ``lb_weeks`` weeks' total return: ``mom`` = winners, ``rev`` = losers."""
    px = (1 + R[universe].fillna(0)).cumprod()
    wk = R.index.to_period("W")
    fridays = pd.Series(R.index, index=R.index).groupby(wk).max()
    rows = {}
    for t in fridays.values:
        t = pd.Timestamp(t)
        i = R.index.get_loc(t)
        if i < 5 * lb_weeks + 1:
            continue
        ret = px.iloc[i] / px.iloc[i - 5 * lb_weeks] - 1
        pick = ret.nlargest(top) if mode == "mom" else ret.nsmallest(top)
        rows[t] = {k: 1 / top for k in pick.index}
    return pd.DataFrame(rows).T.fillna(0.0)


# ---- weekly put credit spreads (model-priced) ------------------------------------------------------
_N = np.vectorize(lambda x: 0.5 * math.erfc(-x / math.sqrt(2)))


def skew_iv(vix: float, z: float) -> float:
    """Implied vol for a put ``z`` standard moves from spot (z < 0 for OTM puts), as a multiple of
    VIX: 0.88 - 0.19 z. Fitted to one snapshot of XSP 1-week puts (2026-12-17, VIX 20.4); the true
    skew moves over time, which is the main model risk here."""
    return vix / 100 * max(0.88 - 0.19 * z, 0.5)


def bs_put(S, K, T, r, s):
    d1 = (math.log(S / K) + (r + s * s / 2) * T) / (s * math.sqrt(T))
    d2 = d1 - s * math.sqrt(T)
    return K * math.exp(-r * T) * float(_N(-d2)) - S * float(_N(-d1)), float(_N(d1)) - 1


def put_spread_weekly(close: pd.Series, vix: pd.Series, rf: pd.Series, target_delta: float, width: float,
                      account: float = 200.0, slip_per_leg: float = 0.03, fee_per_contract: float = 0.40,
                      vrp_filter: bool = False, R: pd.Series | None = None) -> tuple[pd.Series, pd.DataFrame]:
    """Sell one 1-contract put spread (``width`` index points, multiplier 100) each week at the last
    close of the week, expiring at the next week's last close (cash-settled, European, like XSP).
    Returns weekly account returns (on ``account`` dollars, idle cash at T-bill) and a trade table."""
    wk = close.index.to_period("W")
    ends = pd.Series(close.index, index=close.index).groupby(wk).max().values
    trades = []
    rv = (R.rolling(20).std() * math.sqrt(252) * 100) if R is not None else None
    for a, b in zip(ends[:-1], ends[1:]):
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        S, V = close[a], vix.get(a, np.nan)
        T = max((b - a).days, 1) / 365
        r = rf.get(a, 0.0) * 252
        if np.isnan(V) or np.isnan(S):
            continue
        if vrp_filter and (rv is None or not V > rv.get(a, np.inf)):
            trades.append({"open": a, "close": b, "pnl": 0.0, "traded": False})
            continue
        # find short strike with |delta| closest to target
        best = None
        for K in np.arange(math.floor(S), math.floor(S * 0.80), -1.0):
            z = math.log(K / S) / (V / 100 * math.sqrt(T))
            p, d = bs_put(S, K, T, r, skew_iv(V, z))
            if best is None or abs(abs(d) - target_delta) < abs(abs(best[2]) - target_delta):
                best = (K, p, d)
            if abs(d) < target_delta * 0.5:
                break
        Ks = best[0]
        Kl = Ks - width
        zl = math.log(Kl / S) / (V / 100 * math.sqrt(T))
        pl, _ = bs_put(S, Kl, T, r, skew_iv(V, zl))
        credit = (best[1] - pl - 2 * slip_per_leg) * 100
        ST = close[b]
        loss = (max(0.0, Ks - ST) - max(0.0, Kl - ST)) * 100
        fees = 2 * fee_per_contract  # open two legs; cash settlement at expiry has no closing trade
        trades.append({"open": a, "close": b, "short": Ks, "long": Kl, "spot": S, "settle": ST, "vix": V,
                       "credit": credit, "loss": loss, "fees": fees, "pnl": credit - loss - fees, "traded": True})
    tdf = pd.DataFrame(trades)
    weekly = pd.Series([t["pnl"] / account for t in trades], index=[t["close"] for t in trades])
    return weekly, tdf
