"""Strategy families as weight generators. Every function returns target weights (rows = dates,
columns = tradable assets) decided at each close from data up to that close only.

Leveraged exposure is expressed through synthetic daily-reset leveraged sleeves (``SPYx2``,
``SPYx3``, ``QQQx3`` ...), which model holding a 2x/3x ETF with no margin account. Their returns
are built by :func:`add_leveraged`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_leveraged(R: pd.DataFrame, rf: pd.Series, bases=("SPY", "QQQ"), levels=(2, 3),
                  fee: float = 0.0095, spread: float = 0.008) -> pd.DataFrame:
    """Synthetic L x daily-reset ETF: L*r - (L-1)*(rf + spread) - fee. With spread 0.8% and fee
    0.95% this tracked UPRO/TQQQ/SSO/QLD slightly conservatively over their live history."""
    out = R.copy()
    for b in bases:
        for L in levels:
            out[f"{b}x{L}"] = L * R[b] - (L - 1) * (rf + spread / 252) - fee / 252
    return out


def exposure_to_weights(expo: pd.Series, base: str) -> pd.DataFrame:
    """Map a target exposure E in [0, 3] on ``base`` to cash-account holdings of base and base x3."""
    e = expo.clip(0, 3)
    f3 = ((e - 1) / 2).clip(lower=0)
    w1 = e.where(e <= 1, 1 - f3)
    return pd.DataFrame({base: w1, f"{base}x3": f3})


def tr_index(R: pd.Series) -> pd.Series:
    return (1 + R.fillna(0)).cumprod()


# ---- F1 trend timing --------------------------------------------------------------------------
def trend_signal(px: pd.Series, kind: str, n: int) -> pd.Series:
    if kind == "sma":
        return (px > px.rolling(n).mean()).astype(float)
    if kind == "tsmom":  # n in trading days
        return (px / px.shift(n) - 1 > 0).astype(float)
    raise ValueError(kind)


def trend_timing(R, base, kind, n, lev, off_asset=None):
    px = tr_index(R[base])
    sig = trend_signal(px, kind, n)
    w = pd.DataFrame({base if lev == 1 else f"{base}x{lev}": sig})
    if off_asset:
        w[off_asset] = 1 - sig
    return w


# ---- F2 volatility targeting -------------------------------------------------------------------
def vol_target(R, base, target, lb, max_lev, trend_n=None):
    rv = R[base].rolling(lb).std() * np.sqrt(252)
    e = (target / rv).clip(upper=max_lev)
    if trend_n:
        px = tr_index(R[base])
        e = e * (px > px.rolling(trend_n).mean())
    return exposure_to_weights(e, base)


# ---- F3 dual momentum ---------------------------------------------------------------------------
def month_ends(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    s = pd.Series(idx, index=idx)
    return pd.DatetimeIndex(s.groupby(idx.to_period("M")).max().values)


def dual_momentum(R, lb_days, lev=1, risky=("SPY", "EFA"), safe="IEF"):
    px = pd.DataFrame({k: tr_index(R[k]) for k in list(risky) + [safe]})
    mom = px / px.shift(lb_days) - 1
    me = month_ends(R.index)
    rows = {}
    for t in me:
        m = mom.loc[t]
        if m[list(risky)].isna().any():
            continue
        best = m[list(risky)].idxmax()
        rf_mom = 0.0  # absolute test vs T-bill approximated by zero excess (conservative toward risk)
        pick = best if m[best] > rf_mom else safe
        rows[t] = {pick: 1.0}
    w = pd.DataFrame(rows).T.fillna(0.0)
    if lev != 1:
        for k in risky:
            if k in w and k in ("SPY", "QQQ"):
                w[f"{k}x{lev}"] = w.pop(k)
    return w


# ---- F4 cross-sectional rotation ---------------------------------------------------------------
def rotation(R, universe, lbs, top, abs_filter, safe="IEF"):
    px = pd.DataFrame({k: tr_index(R[k]) for k in universe})
    avail = R[universe].notna().rolling(max(lbs) + 1).sum() >= max(lbs)
    score = sum(px / px.shift(lb) - 1 for lb in lbs) / len(lbs)
    score = score.where(avail)
    me = month_ends(R.index)
    rows = {}
    for t in me:
        s = score.loc[t].dropna()
        if len(s) < top + 2:
            continue
        picks = s.nlargest(top)
        w = {}
        for k, v in picks.items():
            if abs_filter and v <= 0:
                w[safe] = w.get(safe, 0) + 1 / top
            else:
                w[k] = w.get(k, 0) + 1 / top
        rows[t] = w
    return pd.DataFrame(rows).T.fillna(0.0)


# ---- F5 risk parity ------------------------------------------------------------------------------
def risk_parity(R, assets, target, lb=60, max_lev=3.0, trend_n=None):
    vol = R[assets].rolling(lb).std() * np.sqrt(252)
    inv = 1 / vol
    w = inv.div(inv.sum(axis=1), axis=0)
    if trend_n:
        px = pd.DataFrame({k: tr_index(R[k]) for k in assets})
        w = w * (px > px.rolling(trend_n).mean())
    cov_vol = (R[assets].fillna(0) * w.shift(0).fillna(0)).sum(axis=1).rolling(lb).std() * np.sqrt(252)
    scale = (target / cov_vol).clip(upper=max_lev).fillna(0)
    me = month_ends(R.index)
    out = w.mul(scale, axis=0).loc[me]
    return out.dropna(how="all")


# ---- F6 short-term mean reversion ---------------------------------------------------------------
def rsi(px: pd.Series, n: int) -> pd.Series:
    d = px.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def mean_reversion(R, close, base, entry, exit_rsi, trend_filter, lev):
    px = tr_index(R[base])
    r2 = rsi(px, 2)
    up = px > px.rolling(200).mean() if trend_filter else pd.Series(True, index=px.index)
    pos = np.zeros(len(px))
    inpos = False
    r2v, upv = r2.to_numpy(), up.to_numpy()
    for i in range(len(px)):
        if not inpos and r2v[i] < entry and upv[i]:
            inpos = True
        elif inpos and r2v[i] > exit_rsi:
            inpos = False
        pos[i] = 1.0 if inpos else 0.0
    s = pd.Series(pos, index=px.index)
    col = base if lev == 1 else f"{base}x{lev}"
    return pd.DataFrame({col: s})


# ---- F7 calendar ---------------------------------------------------------------------------------
def turn_of_month(R, base, days_before, days_after, lev):
    """Hold over the last ``days_before`` and first ``days_after`` weekdays of each month.

    Positions come from the weekday calendar (exchange holidays are ignored), so they are known in
    advance and do not depend on where the data starts or ends.
    """
    idx = R.index
    d = idx.values.astype("datetime64[D]")
    month_start = idx.to_period("M").to_timestamp().values.astype("datetime64[D]")
    next_month = (idx.to_period("M") + 1).to_timestamp().values.astype("datetime64[D]")
    pos_in_month = np.busday_count(month_start, d) + 1
    from_end = np.busday_count(d, next_month) - 1  # 0 on the last weekday
    in_window = pd.Series((from_end < days_before) | (pos_in_month <= days_after), index=idx)
    s = in_window.shift(-1).fillna(False).astype(float)  # row t = hold over day t+1
    col = base if lev == 1 else f"{base}x{lev}"
    return pd.DataFrame({col: s})


# ---- F8 volatility risk premium regime -------------------------------------------------------------
def vrp_regime(R, vix, base, threshold, lev, rv_lb=20):
    rv = R[base].rolling(rv_lb).std() * np.sqrt(252) * 100
    on = ((vix - rv) > threshold).astype(float)
    return exposure_to_weights(on * lev, base) if lev > 1 else pd.DataFrame({base: on})


def vix_level(R, vix, base, cap, lev):
    on = (vix < cap).astype(float)
    return exposure_to_weights(on * lev, base) if lev > 1 else pd.DataFrame({base: on})
