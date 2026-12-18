"""Vectorized daily portfolio simulation with costs, financing, walk-forward and bootstrap tests.

Conventions:
- ``weights`` row t is the target allocation decided from data up to and including close t.
- With ``lag=1`` the trade happens at close t+1 and earns returns from t+2 (conservative: no use of
  the close you trade at). ``lag=0`` trades at close t (needs a market-on-close order placed from a
  near-close estimate of the signal).
- Uninvested weight earns the T-bill rate; negative cash (leverage) pays T-bill + ``borrow_spread``.
- Cost per unit of turnover is ``cost_bps`` (half spread + slippage + fees) per asset.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

TD = 252


def simulate(
    weights: pd.DataFrame,
    rets: pd.DataFrame,
    rf: pd.Series,
    cost_bps: dict[str, float] | float = 5.0,
    borrow_spread: float = 0.015,
    lag: int = 1,
) -> pd.Series:
    w = weights.reindex(rets.index).ffill().fillna(0.0).shift(lag + 1).fillna(0.0)
    cols = list(w.columns)
    r = rets[cols].fillna(0.0)
    gross = (w * r).sum(axis=1)
    cash = 1.0 - w.sum(axis=1)
    fin = np.where(cash >= 0, cash * rf, cash * (rf + borrow_spread / TD))
    # turnover against drifted weights
    drift = (w.shift(1) * (1 + r.shift(1))).div((1 + gross.shift(1)).replace(0, np.nan), axis=0).fillna(0.0)
    turn = (w - drift).abs()
    if isinstance(cost_bps, dict):
        c = pd.Series({k: cost_bps.get(k, 5.0) for k in cols}) / 1e4
        tc = (turn * c).sum(axis=1)
    else:
        tc = turn.sum(axis=1) * cost_bps / 1e4
    return (gross + fin - tc).rename("ret")


@dataclass
class Perf:
    cagr: float
    vol: float
    sharpe: float  # excess over T-bill
    maxdd: float
    calmar: float
    worst_year: float
    turnover: float = float("nan")

    def row(self) -> dict:
        return {k: round(v, 4) for k, v in self.__dict__.items()}


def perf(ret: pd.Series, rf: pd.Series) -> Perf:
    ret = ret.dropna()
    if len(ret) < 20:
        return Perf(*(float("nan"),) * 6)
    eq = (1 + ret).cumprod()
    yrs = len(ret) / TD
    cagr = eq.iloc[-1] ** (1 / yrs) - 1 if eq.iloc[-1] > 0 else -1.0
    ex = ret - rf.reindex(ret.index).fillna(0)
    vol = ret.std() * math.sqrt(TD)
    sharpe = ex.mean() / ex.std() * math.sqrt(TD) if ex.std() > 0 else 0.0
    dd = (eq / eq.cummax() - 1).min()
    yearly = (1 + ret).groupby(ret.index.year).prod() - 1
    return Perf(cagr, vol, sharpe, dd, cagr / abs(dd) if dd < 0 else float("nan"), yearly.min())


def walk_forward(
    variants: dict[str, pd.Series],
    rf: pd.Series,
    oos_start: int,
    oos_end: int,
    score: str = "sharpe",
    min_train_years: int = 3,
) -> tuple[pd.Series, list[tuple[int, str]]]:
    """Anchored walk-forward: each OOS year uses the variant with the best in-sample score on all
    earlier data (from the first date any variant has data). Returns stitched OOS returns and picks."""
    df = pd.DataFrame(variants)
    out, picks = [], []
    for y in range(oos_start, oos_end + 1):
        train = df[df.index.year < y]
        test = df[df.index.year == y]
        if test.empty:
            continue
        best, best_s = None, -1e9
        for k in df.columns:
            tr = train[k].dropna()
            if len(tr) < min_train_years * TD:
                continue
            p = perf(tr, rf)
            s = getattr(p, score)
            if s > best_s:
                best, best_s = k, s
        if best is None:
            continue
        picks.append((y, best))
        out.append(test[best])
    return (pd.concat(out) if out else pd.Series(dtype=float)), picks


def block_bootstrap_pvalue(
    a: pd.Series, b: pd.Series, rf: pd.Series, n: int = 2000, block: int = 21, seed: int = 7, stat: str = "sharpe"
) -> float:
    """One-sided p-value that strategy ``a`` does NOT beat ``b`` on ``stat`` (sharpe or cagr),
    using a circular block bootstrap of paired daily returns (keeps cross-correlation)."""
    idx = a.dropna().index.intersection(b.dropna().index)
    A = (a[idx] - rf.reindex(idx).fillna(0)).to_numpy() if stat == "sharpe" else a[idx].to_numpy()
    B = (b[idx] - rf.reindex(idx).fillna(0)).to_numpy() if stat == "sharpe" else b[idx].to_numpy()
    T = len(idx)
    rng = np.random.default_rng(seed)
    nb = T // block + 1
    worse = 0
    for _ in range(n):
        starts = rng.integers(0, T, nb)
        ii = (starts[:, None] + np.arange(block)[None, :]).ravel()[:T] % T
        x, y = A[ii], B[ii]
        if stat == "sharpe":
            d = x.mean() / x.std() - y.mean() / y.std()
        else:
            d = np.log1p(x).mean() - np.log1p(y).mean()
        worse += d <= 0
    return worse / n
