"""Run every pre-registered strategy family, walk-forward select within each family, and score
out-of-sample against SPY buy-and-hold.

Usage: python -m rh_agent.research.run PANEL.pkl OUT_DIR
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from rh_agent.research import strategies as S
from rh_agent.research.engine import block_bootstrap_pvalue, perf, simulate, walk_forward

OOS = (2008, 2026)
HALVES = ((2008, 2016), (2017, 2026))
COST = {"SPY": 2, "QQQ": 2, "IEF": 3, "TLT": 3}  # bps per unit turnover; everything else 5


def families(R, close, vix):
    F = {}
    # F1 trend timing, per base and leverage
    for base in ("SPY", "QQQ"):
        for lev in (1, 2, 3):
            fam = {}
            for kind, ns in (("sma", (50, 100, 150, 200, 250)), ("tsmom", (63, 126, 189, 252))):
                for n in ns:
                    for off in (None, "IEF"):
                        fam[f"{kind}{n}-off{off or 'cash'}"] = (S.trend_timing(R, base, kind, n, lev, off), 1)
            F[f"F1 trend {base} {lev}x"] = fam
    # F2 vol targeting (with and without trend filter)
    for base in ("SPY", "QQQ"):
        for tf in (None, 200):
            fam = {}
            for tgt in (0.10, 0.15, 0.20, 0.25):
                for lb in (20, 60):
                    for ml in (1.5, 2.0, 3.0):
                        fam[f"tgt{tgt}-lb{lb}-max{ml}"] = (S.vol_target(R, base, tgt, lb, ml, tf), 1)
            F[f"F2 voltarget {base}{' +trend200' if tf else ''}"] = fam
    # F3 dual momentum
    for lev in (1, 2, 3):
        F[f"F3 dual momentum {lev}x"] = {f"lb{lb}": (S.dual_momentum(R, lb, lev), 1) for lb in (126, 189, 252)}
    # F4 rotation
    uni = ["SPY", "QQQ", "IWM", "EFA", "EEM", "VNQ", "GLD", "DBC", "TLT", "IEF"]
    sectors = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]
    for name, u in (("cross-asset", uni), ("sectors", sectors)):
        fam = {}
        for lbs in ((63,), (126,), (252,), (21, 63, 126, 252)):
            for top in (1, 2, 3):
                for af in (False, True):
                    fam[f"lb{'+'.join(map(str, lbs))}-top{top}-abs{int(af)}"] = (S.rotation(R, u, lbs, top, af), 1)
        F[f"F4 rotation {name}"] = fam
    # F5 risk parity
    for tf in (None, 200):
        fam = {}
        for assets in (("SPY", "TLT", "GLD", "DBC"), ("SPY", "IEF", "GLD"), ("SPY", "QQQ", "TLT", "GLD")):
            for tgt in (0.08, 0.10, 0.12, 0.15):
                fam[f"{'-'.join(assets)}-tgt{tgt}"] = (S.risk_parity(R, list(assets), tgt, trend_n=tf), 1)
        F[f"F5 risk parity{' +trend200' if tf else ''}"] = fam
    # F6 mean reversion (lag 0 = market-on-close at the signal day)
    for base in ("SPY", "QQQ"):
        for lev in (1, 2, 3):
            fam = {}
            for e in (5, 10, 15):
                for x in (50, 70):
                    for tf in (False, True):
                        fam[f"rsi2<{e}-exit>{x}-trend{int(tf)}"] = (S.mean_reversion(R, close, base, e, x, tf, lev), 0)
            F[f"F6 meanrev {base} {lev}x"] = fam
    # F7 turn of month
    for lev in (1, 2, 3):
        F[f"F7 turn-of-month SPY {lev}x"] = {
            f"b{b}-a{a}": (S.turn_of_month(R, "SPY", b, a, lev), 0) for b in (1, 2, 3, 4) for a in (3, 5)}
    # F8 VRP / VIX regimes
    for lev in (1, 2, 3):
        fam = {f"vrp>{t}": (S.vrp_regime(R, vix, "SPY", t, lev), 1) for t in (0, 2, 4)}
        fam.update({f"vix<{c}": (S.vix_level(R, vix, "SPY", c, lev), 1) for c in (20, 25, 30)})
        F[f"F8 vol-regime SPY {lev}x"] = fam
    return F


def yr(s, a, b):
    return s[(s.index.year >= a) & (s.index.year <= b)]


def main(panel_path: str, out_dir: str) -> None:
    P = pd.read_pickle(panel_path)
    rf, vix, close = P["rf"], P["vix"], P["close"]
    R = S.add_leveraged(P["R"], rf)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    bench = {
        "SPY buy-and-hold": R["SPY"],
        "QQQ buy-and-hold": R["QQQ"],
        "SPY 2x daily (SSO-like) hold": R["SPYx2"],
        "SPY 3x daily (UPRO-like) hold": R["SPYx3"],
        "60/40 SPY/IEF monthly": simulate(pd.DataFrame({"SPY": 0.6, "IEF": 0.4}, index=S.month_ends(R.index)), R, rf, COST),
    }
    spy = R["SPY"]
    rows, curves, picks_all = [], {}, {}
    for name, b in bench.items():
        o = yr(b, *OOS)
        p = perf(o, rf)
        rows.append({"family": name, "variants": 0, **p.row(),
                     "cagr_h1": perf(yr(b, *HALVES[0]), rf).cagr, "cagr_h2": perf(yr(b, *HALVES[1]), rf).cagr,
                     "p_sharpe": float("nan"), "p_cagr": float("nan")})
        curves[name] = o
    n_total = 0
    for fam, variants in families(R, close, vix).items():
        sims = {k: simulate(w, R, rf, COST, lag=lag) for k, (w, lag) in variants.items()}
        n_total += len(sims)
        oos, picks = walk_forward(sims, rf, OOS[0], OOS[1])
        picks_all[fam] = picks
        p = perf(oos, rf)
        rows.append({
            "family": fam, "variants": len(sims), **p.row(),
            "cagr_h1": perf(yr(oos, *HALVES[0]), rf).cagr, "cagr_h2": perf(yr(oos, *HALVES[1]), rf).cagr,
            "p_sharpe": block_bootstrap_pvalue(oos, spy, rf, n=500, stat="sharpe"),
            "p_cagr": block_bootstrap_pvalue(oos, spy, rf, n=500, stat="cagr"),
        })
        curves[fam] = oos
        print(fam, round(p.cagr, 4), round(p.sharpe, 3), round(p.maxdd, 3), flush=True)
    df = pd.DataFrame(rows)
    sb = df.iloc[0]
    df["beats_spy_cagr"] = df.cagr > sb.cagr
    df["beats_spy_sharpe"] = df.sharpe > sb.sharpe
    df["beats_both_halves"] = (df.cagr_h1 > sb.cagr_h1) & (df.cagr_h2 > sb.cagr_h2)
    df.to_csv(out / "summary.csv", index=False)
    pd.DataFrame(curves).to_pickle(out / "oos_returns.pkl")
    (out / "picks.json").write_text(json.dumps(picks_all, indent=1))
    print("variants tried:", n_total)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(df.round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
