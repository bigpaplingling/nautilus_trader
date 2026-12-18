"""Support and resistance families (F9-F12), scored the same way as ``run.py`` and ``robust.py``.

Usage: python -m rh_agent.research.run_sr PANEL.pkl OUT_DIR  (PANEL must hold ``high`` and ``low``)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from rh_agent.research import strategies as S
from rh_agent.research.engine import block_bootstrap_pvalue, perf, simulate, walk_forward
from rh_agent.research.run import COST, HALVES, OOS, yr


def sr_families(high, low, close):
    F = {}
    pairs = [(n, m) for n in (20, 55, 100, 200) for m in (10, 20, 50) if m < n]
    for base in ("SPY", "QQQ"):
        for lev in (1, 3):
            tag = f"{base} {lev}x"
            F[f"F9 Donchian breakout {tag}"] = {
                f"in{n}-out{m}": (S.donchian(high, low, close, base, n, m, lev), 1) for n, m in pairs}
            F[f"F10 swing high/low break {tag}"] = {
                f"k{k}": (S.swing_break(high, low, close, base, k, lev), 1) for k in (2, 3, 5, 10, 20)}
            F[f"F11 support bounce {tag}"] = {
                f"n{n}-band{b}-stop{s}": (S.support_bounce(high, low, close, base, n, b, s, 20, lev), 0)
                for n in (20, 50, 100) for b in (0.0, 0.01) for s in (0.03, 0.06)}
            F[f"F12 pivot points {tag}"] = {
                f"{p}-{mode}-{lv}": (S.pivot_trade(high, low, close, base, p, mode, lv, lev), 0 if mode == "revert" else 1)
                for p in ("D", "W") for mode, lvls in (("revert", ("S1", "S2")), ("break", ("R1", "R2"))) for lv in lvls}
    uni = ["SPY", "QQQ", "IWM", "EFA", "EEM", "VNQ", "GLD", "DBC", "TLT", "IEF"]
    F["F9 Donchian breakout 10-ETF basket 1x"] = {
        f"in{n}-out{m}": (S.donchian_basket(high, low, close, uni, n, m), 1) for n, m in pairs}
    return F


def main(panel_path: str, out_dir: str) -> None:
    P = pd.read_pickle(panel_path)
    rf = P["rf"]
    R = S.add_leveraged(P["R"], rf)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    spy = R["SPY"]
    sp = perf(yr(spy, *OOS), rf)
    sb_h = [perf(yr(spy, *h), rf).cagr for h in HALVES]
    rows, picks_all, n_total = [], {}, 0
    for fam, variants in sr_families(P["high"], P["low"], P["close"]).items():
        n_total += len(variants)
        res = {}
        for k_cost, dlag in ((1, 0), (3, 0), (1, 1)):
            sims = {k: simulate(w, R, rf, {a: COST.get(a, 5.0) * k_cost for a in w.columns}, lag=lag + dlag)
                    for k, (w, lag) in variants.items()}
            oos, picks = walk_forward(sims, rf, *OOS)
            res[(k_cost, dlag)] = (oos, picks, sims)
        oos, picks, sims = res[(1, 0)]
        picks_all[fam] = picks
        each = pd.DataFrame({k: perf(yr(s, *OOS), rf).row() for k, s in sims.items()}).T
        p = perf(oos, rf)
        h = [perf(yr(oos, *hh), rf).cagr for hh in HALVES]
        expo = pd.concat([w.sum(axis=1) for w, _ in variants.values()]).mean()
        rows.append({
            "family": fam, "variants": len(variants), **p.row(), "cagr_h1": h[0], "cagr_h2": h[1],
            "cagr_cost3x": perf(res[(3, 0)][0], rf).cagr, "cagr_lag+1": perf(res[(1, 1)][0], rf).cagr,
            "share_variants_beat_cagr": (each.cagr > sp.cagr).mean(),
            "avg_time_in_market": expo,
            "p_cagr": block_bootstrap_pvalue(oos, spy, rf, n=500, stat="cagr"),
            "wins": bool(p.cagr > sp.cagr and h[0] > sb_h[0] and h[1] > sb_h[1]
                         and perf(res[(3, 0)][0], rf).cagr > sp.cagr and perf(res[(1, 1)][0], rf).cagr > sp.cagr),
        })
        print(fam, round(p.cagr, 4), round(p.maxdd, 3), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "support_resistance_summary.csv", index=False)
    (out / "support_resistance_picks.json").write_text(json.dumps(picks_all, indent=1))
    print(f"SPY OOS cagr {sp.cagr:.4f} sharpe {sp.sharpe:.3f} halves {sb_h}; variants tried: {n_total}")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(df.round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
