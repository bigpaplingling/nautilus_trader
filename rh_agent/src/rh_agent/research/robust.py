"""Robustness checks for the families that beat SPY in ``run.py``: share of all parameter variants
that beat SPY, cost and execution-lag stress, extra pre-declared families, and yearly returns.

Usage: python -m rh_agent.research.robust PANEL.pkl OUT_DIR
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from rh_agent.research import strategies as S
from rh_agent.research.engine import perf, simulate, walk_forward
from rh_agent.research.run import COST, OOS, families, yr


def scaled(cost, k):
    return {a: v * k for a, v in cost.items()} | {"_default": 5 * k}


def sim_cost(w, R, rf, k, lag):
    c = {a: COST.get(a, 5.0) * k for a in w.columns}
    return simulate(w, R, rf, c, lag=lag)


def main(panel_path: str, out_dir: str) -> None:
    P = pd.read_pickle(panel_path)
    rf, vix, close, opn = P["rf"], P["vix"], P["close"], P["open"]
    R = S.add_leveraged(P["R"], rf)
    R["TLTx3"] = 3 * R["TLT"] - 2 * (rf + 0.008 / 252) - 0.0101 / 252  # TMF-like
    out = Path(out_dir)
    spy = yr(R["SPY"], *OOS)
    sp = perf(spy, rf)
    print(f"SPY OOS cagr {sp.cagr:.4f} sharpe {sp.sharpe:.3f} maxdd {sp.maxdd:.3f}")
    fams = families(R, close, vix)
    keep = [k for k in fams if k.startswith(("F1 trend SPY 2x", "F1 trend SPY 3x", "F1 trend QQQ",
                                               "F2 voltarget QQQ", "F5 risk parity", "F6 meanrev SPY 3x",
                                               "F6 meanrev QQQ 3x", "F8 vol-regime SPY 2x", "F8 vol-regime SPY 3x"))]
    rows = []
    for fam in keep:
        variants = fams[fam]
        for k_cost in (1, 2, 3):
            for dlag in (0, 1):
                sims = {k: sim_cost(w, R, rf, k_cost, lag + dlag) for k, (w, lag) in variants.items()}
                if k_cost == 1 and dlag == 0:
                    each = pd.DataFrame({k: perf(yr(s, *OOS), rf).row() for k, s in sims.items()}).T
                    share_cagr = (each.cagr > sp.cagr).mean()
                    share_sharpe = (each.sharpe > sp.sharpe).mean()
                oos, _ = walk_forward(sims, rf, *OOS)
                p = perf(oos, rf)
                rows.append({"family": fam, "cost_x": k_cost, "extra_lag": dlag, "cagr": p.cagr,
                             "sharpe": p.sharpe, "maxdd": p.maxdd,
                             "share_variants_beat_cagr": share_cagr, "share_variants_beat_sharpe": share_sharpe})
        print(fam, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "robustness.csv", index=False)
    with pd.option_context("display.width", 250):
        print(df.round(3).to_string())

    # Extra pre-declared single-spec families (no parameters chosen on this data)
    me = S.month_ends(R.index)
    qe = me[me.month.isin([3, 6, 9, 12])]
    extra = {
        "UPRO/TMF 55/45 quarterly (HFEA-style)": (pd.DataFrame({"SPYx3": 0.55, "TLTx3": 0.45}, index=qe), 0),
        "SMA200 SPY 3x, off=IEF (textbook spec)": (S.trend_timing(R, "SPY", "sma", 200, 3, "IEF"), 1),
        "SMA200 QQQ 3x, off=IEF (textbook spec)": (S.trend_timing(R, "QQQ", "sma", 200, 3, "IEF"), 1),
        "Risk parity SPY/TLT/GLD/DBC at 16% vol": (S.risk_parity(R, ["SPY", "TLT", "GLD", "DBC"], 0.16), 1),
        "Risk parity SPY/QQQ/TLT/GLD at 16% vol": (S.risk_parity(R, ["SPY", "QQQ", "TLT", "GLD"], 0.16), 1),
    }
    erows = []
    for name, (w, lag) in extra.items():
        s = yr(simulate(w, R, rf, COST, lag=lag), *OOS)
        p = perf(s, rf)
        erows.append({"spec": name, **p.row(), "cagr_h1": perf(yr(s, 2008, 2016), rf).cagr,
                      "cagr_h2": perf(yr(s, 2017, 2026), rf).cagr})
    # Overnight-only SPY: buy at close, sell at next open (2 trades a day)
    on = (opn["SPY"] / close["SPY"].shift(1) - 1).reindex(R.index)
    for bps in (0, 1, 2):
        s = yr(on - 2 * bps / 1e4, *OOS).dropna()
        p = perf(s, rf)
        erows.append({"spec": f"Overnight-only SPY, {bps} bps/side", **p.row(),
                      "cagr_h1": perf(yr(s, 2008, 2016), rf).cagr, "cagr_h2": perf(yr(s, 2017, 2026), rf).cagr})
    edf = pd.DataFrame(erows)
    edf.to_csv(out / "extra_specs.csv", index=False)
    with pd.option_context("display.width", 250):
        print(edf.round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
