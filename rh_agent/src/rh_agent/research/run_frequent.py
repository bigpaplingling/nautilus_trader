"""Score the frequent-trading families (F13-F17) for a $200 account.

Usage: python -m rh_agent.research.run_frequent PANEL.pkl OUT_DIR
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from rh_agent.research import short_horizon as H
from rh_agent.research.engine import block_bootstrap_pvalue, perf, walk_forward
from rh_agent.research.run import HALVES, OOS, yr

ACCOUNT = 200.0


def costs_for(cols, slots, k=1.0):
    return {c: H.small_account_cost_bps(c, ACCOUNT / slots) * k for c in cols}


def trade_stats(w: pd.DataFrame, start=OOS[0]):
    w = w[w.index.year >= start]
    entries = ((w > 0) & (w.shift(1).fillna(0) == 0)).sum().sum()
    weeks = len(w) / 5
    return entries / weeks


def etf_families(P):
    close, high, low, R = P["close"], P["high"], P["low"], P["R"]
    F = {}
    F["F13 RSI(2) dip basket, 14 ETFs"] = {
        f"rsi<{e}-exit>{x}-trend{int(t)}": (H.rsi2_basket(close, high, low, e, x, t, 5), 5)
        for e in (5, 10, 20) for x in (50, 70) for t in (False, True)}
    F["F14 IBS (close near low) basket, 14 ETFs"] = {
        f"ibs<{th}-trend{int(t)}-exit{x}": (H.ibs_basket(close, high, low, th, t, x, 5), 5)
        for th in (0.1, 0.2) for t in (False, True) for x in (0.5, 0.8)}
    F["F15 n-day low basket, 14 ETFs"] = {
        f"low{n}-trend{int(t)}": (H.lowest_close_basket(close, high, low, n, t, 5), 5)
        for n in (3, 5, 10) for t in (False, True)}
    F["F16 weekly sector rotation"] = {
        f"{m}-lb{lb}w-top{top}": (H.weekly_rotation(R, H.SECTORS, lb, top, m), top)
        for lb in (1, 4) for top in (1, 3) for m in ("mom", "rev")}
    return F


def main(panel_path: str, out_dir: str) -> None:
    P = pd.read_pickle(panel_path)
    rf, R, close, opn = P["rf"], P["R"], P["close"], P["open"]
    out = Path(out_dir)
    spy = R["SPY"]
    sp = perf(yr(spy, *OOS), rf)
    sph = [perf(yr(spy, *h), rf).cagr for h in HALVES]
    cash = rf.copy()
    rows, picks_all, n_total = [], {}, 0
    for fam, variants in etf_families(P).items():
        n_total += len(variants)
        res = {}
        for how, k in (("close", 1), ("close", 2), ("next_open", 1), ("next_close", 1)):
            sims = {name: H.simulate_exec(w, close, opn, R, rf, how, costs_for(w.columns, slots, k))
                    for name, (w, slots) in variants.items()}
            res[(how, k)] = (walk_forward(sims, rf, *OOS), sims)
        (oos, picks), sims = res[("close", 1)]
        picks_all[fam] = picks
        p = perf(oos, rf)
        each = pd.DataFrame({k: perf(yr(s, *OOS), rf).row() for k, s in sims.items()}).T
        freq = np.mean([trade_stats(variants[n][0]) for _, n in picks])
        yearly = (1 + oos).groupby(oos.index.year).prod() - 1 - (1 + rf.reindex(oos.index)).groupby(oos.index.year).prod() + 1
        rows.append({
            "family": fam, "variants": len(variants), "cagr": p.cagr, "sharpe": p.sharpe, "maxdd": p.maxdd,
            "worst_year": p.worst_year, "cagr_h1": perf(yr(oos, *HALVES[0]), rf).cagr, "cagr_h2": perf(yr(oos, *HALVES[1]), rf).cagr,
            "cagr_cost2x": perf(res[("close", 2)][0][0], rf).cagr,
            "cagr_next_open": perf(res[("next_open", 1)][0][0], rf).cagr,
            "cagr_next_close": perf(res[("next_close", 1)][0][0], rf).cagr,
            "entries_per_week": freq, "years_beat_tbills": f"{int((yearly > 0).sum())}/{len(yearly)}",
            "share_variants_positive_sharpe": float((each.sharpe > 0).mean()),
            "p_beats_tbills": block_bootstrap_pvalue(oos, cash, rf, n=500, stat="cagr"),
            "p_beats_spy": block_bootstrap_pvalue(oos, spy, rf, n=500, stat="cagr"),
        })
        print(fam, round(p.cagr, 4), round(p.sharpe, 3), flush=True)

    # F17 weekly put credit spreads, model-priced
    fam = "F17 weekly index put credit spread (model-priced)"
    vix, spx = P["vix"], close["SPY"]
    def daily(weekly):
        d = rf.copy()
        add = weekly.reindex(d.index).fillna(0.0)
        return (d + add)[d.index.year >= 2004]
    variants, stress = {}, {}
    for dlt in (0.05, 0.10, 0.20, 0.30):
        for wd in (1.0, 2.0):
            for vf in (False, True):
                name = f"delta{dlt}-width{int(wd)}-vrp{int(vf)}"
                wkl, tdf = H.put_spread_weekly(spx, vix, rf, dlt, wd, vrp_filter=vf, R=R["SPY"])
                variants[name] = daily(wkl)
                wk2, _ = H.put_spread_weekly(spx, vix * 0.85, rf, dlt, wd, slip_per_leg=0.06, vrp_filter=vf, R=R["SPY"])
                stress[name] = (daily(wk2), tdf)
    n_total += len(variants)
    (oos, picks) = walk_forward(variants, rf, *OOS)
    (oos_s, _) = walk_forward({k: v[0] for k, v in stress.items()}, rf, *OOS)
    picks_all[fam] = picks
    p = perf(oos, rf)
    tr = pd.concat([stress[n][1].assign(year=lambda d: d.close.dt.year).query("year == @y") for y, n in picks])
    tr = tr[tr.traded]
    yearly = (1 + oos).groupby(oos.index.year).prod() - 1 - (1 + rf.reindex(oos.index)).groupby(oos.index.year).prod() + 1
    rows.append({
        "family": fam, "variants": len(variants), "cagr": p.cagr, "sharpe": p.sharpe, "maxdd": p.maxdd,
        "worst_year": p.worst_year, "cagr_h1": perf(yr(oos, *HALVES[0]), rf).cagr, "cagr_h2": perf(yr(oos, *HALVES[1]), rf).cagr,
        "cagr_cost2x": perf(oos_s, rf).cagr, "cagr_next_open": np.nan, "cagr_next_close": np.nan,
        "entries_per_week": len(tr) / (len(oos) / 5), "years_beat_tbills": f"{int((yearly > 0).sum())}/{len(yearly)}",
        "share_variants_positive_sharpe": float(np.mean([perf(yr(s, *OOS), rf).sharpe > 0 for s in variants.values()])),
        "p_beats_tbills": block_bootstrap_pvalue(oos, cash, rf, n=500, stat="cagr"),
        "p_beats_spy": block_bootstrap_pvalue(oos, spy, rf, n=500, stat="cagr"),
    })
    tr.to_csv(out / "put_spread_trades_oos.csv", index=False)
    print(fam, round(p.cagr, 4), round(p.sharpe, 3), "hit", round((tr.pnl > 0).mean(), 3),
          "avg $", round(tr.pnl.mean(), 2), "worst $", round(tr.pnl.min(), 2), flush=True)
    each17 = pd.DataFrame({k: perf(yr(s, *OOS), rf).row() for k, s in variants.items()}).T
    print(each17[["cagr", "sharpe", "maxdd"]].round(3).to_string())

    df = pd.DataFrame(rows)
    df.to_csv(out / "frequent_summary.csv", index=False)
    (out / "frequent_picks.json").write_text(json.dumps({k: [(y, n) for y, n in v] for k, v in picks_all.items()}, indent=1))
    print(f"SPY OOS cagr {sp.cagr:.4f} sharpe {sp.sharpe:.3f} halves {sph}; T-bill cagr {perf(yr(rf, *OOS), rf).cagr:.4f}; variants {n_total}")
    with pd.option_context("display.width", 300, "display.max_columns", 30):
        print(df.round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
