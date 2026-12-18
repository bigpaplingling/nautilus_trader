"""Anchored walk-forward evaluation with a parameter grid.

For each test year, every parameter set in the grid is run on all earlier years (in-sample), the
best by in-sample Sharpe is chosen, and only that choice is run on the test year (out-of-sample).
The stitched out-of-sample years are the evidence; the in-sample numbers are not. The report
also gives the full grid's out-of-sample spread so parameter sensitivity is visible, and the
number of variants tried, so the reader can judge data-snooping.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, replace
from datetime import date
from typing import Any

from rh_agent.backtest.costs import CostModel
from rh_agent.backtest.data import Bar
from rh_agent.backtest.engine import BacktestConfig, run_backtest
from rh_agent.backtest.metrics import Stats, compute_stats, passive_benchmark
from rh_agent.backtest.strategies import STRATEGIES, realized_vol


def expand_grid(grid: dict[str, list[Any]]) -> list[dict[str, Any]]:
    keys = list(grid)
    return [dict(zip(keys, values, strict=True)) for values in itertools.product(*grid.values())]


@dataclass
class Fold:
    test_year: int
    chosen: dict[str, Any]
    in_sample: Stats
    out_of_sample: Stats
    grid_oos_pnl: list[float]
    benchmark_pnl: float


def _run(
    bars: list[Bar],
    strategy_name: str,
    params: dict[str, Any],
    config: BacktestConfig,
    costs: CostModel,
    dividends: dict[date, float] | None,
    vol: list[float],
    start: date,
    end: date,
    symbol: str,
) -> Stats:
    strategy = STRATEGIES[strategy_name](**params)
    cfg = replace(config, trade_start=start, trade_end=end)
    return compute_stats(run_backtest(bars, strategy, cfg, costs, dividends, symbol, vol))


def walk_forward(
    bars: list[Bar],
    strategy_name: str,
    grid: dict[str, list[Any]],
    config: BacktestConfig,
    costs: CostModel | None = None,
    dividends: dict[date, float] | None = None,
    min_train_years: int = 3,
    symbol: str = "",
) -> list[Fold]:
    costs = costs or CostModel()
    vol = realized_vol([b.close for b in bars])
    variants = expand_grid(grid)
    years = sorted({b.date.year for b in bars})
    first_day = bars[0].date
    folds: list[Fold] = []
    for test_year in years[min_train_years:]:
        is_end = date(test_year - 1, 12, 31)
        oos_start, oos_end = date(test_year, 1, 1), date(test_year, 12, 31)
        scored = [
            (
                _run(
                    bars, strategy_name, p, config, costs, dividends, vol, first_day, is_end, symbol
                ),
                p,
            )
            for p in variants
        ]
        best_is, best = max(scored, key=lambda sp: (sp[0].sharpe, sp[0].pnl))
        oos_all = [
            _run(bars, strategy_name, p, config, costs, dividends, vol, oos_start, oos_end, symbol)
            for p in variants
        ]
        oos = oos_all[variants.index(best)]
        idx = [i for i, b in enumerate(bars) if oos_start <= b.date <= oos_end]
        bench = passive_benchmark(bars, config.max_position, costs, idx[0], idx[-1], dividends)
        folds.append(
            Fold(test_year, best, best_is, oos, [s.pnl for s in oos_all], bench),
        )
    return folds


def summarize(folds: list[Fold], variants_tried: int) -> dict[str, Any]:
    oos_pnl = sum(f.out_of_sample.pnl for f in folds)
    bench = sum(f.benchmark_pnl for f in folds)
    trades = sum(f.out_of_sample.trades for f in folds)
    return {
        "variants_tried": variants_tried,
        "oos_years": [f.test_year for f in folds],
        "oos_total_pnl": round(oos_pnl, 2),
        "oos_benchmark_pnl": round(bench, 2),
        "oos_trades": trades,
        "oos_worst_year_drawdown": round(
            max((f.out_of_sample.max_drawdown for f in folds), default=0), 2
        ),
        "oos_fees_and_friction": round(
            sum(f.out_of_sample.fees + f.out_of_sample.friction for f in folds),
            2,
        ),
        "years_positive": sum(1 for f in folds if f.out_of_sample.pnl > 0),
        "kill_switch_years": [f.test_year for f in folds if f.out_of_sample.kill_switch],
    }
