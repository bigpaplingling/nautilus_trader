"""``rh-backtest``: convert Robinhood bars, run one backtest, or run a walk-forward test."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from rh_agent.backtest.costs import CostModel
from rh_agent.backtest.data import load_csv, load_dividends, load_robinhood_json, write_csv
from rh_agent.backtest.engine import BacktestConfig, run_backtest
from rh_agent.backtest.metrics import compute_stats
from rh_agent.backtest.strategies import STRATEGIES, realized_vol
from rh_agent.backtest.walkforward import expand_grid, summarize, walk_forward
from rh_agent.limits import load_limits


def _value(text: str) -> Any:
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return text


def _pairs(items: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in items:
        key, _, value = item.partition("=")
        out[key] = _value(value)
    return out


def _grid(items: list[str]) -> dict[str, list[Any]]:
    out: dict[str, list[Any]] = {}
    for item in items:
        key, _, values = item.partition("=")
        out[key] = [_value(v) for v in values.split(",")]
    return out


def _setup(args: argparse.Namespace) -> tuple[list, dict | None, BacktestConfig, CostModel]:
    bars = load_csv(args.csv)
    divs = load_dividends(args.dividends) if args.dividends else None
    limits = load_limits(args.limits)
    overrides: dict[str, Any] = {"fractional": not args.whole_shares}
    if args.vol_target is not None:
        overrides["vol_target_daily_dollars"] = args.vol_target
    if args.starting_cash is not None:
        overrides["starting_cash"] = args.starting_cash
    config = BacktestConfig.from_limits(limits, args.sleeve, **overrides)
    costs = CostModel(half_spread_bps=args.half_spread_bps, slippage_bps=args.slippage_bps)
    return bars, divs, config, costs


def cmd_convert(args: argparse.Namespace) -> int:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for symbol, bars in load_robinhood_json(args.json).items():
        write_csv(bars, out_dir / f"{symbol}.csv")
        print(f"{symbol}: {len(bars)} bars {bars[0].date} to {bars[-1].date}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    bars, divs, config, costs = _setup(args)
    strategy = STRATEGIES[args.strategy](**_pairs(args.param))
    vol = realized_vol([b.close for b in bars])
    result = run_backtest(bars, strategy, config, costs, divs, Path(args.csv).stem, vol)
    print(json.dumps({"params": strategy.params, **compute_stats(result).as_row()}, indent=2))
    return 0


def cmd_walkforward(args: argparse.Namespace) -> int:
    bars, divs, config, costs = _setup(args)
    grid = _grid(args.grid)
    folds = walk_forward(
        bars,
        args.strategy,
        grid,
        config,
        costs,
        divs,
        args.min_train_years,
        Path(args.csv).stem,
    )
    report = {
        "symbol": Path(args.csv).stem,
        "strategy": args.strategy,
        "costs": costs.__dict__,
        "summary": summarize(folds, len(expand_grid(grid))),
        "folds": [
            {
                "year": f.test_year,
                "chosen": f.chosen,
                "is_sharpe": round(f.in_sample.sharpe, 2),
                "oos": f.out_of_sample.as_row(),
                "benchmark_pnl": round(f.benchmark_pnl, 2),
                "grid_oos_pnl_min_max": [
                    round(min(f.grid_oos_pnl), 2),
                    round(max(f.grid_oos_pnl), 2),
                ],
            }
            for f in folds
        ],
    }
    print(json.dumps(report, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rh-backtest", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("convert", help="split a saved get_equity_historicals JSON into CSVs")
    p.add_argument("--json", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_convert)

    for name, func in (("run", cmd_run), ("walkforward", cmd_walkforward)):
        p = sub.add_parser(name)
        p.add_argument("--csv", required=True)
        p.add_argument("--strategy", required=True, choices=sorted(STRATEGIES))
        p.add_argument("--dividends")
        p.add_argument("--limits")
        p.add_argument("--sleeve", default="D")
        p.add_argument("--half-spread-bps", type=float, default=CostModel.half_spread_bps)
        p.add_argument("--slippage-bps", type=float, default=CostModel.slippage_bps)
        p.add_argument("--vol-target", type=float, help="daily dollar vol target per position")
        p.add_argument("--starting-cash", type=float)
        p.add_argument("--whole-shares", action="store_true", help="disallow fractional shares")
        if name == "run":
            p.add_argument("--param", action="append", default=[], help="key=value")
        else:
            p.add_argument("--grid", action="append", default=[], help="key=v1,v2,...")
            p.add_argument("--min-train-years", type=int, default=3)
        p.set_defaults(func=func)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
