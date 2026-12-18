"""``rh-guard``: command-line front end for the limit guard and the loss ledger.

Exit codes for ``check``: 0 allowed, 2 owner's yes required, 1 blocked, 3 bad input.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from decimal import Decimal

from rh_agent.guard import (
    ALLOWED,
    OWNER_YES,
    AccountState,
    InputError,
    MarketSnapshot,
    OrderIntent,
    check_order,
)
from rh_agent.ledger import Ledger
from rh_agent.limits import load_limits

EXIT = {ALLOWED: 0, OWNER_YES: 2}


def _read_json(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f, parse_float=str)  # keep money exact


def _now(value: str | None) -> datetime:
    if value:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    return datetime.now().astimezone()


def cmd_check(args: argparse.Namespace) -> int:
    limits = load_limits(args.limits)
    try:
        state_raw = _read_json(args.state)
        if args.ledger:
            state_raw = Ledger.load(args.ledger).fill_state(state_raw)
        result = check_order(
            OrderIntent.from_dict(_read_json(args.order)),
            AccountState.from_dict(state_raw),
            MarketSnapshot.from_dict(_read_json(args.market)),
            limits,
        )
    except (InputError, KeyError, ValueError, TypeError) as e:
        print(json.dumps({"placement": "blocked", "input_error": str(e)}, indent=2))
        return 3
    print(json.dumps(result.to_dict(), indent=2))
    return EXIT.get(result.placement, 1)


def cmd_snapshot(args: argparse.Namespace) -> int:
    limits = load_limits(args.limits)
    ledger = Ledger.load(args.ledger)
    ledger.snapshot(Decimal(args.equity), _now(args.as_of), limits)
    ledger.save(args.ledger)
    out = {k: v for k, v in ledger.__dict__.items() if k != "history"}
    print(json.dumps(out, indent=2))
    return 0


def cmd_reset(args: argparse.Namespace) -> int:
    ledger = Ledger.load(args.ledger)
    ledger.reset_kill_switch(Decimal(args.equity), _now(args.as_of), args.owner_note)
    ledger.save(args.ledger)
    print("kill switch cleared; peak reset to", args.equity)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rh-guard", description=__doc__)
    parser.add_argument(
        "--limits", default=None, help="limits TOML (default: rh_agent/limits.toml)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("check", help="check one order against every limit")
    p.add_argument("--order", required=True)
    p.add_argument("--state", required=True)
    p.add_argument("--market", required=True)
    p.add_argument("--ledger", help="fill peak/day/week equity and kill switch from this ledger")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("snapshot", help="record current equity in the ledger")
    p.add_argument("--ledger", required=True)
    p.add_argument("--equity", required=True)
    p.add_argument("--as-of", help="ISO time with offset; default now")
    p.set_defaults(func=cmd_snapshot)

    p = sub.add_parser("reset-kill-switch", help="owner only: clear the latched kill switch")
    p.add_argument("--ledger", required=True)
    p.add_argument("--equity", required=True)
    p.add_argument("--owner-note", required=True, help="quote the owner's written instruction")
    p.add_argument("--as-of")
    p.set_defaults(func=cmd_reset)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
