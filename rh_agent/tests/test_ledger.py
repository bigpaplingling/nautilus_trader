from __future__ import annotations

import json
from datetime import datetime
from decimal import Decimal

import pytest

from rh_agent.cli import main
from rh_agent.ledger import Ledger
from rh_agent.limits import load_limits


def ts(s):
    return datetime.fromisoformat(s)


def test_day_week_and_peak(tmp_path):
    limits = load_limits()
    led = Ledger()
    led.snapshot(Decimal(200), ts("2026-12-14T14:00:00+00:00"), limits)  # Monday 9:00 ET
    led.snapshot(Decimal(210), ts("2026-12-14T20:00:00+00:00"), limits)
    led.snapshot(Decimal(205), ts("2026-12-15T14:00:00+00:00"), limits)
    assert led.day_start_equity == "205"
    assert led.week_start_equity == "200"
    assert led.peak_equity == "210"
    # 01:00 UTC Tuesday is still Monday evening in New York.
    led2 = Ledger()
    led2.snapshot(Decimal(1), ts("2026-12-15T01:00:00+00:00"), limits)
    assert led2.day == "2026-12-14"


def test_kill_switch_latches_and_needs_owner_note(tmp_path):
    limits = load_limits()
    led = Ledger()
    led.snapshot(Decimal(200), ts("2026-12-14T14:00:00+00:00"), limits)
    led.snapshot(Decimal(170), ts("2026-12-14T15:00:00+00:00"), limits)
    led.snapshot(Decimal(195), ts("2026-12-14T16:00:00+00:00"), limits)
    assert led.kill_switch_latched
    with pytest.raises(ValueError):
        led.reset_kill_switch(Decimal(195), ts("2026-12-14T17:00:00+00:00"), " ")
    led.reset_kill_switch(Decimal(195), ts("2026-12-14T17:00:00+00:00"), "owner: re-enable")
    assert not led.kill_switch_latched and led.peak_equity == "195"
    path = tmp_path / "ledger.json"
    led.save(path)
    assert Ledger.load(path).peak_equity == "195"


def test_cli_check_exit_codes(tmp_path, capsys):
    ledger = tmp_path / "ledger.json"
    assert (
        main(
            [
                "snapshot",
                "--ledger",
                str(ledger),
                "--equity",
                "200",
                "--as-of",
                "2026-12-18T14:00:00+00:00",
            ]
        )
        == 0
    )
    state = {
        "as_of": "2026-12-18T15:00:00+00:00",
        "equity": "200",
        "cash": "200",
        "positions": [],
        "open_orders": 0,
        "orders_today": 0,
        "market_session": {
            "regular_open": "2026-12-18T14:30:00+00:00",
            "regular_close": "2026-12-18T21:00:00+00:00",
        },
    }
    order = {
        "sleeve": "D",
        "symbol": "SPY",
        "asset_class": "etf",
        "side": "buy",
        "intent": "open",
        "order_type": "limit",
        "quantity": "0.025",
        "limit_price": "700.00",
        "stop_price": "680.00",
        "strategy": "trend_sma",
    }
    market = {
        "quote_time": "2026-12-18T14:59:50+00:00",
        "bid": "699.98",
        "ask": "700.00",
        "avg_daily_dollar_volume": "30000000000",
        "tradable": True,
    }
    paths = {}
    for name, body in (("state", state), ("order", order), ("market", market)):
        paths[name] = tmp_path / f"{name}.json"
        paths[name].write_text(json.dumps(body))
    args = ["check", "--ledger", str(ledger)] + [
        x for k, p in paths.items() for x in (f"--{k}", str(p))
    ]
    capsys.readouterr()
    assert main(args) == 1  # default limits: every sleeve is PROPOSE
    out = json.loads(capsys.readouterr().out)
    assert out["limits_ok"] is True and out["placement"] == "blocked"

    # JSON numbers are read as exact decimals, so a bare 0.025 gives the same answer.
    paths["order"].write_text(json.dumps(dict(order, quantity=0.025)))
    assert main(args) == 1
    paths["order"].write_text(json.dumps({k: v for k, v in order.items() if k != "quantity"}))
    assert main(args) == 3
