from __future__ import annotations

import copy
import dataclasses
from decimal import Decimal

import pytest

from rh_agent.guard import (
    ALLOWED,
    BLOCKED,
    OWNER_YES,
    AccountState,
    InputError,
    MarketSnapshot,
    OrderIntent,
    check_order,
    sale_fees,
)
from rh_agent.limits import load_limits

AS_OF = "2026-12-18T15:00:00+00:00"  # 10:00 ET


@pytest.fixture
def limits():
    return load_limits()


@pytest.fixture
def auto_limits(limits):
    return dataclasses.replace(
        limits,
        modes={"A": "AUTO", "B": "AUTO", "C": "AUTO", "D": "AUTO"},
        approved_strategies=frozenset({"trend_sma"}),
    )


def state(**overrides):
    raw = {
        "as_of": AS_OF,
        "equity": "200",
        "cash": "200",
        "peak_equity": "200",
        "day_start_equity": "200",
        "week_start_equity": "200",
        "positions": [],
        "open_orders": 0,
        "orders_today": 0,
        "market_session": {
            "regular_open": "2026-12-18T14:30:00+00:00",
            "regular_close": "2026-12-18T21:00:00+00:00",
        },
    }
    raw.update(overrides)
    return raw


def equity_order(**overrides):
    raw = {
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
    raw.update(overrides)
    return raw


def equity_market(**overrides):
    raw = {
        "quote_time": "2026-12-18T14:59:50+00:00",
        "bid": "699.98",
        "ask": "700.00",
        "avg_daily_dollar_volume": "30000000000",
        "tradable": True,
    }
    raw.update(overrides)
    return raw


def run(order, st, market, limits):
    return check_order(
        OrderIntent.from_dict(order),
        AccountState.from_dict(st),
        MarketSnapshot.from_dict(market),
        limits,
    )


def test_valid_small_order_is_allowed_in_auto(auto_limits):
    r = run(equity_order(), state(), equity_market(), auto_limits)
    assert r.violations == []
    assert r.placement == ALLOWED
    assert Decimal(r.computed["notional"]) == Decimal("17.5")


def test_default_limits_are_propose_only(limits):
    r = run(equity_order(), state(), equity_market(), limits)
    assert r.limits_ok
    assert r.placement == BLOCKED
    assert any("PROPOSE" in a for a in r.approvals_needed)


def test_unapproved_strategy_is_not_placed(auto_limits):
    r = run(equity_order(strategy="new_idea"), state(), equity_market(), auto_limits)
    assert r.limits_ok
    assert r.placement == BLOCKED


def test_confirm_mode_needs_owner_yes(auto_limits):
    lim = dataclasses.replace(auto_limits, modes={**auto_limits.modes, "D": "CONFIRM"})
    assert run(equity_order(), state(), equity_market(), lim).placement == OWNER_YES


def test_unknown_mode_reads_as_propose(auto_limits):
    lim = dataclasses.replace(auto_limits, modes={**auto_limits.modes, "D": "YOLO"})
    assert run(equity_order(), state(), equity_market(), lim).placement == BLOCKED


def test_order_above_20_needs_owner_yes(auto_limits):
    r = run(equity_order(quantity="0.04", stop_price="690"), state(), equity_market(), auto_limits)
    assert r.limits_ok
    assert r.placement == OWNER_YES


def test_sleeve_e_order_up_to_40_is_allowed_in_auto(auto_limits):
    # 0.0535 shares * $700 = $37.45 (a dip-basket slot); stop 20% below risks $7.49.
    lim = dataclasses.replace(auto_limits, modes={**auto_limits.modes, "E": "AUTO"})
    order = equity_order(sleeve="E", quantity="0.0535", stop_price="560")
    r = run(order, state(), equity_market(), lim)
    assert r.violations == []
    assert r.placement == ALLOWED


def test_sleeve_e_order_above_40_needs_owner_yes(auto_limits):
    lim = dataclasses.replace(auto_limits, modes={**auto_limits.modes, "E": "AUTO"})
    order = equity_order(sleeve="E", quantity="0.058", stop_price="560")
    r = run(order, state(), equity_market(), lim)
    assert any("above 40" in a for a in r.approvals_needed)


def test_sleeve_e_threshold_does_not_apply_to_other_sleeves(auto_limits):
    order = equity_order(quantity="0.0535", stop_price="560")
    r = run(order, state(), equity_market(), auto_limits)
    assert any("above 20" in a for a in r.approvals_needed)


def test_sleeve_e_defaults_to_propose(limits):
    order = equity_order(sleeve="E", quantity="0.0535", stop_price="560")
    r = run(order, state(), equity_market(), limits)
    assert r.placement == BLOCKED


def test_per_trade_loss_limit(auto_limits):
    # 0.025 shares * $500 stop distance = $12.50 at risk.
    r = run(equity_order(stop_price="200"), state(), equity_market(), auto_limits)
    assert any("per-trade limit" in v for v in r.violations)
    assert r.placement == BLOCKED


def test_loss_budget_shrinks_with_daily_loss(auto_limits):
    # Down $20 today: only $5 of the $25 daily limit is left, so a $10-risk trade fails.
    st = state(equity="180", cash="180", peak_equity="200")
    r = run(equity_order(quantity="0.025", stop_price="500"), st, equity_market(), auto_limits)
    assert any("left of the loss limits" in v for v in r.violations)


def test_missing_stop_blocks_entry(auto_limits):
    r = run(equity_order(stop_price=None), state(), equity_market(), auto_limits)
    assert any("protective stop" in v for v in r.violations)


def test_position_cap(auto_limits):
    st = state(
        positions=[
            {"symbol": "SPY", "sleeve": "D", "quantity": "0.04", "market_value": "28"},
        ],
    )
    r = run(equity_order(), st, equity_market(), auto_limits)
    assert any("position" in v and "exceed 40" in v for v in r.violations)


def test_sleeve_cap(auto_limits):
    positions = [
        {"symbol": s, "sleeve": "D", "quantity": "1", "market_value": "35"} for s in ("AAA", "BBB")
    ]
    r = run(equity_order(), state(positions=positions), equity_market(), auto_limits)
    assert any("sleeve D" in v for v in r.violations)


def test_gross_and_net_caps(auto_limits):
    positions = [
        {"symbol": "A1", "sleeve": "A", "quantity": "1", "market_value": "40"},
        {
            "symbol": "C1",
            "sleeve": "C",
            "kind": "option",
            "quantity": "1",
            "market_value": "20",
            "exposure": "10",
        },
        {"symbol": "D1", "sleeve": "D", "quantity": "1", "market_value": "40"},
        {"symbol": "D2", "sleeve": "D", "quantity": "1", "market_value": "39.5"},
        {"symbol": "B1", "sleeve": "B", "quantity": "1", "market_value": "10"},
        {"symbol": "E1", "sleeve": "E", "quantity": "1", "market_value": "10"},
    ]
    order = equity_order(quantity="0.001", stop_price="690")
    r = run(order, state(positions=positions), equity_market(), auto_limits)
    assert any("net long" in v for v in r.violations)


def test_cash_floor(auto_limits):
    r = run(equity_order(), state(cash="60", equity="200"), equity_market(), auto_limits)
    assert any("below 50" in v for v in r.violations)


def test_kill_switch_blocks_opening(auto_limits):
    r = run(equity_order(), state(equity="125", cash="125"), equity_market(), auto_limits)
    assert any("kill switch" in v for v in r.violations)


def test_latched_kill_switch_blocks_even_after_recovery(auto_limits):
    r = run(equity_order(), state(kill_switch_latched=True), equity_market(), auto_limits)
    assert r.placement == BLOCKED


def test_weekly_limit(auto_limits):
    st = state(
        equity="190", cash="190", week_start_equity="235", peak_equity="235", day_start_equity="190"
    )
    r = run(equity_order(), st, equity_market(), auto_limits)
    assert any("weekly" in v for v in r.violations)


def test_closing_after_loss_limit_must_be_limit(auto_limits):
    positions = [{"symbol": "SPY", "sleeve": "D", "quantity": "0.025", "market_value": "17"}]
    st = state(equity="175", cash="158", positions=positions)
    market_close = equity_order(side="sell", intent="close", order_type="market", stop_price=None)
    r = run(market_close, st, equity_market(), auto_limits)
    assert any("exits must be limit" in v for v in r.violations)
    limit_close = equity_order(side="sell", intent="close", limit_price="699", stop_price=None)
    r = run(limit_close, st, equity_market(), auto_limits)
    assert r.violations == []
    assert r.placement == ALLOWED


def test_no_shorting(auto_limits):
    r = run(equity_order(side="sell"), state(), equity_market(), auto_limits)
    assert any("shorting" in v for v in r.violations)
    oversell = equity_order(side="sell", intent="close", stop_price=None)
    r = run(oversell, state(), equity_market(), auto_limits)
    assert any("no shorting" in v for v in r.violations)


@pytest.mark.parametrize("asset", ["crypto", "forex", "futures", "commodity"])
def test_banned_assets(auto_limits, asset):
    r = run(equity_order(asset_class=asset), state(), equity_market(), auto_limits)
    assert any("banned" in v for v in r.violations)


def test_liquidity_filters(auto_limits):
    wide = equity_market(bid="699.00", ask="700.00")
    assert any("spread" in v for v in run(equity_order(), state(), wide, auto_limits).violations)
    thin = equity_market(avg_daily_dollar_volume="10000000")
    assert any(
        "dollar volume" in v for v in run(equity_order(), state(), thin, auto_limits).violations
    )
    missing = equity_market(avg_daily_dollar_volume=None)
    assert any(
        "not given" in v for v in run(equity_order(), state(), missing, auto_limits).violations
    )


def test_stale_quote_and_halt(auto_limits):
    stale = equity_market(quote_time="2026-12-18T14:50:00+00:00")
    assert any("stale" in v for v in run(equity_order(), state(), stale, auto_limits).violations)
    halted = equity_market(halted=True)
    assert any("halted" in v for v in run(equity_order(), state(), halted, auto_limits).violations)


def test_hours(auto_limits):
    r = run(equity_order(session="extended"), state(), equity_market(), auto_limits)
    assert any("regular hours only" in v for v in r.violations)
    st = state(as_of="2026-12-18T13:00:00+00:00")
    mk = equity_market(quote_time="2026-12-18T12:59:50+00:00")
    r = run(equity_order(), st, mk, auto_limits)
    assert r.limits_ok and r.placement == OWNER_YES
    st = state(market_session={})
    assert any(
        "market-hours" in v
        for v in run(equity_order(), st, equity_market(), auto_limits).violations
    )


def test_order_counts(auto_limits):
    assert not run(equity_order(), state(open_orders=10), equity_market(), auto_limits).limits_ok
    assert not run(equity_order(), state(orders_today=10), equity_market(), auto_limits).limits_ok


def test_news_sleeve_rules(auto_limits):
    lim = dataclasses.replace(auto_limits)
    order = equity_order(sleeve="B", quantity="0.01", stop_price="690", pre_news_price="690")
    r = run(order, state(), equity_market(), lim)
    assert any("do not chase" in v for v in r.violations)  # 700 > 690 * 1.01
    order = equity_order(sleeve="B", quantity="0.01", stop_price="690", pre_news_price="695")
    r = run(order, state(), equity_market(), lim)
    assert r.violations == []
    market_order = equity_order(
        sleeve="B", order_type="market", quantity="0.01", stop_price="690", pre_news_price="695"
    )
    assert any(
        "limit orders" in v for v in run(market_order, state(), equity_market(), lim).violations
    )
    big = equity_order(sleeve="B", quantity="0.02", stop_price="690", pre_news_price="695")
    assert any("news position" in v for v in run(big, state(), equity_market(), lim).violations)


def test_market_hours_input_requires_offset(auto_limits):
    with pytest.raises(InputError):
        AccountState.from_dict(state(as_of="2026-12-18T15:00:00"))


def test_floats_are_rejected():
    with pytest.raises(InputError):
        OrderIntent.from_dict(equity_order(quantity=0.1))


def test_sale_fees_round_up_to_cent():
    assert sale_fees(Decimal(40), Decimal("0.05")) == Decimal("0.02")
    assert sale_fees(Decimal(0), Decimal(0)) == Decimal(0)


# -- Options -----------------------------------------------------------------------------------


def long_call(**overrides):
    raw = {
        "sleeve": "C",
        "symbol": "SPY",
        "asset_class": "option",
        "side": "buy",
        "intent": "open",
        "order_type": "limit",
        "quantity": "1",
        "limit_price": "0.08",
        "price_effect": "debit",
        "strategy": "trend_sma",
        "legs": [
            {
                "option_type": "call",
                "side": "buy",
                "strike": "740",
                "expiration": "2027-01-29",
                "delta": "0.20",
            },
        ],
    }
    raw.update(overrides)
    return raw


def option_market(legs=None, **overrides):
    raw = {
        "quote_time": "2026-12-18T14:59:50+00:00",
        "underlying_price": "700",
        "tradable": True,
        "legs": legs or [{"bid": "0.076", "ask": "0.084", "open_interest": 2000}],
    }
    raw.update(overrides)
    return raw


def test_cheap_long_call_passes(auto_limits):
    r = run(long_call(), state(), option_market(), auto_limits)
    assert r.violations == []
    assert Decimal(r.computed["max_loss"]) == Decimal("8.01")
    assert r.placement == ALLOWED


def test_option_premium_over_loss_limit(auto_limits):
    r = run(
        long_call(limit_price="0.11"),
        state(),
        option_market(legs=[{"bid": "0.105", "ask": "0.115", "open_interest": 2000}]),
        auto_limits,
    )
    assert any("per-trade limit" in v for v in r.violations)


def test_option_rules(auto_limits):
    itm = long_call(
        legs=[
            {
                "option_type": "call",
                "side": "buy",
                "strike": "690",
                "expiration": "2027-01-29",
                "delta": "0.20",
            }
        ]
    )
    assert any(
        "out of the money" in v for v in run(itm, state(), option_market(), auto_limits).violations
    )
    short = long_call(
        side="sell",
        legs=[
            {
                "option_type": "call",
                "side": "sell",
                "strike": "740",
                "expiration": "2027-01-29",
                "delta": "0.20",
            }
        ],
    )
    assert any("naked" in v for v in run(short, state(), option_market(), auto_limits).violations)
    near = long_call(
        legs=[
            {
                "option_type": "call",
                "side": "buy",
                "strike": "740",
                "expiration": "2026-12-24",
                "delta": "0.20",
            }
        ]
    )
    assert not run(near, state(), option_market(), auto_limits).limits_ok
    deep = long_call(
        legs=[
            {
                "option_type": "call",
                "side": "buy",
                "strike": "740",
                "expiration": "2027-01-29",
                "delta": "0.05",
            }
        ]
    )
    assert any("delta" in v for v in run(deep, state(), option_market(), auto_limits).violations)
    thin = option_market(legs=[{"bid": "0.076", "ask": "0.084", "open_interest": 100}])
    assert any(
        "open interest" in v for v in run(long_call(), state(), thin, auto_limits).violations
    )
    wide = option_market(legs=[{"bid": "0.05", "ask": "0.10", "open_interest": 2000}])
    assert any("of mid" in v for v in run(long_call(), state(), wide, auto_limits).violations)
    mkt = long_call(order_type="market")
    assert any(
        "limit orders" in v for v in run(mkt, state(), option_market(), auto_limits).violations
    )


def vertical(effect, price, buy_strike, sell_strike, option_type="call", **overrides):
    raw = long_call(
        price_effect=effect,
        limit_price=price,
        legs=[
            {
                "option_type": option_type,
                "side": "buy",
                "strike": buy_strike,
                "expiration": "2027-01-29",
            },
            {
                "option_type": option_type,
                "side": "sell",
                "strike": sell_strike,
                "expiration": "2027-01-29",
            },
        ],
    )
    raw.update(overrides)
    return raw


TWO_LEGS = option_market(
    legs=[
        {"bid": "1.00", "ask": "1.05", "open_interest": 2000},
        {"bid": "0.95", "ask": "1.00", "open_interest": 2000},
    ],
)


def test_debit_and_credit_verticals(auto_limits):
    debit = run(vertical("debit", "0.06", "700", "701"), state(), TWO_LEGS, auto_limits)
    assert debit.violations == []
    assert debit.computed["direction"] == "bullish"
    # $1-wide credit spread for $0.95 credit risks $5 per contract.
    credit = run(vertical("credit", "0.95", "701", "700"), state(), TWO_LEGS, auto_limits)
    assert credit.violations == []
    assert Decimal(credit.computed["max_loss"]) == Decimal("5.01")
    assert credit.computed["direction"] == "bearish"
    wide = run(vertical("credit", "0.50", "702", "700"), state(), TWO_LEGS, auto_limits)
    assert any("per-trade limit" in v for v in wide.violations)


def test_disallowed_option_structures(auto_limits):
    cal = vertical("debit", "0.06", "700", "701")
    cal["legs"][1]["expiration"] = "2027-02-26"
    assert any("calendar" in v for v in run(cal, state(), TWO_LEGS, auto_limits).violations)
    ratio = vertical("debit", "0.06", "700", "701")
    ratio["legs"][1]["ratio"] = 2
    assert any("ratio" in v for v in run(ratio, state(), TWO_LEGS, auto_limits).violations)
    three = copy.deepcopy(vertical("debit", "0.06", "700", "701"))
    three["legs"].append(three["legs"][0])
    assert not run(three, state(), TWO_LEGS, auto_limits).limits_ok
    straddle = vertical("debit", "0.06", "700", "700")
    straddle["legs"][1]["option_type"] = "put"
    assert not run(straddle, state(), TWO_LEGS, auto_limits).limits_ok
