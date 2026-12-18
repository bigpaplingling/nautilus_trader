"""Pre-trade limit guard: checks one proposed order against the owner's Section 3 limits.

The guard is deterministic and side-effect free. It takes three inputs, built from fresh
Robinhood data at the time of the order:

- ``AccountState``: equity, cash, positions, open orders, loss counters and today's session.
- ``OrderIntent``: the order the agent wants to place.
- ``MarketSnapshot``: the quote, liquidity and (for options) per-leg data.

It answers with a ``GuardResult``: whether the order fits every limit, and whether it may be
placed now (``allowed``), needs the owner's yes (``owner_yes_required``) or must not be placed
(``blocked``). Any input the guard needs but does not get is a violation: if a limit cannot be
verified, the order does not go (Section 3).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import ROUND_UP, Decimal
from typing import Any

from rh_agent.limits import SLEEVES, Limits

ALLOWED_ASSET_CLASSES = ("equity", "etf", "option")
BANNED_ASSET_CLASSES = ("crypto", "forex", "future", "futures", "commodity", "commodities")
ORDER_TYPES = ("limit", "market", "stop_market", "stop_limit")
HUNDRED = Decimal(100)
CONTRACT_MULTIPLIER = Decimal(100)

# Regulatory fees on sales (verified 2026-12-18; see README for sources).
SEC_FEE_PER_MILLION = Decimal("20.60")
TAF_PER_SHARE = Decimal("0.000195")
TAF_MAX_PER_TRADE = Decimal("9.79")
TAF_PER_OPTION_CONTRACT = Decimal("0.00329")
CENT = Decimal("0.01")

BLOCKED = "blocked"
OWNER_YES = "owner_yes_required"
ALLOWED = "allowed"


class InputError(ValueError):
    """Raised when guard inputs are malformed (as opposed to a limit being breached)."""


# -- Inputs ------------------------------------------------------------------------------------


def _dec(raw: dict[str, Any], key: str, *, required: bool = True) -> Decimal | None:
    value = raw.get(key)
    if value is None:
        if required:
            raise InputError(f"missing field: {key}")
        return None
    if isinstance(value, float):
        raise InputError(f"{key} must be a string or integer, not a float, to stay exact")
    try:
        result = Decimal(str(value))
    except Exception as e:
        raise InputError(f"{key} is not a number: {value!r}") from e
    if not result.is_finite():
        raise InputError(f"{key} is not finite: {value!r}")
    return result


def _dt(raw: dict[str, Any], key: str, *, required: bool = True) -> datetime | None:
    value = raw.get(key)
    if value is None:
        if required:
            raise InputError(f"missing field: {key}")
        return None
    result = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if result.tzinfo is None:
        raise InputError(f"{key} must carry a UTC offset: {value!r}")
    return result


@dataclass(frozen=True)
class Position:
    symbol: str
    sleeve: str
    kind: str  # "equity" or "option"
    quantity: Decimal  # shares or contracts, positive (no shorts are allowed)
    market_value: Decimal
    exposure: Decimal  # dollars at risk counted toward caps; options use remaining max loss
    direction: int  # +1 bullish/long, -1 bearish (long puts, bearish spreads)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Position:
        kind = str(raw.get("kind", "equity"))
        market_value = _dec(raw, "market_value")
        exposure = _dec(raw, "exposure", required=kind == "option")
        direction = int(raw.get("direction", 1))
        if direction not in (1, -1):
            raise InputError(f"position direction must be 1 or -1: {direction}")
        sleeve = str(raw.get("sleeve", ""))
        if sleeve not in SLEEVES:
            raise InputError(f"position {raw.get('symbol')} has unknown sleeve {sleeve!r}")
        return cls(
            symbol=str(raw["symbol"]).upper(),
            sleeve=sleeve,
            kind=kind,
            quantity=_dec(raw, "quantity"),
            market_value=market_value,
            exposure=abs(exposure if exposure is not None else market_value),
            direction=direction,
        )


@dataclass(frozen=True)
class AccountState:
    as_of: datetime
    equity: Decimal
    cash: Decimal
    peak_equity: Decimal
    day_start_equity: Decimal
    week_start_equity: Decimal
    kill_switch_latched: bool
    positions: tuple[Position, ...]
    open_orders: int
    orders_today: int
    regular_open: datetime | None
    regular_close: datetime | None

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> AccountState:
        session = raw.get("market_session") or {}
        return cls(
            as_of=_dt(raw, "as_of"),
            equity=_dec(raw, "equity"),
            cash=_dec(raw, "cash"),
            peak_equity=_dec(raw, "peak_equity"),
            day_start_equity=_dec(raw, "day_start_equity"),
            week_start_equity=_dec(raw, "week_start_equity"),
            kill_switch_latched=bool(raw.get("kill_switch_latched", False)),
            positions=tuple(Position.from_dict(p) for p in raw.get("positions", [])),
            open_orders=int(raw["open_orders"]),
            orders_today=int(raw["orders_today"]),
            regular_open=_dt(session, "regular_open", required=False),
            regular_close=_dt(session, "regular_close", required=False),
        )


@dataclass(frozen=True)
class OptionLeg:
    option_type: str  # "call" or "put"
    side: str  # "buy" or "sell"
    strike: Decimal
    expiration: date
    ratio: int
    delta: Decimal | None

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> OptionLeg:
        return cls(
            option_type=str(raw["option_type"]).lower(),
            side=str(raw["side"]).lower(),
            strike=_dec(raw, "strike"),
            expiration=date.fromisoformat(str(raw["expiration"])),
            ratio=int(raw.get("ratio", 1)),
            delta=_dec(raw, "delta", required=False),
        )


@dataclass(frozen=True)
class OrderIntent:
    sleeve: str
    symbol: str
    asset_class: str
    side: str  # "buy" or "sell"
    intent: str  # "open" or "close"
    order_type: str
    quantity: Decimal  # shares (may be fractional) or option contracts
    limit_price: Decimal | None  # per share; for options the net premium per share
    stop_price: Decimal | None  # trigger for stop orders; for opening equity buys, the planned stop
    session: str
    strategy: str
    price_effect: str | None  # options: "debit" or "credit"
    pre_news_price: Decimal | None
    legs: tuple[OptionLeg, ...]

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> OrderIntent:
        return cls(
            sleeve=str(raw.get("sleeve", "")),
            symbol=str(raw["symbol"]).upper(),
            asset_class=str(raw["asset_class"]).lower(),
            side=str(raw["side"]).lower(),
            intent=str(raw["intent"]).lower(),
            order_type=str(raw["order_type"]).lower(),
            quantity=_dec(raw, "quantity"),
            limit_price=_dec(raw, "limit_price", required=False),
            stop_price=_dec(raw, "stop_price", required=False),
            session=str(raw.get("session", "regular")).lower(),
            strategy=str(raw.get("strategy", "")),
            price_effect=(str(raw["price_effect"]).lower() if raw.get("price_effect") else None),
            pre_news_price=_dec(raw, "pre_news_price", required=False),
            legs=tuple(OptionLeg.from_dict(leg) for leg in raw.get("legs", [])),
        )


@dataclass(frozen=True)
class LegQuote:
    bid: Decimal
    ask: Decimal
    open_interest: int

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> LegQuote:
        return cls(
            bid=_dec(raw, "bid"),
            ask=_dec(raw, "ask"),
            open_interest=int(raw["open_interest"]),
        )


@dataclass(frozen=True)
class MarketSnapshot:
    quote_time: datetime
    bid: Decimal | None
    ask: Decimal | None
    avg_daily_dollar_volume: Decimal | None
    underlying_price: Decimal | None
    halted: bool
    tradable: bool
    legs: tuple[LegQuote, ...]

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> MarketSnapshot:
        return cls(
            quote_time=_dt(raw, "quote_time"),
            bid=_dec(raw, "bid", required=False),
            ask=_dec(raw, "ask", required=False),
            avg_daily_dollar_volume=_dec(raw, "avg_daily_dollar_volume", required=False),
            underlying_price=_dec(raw, "underlying_price", required=False),
            halted=bool(raw.get("halted", False)),
            tradable=bool(raw.get("tradable", False)),
            legs=tuple(LegQuote.from_dict(leg) for leg in raw.get("legs", [])),
        )


# -- Output ------------------------------------------------------------------------------------


@dataclass
class GuardResult:
    placement: str = ALLOWED
    violations: list[str] = field(default_factory=list)
    approvals_needed: list[str] = field(default_factory=list)
    computed: dict[str, str] = field(default_factory=dict)

    @property
    def limits_ok(self) -> bool:
        return not self.violations

    def to_dict(self) -> dict[str, Any]:
        return {
            "placement": self.placement,
            "limits_ok": self.limits_ok,
            "violations": self.violations,
            "approvals_needed": self.approvals_needed,
            "computed": self.computed,
        }


# -- Fees --------------------------------------------------------------------------------------


def _round_up_cent(value: Decimal) -> Decimal:
    return value.quantize(CENT, rounding=ROUND_UP)


def sale_fees(notional: Decimal, shares: Decimal) -> Decimal:
    """SEC Section 31 fee plus FINRA TAF on an equity sale, each rounded up to the cent.

    The round-up mirrors how brokers usually pass these fees through; treat it as an assumption.
    """
    if notional <= 0:
        return Decimal(0)
    sec = _round_up_cent(notional * SEC_FEE_PER_MILLION / Decimal(1_000_000))
    taf = _round_up_cent(min(shares.copy_abs() * TAF_PER_SHARE, TAF_MAX_PER_TRADE))
    return sec + taf


# -- Checks ------------------------------------------------------------------------------------


def _pct(numerator: Decimal, denominator: Decimal) -> Decimal:
    return numerator / denominator * HUNDRED


def _fmt(value: Decimal) -> str:
    return str(value.quantize(Decimal("0.0001")).normalize())


def check_order(
    order: OrderIntent,
    state: AccountState,
    market: MarketSnapshot,
    limits: Limits,
) -> GuardResult:
    result = GuardResult()
    v = result.violations
    c = result.computed
    opening = order.intent == "open"

    # Basic shape.
    if order.sleeve not in SLEEVES:
        v.append(f"unknown sleeve {order.sleeve!r}")
    if order.intent not in ("open", "close"):
        v.append(f"intent must be open or close, got {order.intent!r}")
    if order.side not in ("buy", "sell"):
        v.append(f"side must be buy or sell, got {order.side!r}")
    if order.order_type not in ORDER_TYPES:
        v.append(f"order type {order.order_type!r} is not one of {ORDER_TYPES}")
    if order.quantity <= 0:
        v.append("quantity must be positive")
    if v:
        result.placement = BLOCKED
        return result

    # Instruments (Section 3: allowed and banned).
    if order.asset_class in BANNED_ASSET_CLASSES:
        v.append(f"{order.asset_class} is banned")
    elif order.asset_class not in ALLOWED_ASSET_CLASSES:
        v.append(f"{order.asset_class!r} is not an allowed instrument")
    is_option = order.asset_class == "option"

    # Session (Section 3: regular hours only).
    if order.session != "regular":
        v.append(f"session {order.session!r} is not allowed; regular hours only")
    if state.regular_open is None or state.regular_close is None:
        v.append("today's regular session hours were not given (read trading://market-hours)")
    elif not (state.regular_open <= state.as_of < state.regular_close):
        result.approvals_needed.append("order placed outside regular hours")

    # Data freshness and tradability (Section 4.8).
    age = (state.as_of - market.quote_time).total_seconds()
    c["quote_age_seconds"] = str(int(age))
    if age > limits.max_quote_age_seconds or age < -5:
        v.append(f"quote is stale or from the future ({int(age)}s old)")
    if market.halted:
        v.append("instrument is halted")
    if not market.tradable:
        v.append("instrument is not marked tradable")

    # Loss counters and kill switch (Section 3).
    drawdown = state.peak_equity - state.equity
    day_loss = state.day_start_equity - state.equity
    week_loss = state.week_start_equity - state.equity
    c["drawdown_from_peak"] = _fmt(drawdown)
    c["day_loss"] = _fmt(day_loss)
    c["week_loss"] = _fmt(week_loss)
    kill_switch = state.kill_switch_latched or drawdown >= limits.max_drawdown_from_peak
    day_stop = day_loss >= limits.max_daily_loss
    week_stop = week_loss >= limits.max_weekly_loss
    c["kill_switch"] = str(kill_switch).lower()
    if opening:
        if kill_switch:
            v.append("kill switch: drawdown from peak hit; no new positions until owner re-enables")
        if day_stop:
            v.append("daily loss limit hit; no new positions today")
        if week_stop:
            v.append("weekly loss limit hit; no new positions this week")

    # Order counts (Section 3).
    if state.open_orders + 1 > limits.max_open_orders:
        v.append(f"would exceed {limits.max_open_orders} open orders")
    if state.orders_today + 1 > limits.max_orders_per_day:
        v.append(f"would exceed {limits.max_orders_per_day} orders today")

    # Order type rules (Section 4.5, rule 4.10).
    if is_option and order.order_type != "limit":
        v.append("options must use limit orders (net-price limit for spreads)")
    if order.sleeve in ("B", "C") and order.order_type != "limit" and opening:
        v.append(f"sleeve {order.sleeve} entries must be limit orders")
    if opening and order.order_type in ("stop_market", "stop_limit"):
        v.append("stop orders may only be used to exit a position")
    if not opening and (kill_switch or day_stop or week_stop):
        if order.order_type not in ("limit", "stop_limit"):
            v.append("after a loss limit, exits must be limit orders")
    if order.order_type in ("limit", "stop_limit") and order.limit_price is None:
        v.append("limit price missing")
    if order.order_type in ("stop_market", "stop_limit") and order.stop_price is None:
        v.append("stop price missing")

    if is_option:
        _check_option(order, state, market, limits, result)
    elif order.asset_class in ("equity", "etf"):
        _check_equity(order, state, market, limits, result)

    # Placement decision (Sections 2, 3 and 5A).
    mode = limits.mode(order.sleeve) if order.sleeve in SLEEVES else "PROPOSE"
    c["sleeve_mode"] = mode
    if v or kill_switch and opening:
        result.placement = BLOCKED
    elif mode == "PROPOSE":
        v_reason = f"sleeve {order.sleeve} is in PROPOSE mode: send a proposal, place nothing"
        result.approvals_needed.append(v_reason)
        result.placement = BLOCKED
    elif opening and order.strategy not in limits.approved_strategies:
        result.approvals_needed.append(
            f"strategy {order.strategy!r} is not approved by the owner (paper-track first)",
        )
        result.placement = BLOCKED
    elif mode == "CONFIRM":
        result.approvals_needed.append("sleeve is in CONFIRM mode")
        result.placement = OWNER_YES
    elif result.approvals_needed:
        result.placement = OWNER_YES
    else:
        result.placement = ALLOWED
    return result


def _position_totals(state: AccountState) -> tuple[Decimal, Decimal, dict[str, Decimal]]:
    gross = Decimal(0)
    net = Decimal(0)
    sleeves = dict.fromkeys(SLEEVES, Decimal(0))
    for p in state.positions:
        gross += p.exposure
        net += p.exposure * p.direction
        sleeves[p.sleeve] += p.exposure
    return gross, net, sleeves


def _loss_budget(state: AccountState, limits: Limits) -> Decimal:
    """The largest loss a new trade may risk: the per-trade limit, and no more than what is left
    of the daily, weekly and drawdown limits [agent-derived: a trade whose worst case would break
    a stop-for-the-day limit is treated as breaking it].
    """
    return max(
        Decimal(0),
        min(
            limits.max_loss_per_trade,
            limits.max_daily_loss - (state.day_start_equity - state.equity),
            limits.max_weekly_loss - (state.week_start_equity - state.equity),
            limits.max_drawdown_from_peak - (state.peak_equity - state.equity),
        ),
    )


def _check_sizes(
    order: OrderIntent,
    state: AccountState,
    limits: Limits,
    result: GuardResult,
    *,
    exposure: Decimal,
    direction: int,
    cash_needed: Decimal,
    max_loss: Decimal,
) -> None:
    v = result.violations
    c = result.computed
    budget = _loss_budget(state, limits)
    c["max_loss"] = _fmt(max_loss)
    c["loss_budget"] = _fmt(budget)
    c["order_exposure"] = _fmt(exposure)
    if max_loss > limits.max_loss_per_trade:
        v.append(f"max loss {_fmt(max_loss)} exceeds per-trade limit {limits.max_loss_per_trade}")
    elif max_loss > budget:
        v.append(
            f"max loss {_fmt(max_loss)} exceeds what is left of the loss limits ({_fmt(budget)})"
        )

    existing = sum(
        (p.exposure for p in state.positions if p.symbol == order.symbol),
        Decimal(0),
    )
    position_after = existing + exposure
    c["position_after"] = _fmt(position_after)
    if position_after > limits.max_position:
        v.append(f"position {_fmt(position_after)} would exceed {limits.max_position}")
    if order.sleeve == "B" and position_after > limits.sleeve_caps["B"]:
        v.append(f"news position {_fmt(position_after)} would exceed {limits.sleeve_caps['B']}")

    gross, net, sleeves = _position_totals(state)
    sleeve_after = sleeves[order.sleeve] + exposure
    c["sleeve_after"] = _fmt(sleeve_after)
    if sleeve_after > limits.sleeve_caps[order.sleeve]:
        v.append(
            f"sleeve {order.sleeve} {_fmt(sleeve_after)} would exceed "
            f"{limits.sleeve_caps[order.sleeve]}",
        )
    gross_after = gross + exposure
    net_after = net + exposure * direction
    c["gross_after"] = _fmt(gross_after)
    c["net_after"] = _fmt(net_after)
    if gross_after > limits.max_gross:
        v.append(f"gross exposure {_fmt(gross_after)} would exceed {limits.max_gross}")
    if net_after > limits.max_net_long:
        v.append(f"net long {_fmt(net_after)} would exceed {limits.max_net_long}")

    cash_after = state.cash - cash_needed
    c["cash_after"] = _fmt(cash_after)
    if cash_after < limits.min_cash:
        v.append(f"cash after order {_fmt(cash_after)} would fall below {limits.min_cash}")
    if not limits.margin_allowed and cash_needed > state.cash:
        v.append("order needs margin; margin is not allowed")

    owner_yes_above = limits.owner_yes_threshold(order.sleeve)
    if cash_needed > owner_yes_above:
        result.approvals_needed.append(
            f"order of {_fmt(cash_needed)} is above {owner_yes_above}",
        )


def _check_equity(
    order: OrderIntent,
    state: AccountState,
    market: MarketSnapshot,
    limits: Limits,
    result: GuardResult,
) -> None:
    v = result.violations
    c = result.computed
    held = sum(
        (p.quantity for p in state.positions if p.symbol == order.symbol and p.kind == "equity"),
        Decimal(0),
    )

    if order.intent == "close":
        if order.side != "sell":
            v.append("closing an equity position means selling it (no shorts exist to cover)")
        elif order.quantity > held:
            v.append(f"sell of {order.quantity} exceeds the {held} shares held (no shorting)")
        return

    if order.side != "buy":
        v.append("opening a stock position by selling is shorting, which is banned")
        return
    if order.legs:
        v.append("equity orders take no option legs")

    if market.bid is None or market.ask is None or market.bid <= 0 or market.ask < market.bid:
        v.append("no valid bid/ask quote")
        return
    mid = (market.bid + market.ask) / 2
    spread_pct = _pct(market.ask - market.bid, mid)
    c["spread_pct"] = _fmt(spread_pct)
    if spread_pct > limits.max_spread_pct:
        v.append(f"spread {_fmt(spread_pct)}% exceeds {limits.max_spread_pct}%")
    min_adv = limits.news_min_adv if order.sleeve == "B" else limits.min_adv
    if market.avg_daily_dollar_volume is None:
        v.append("average daily dollar volume not given")
    elif market.avg_daily_dollar_volume < min_adv:
        v.append(f"average daily dollar volume below {min_adv}")

    if order.order_type == "market" and order.sleeve not in ("A", "D"):
        v.append("market orders are only allowed in sleeves A and D")
    entry = order.limit_price if order.order_type == "limit" else market.ask
    if entry is None or entry <= 0:
        v.append("no entry price")
        return
    if order.order_type == "limit" and order.limit_price > market.ask * Decimal("1.01"):
        v.append("limit price is more than 1% above the ask; check for a typo")

    if order.sleeve == "B":
        if order.pre_news_price is None:
            v.append("news trades need the pre-news reference price")
        else:
            cap = order.pre_news_price * (1 + limits.news_max_limit_above_pct / HUNDRED)
            c["news_limit_cap"] = _fmt(cap)
            if entry > cap:
                v.append(f"entry {entry} is above the news cap {_fmt(cap)}; do not chase")

    notional = order.quantity * entry
    c["notional"] = _fmt(notional)
    if order.stop_price is None:
        v.append("opening equity orders need a planned protective stop price (Section 10)")
        return
    if order.stop_price >= entry:
        v.append("protective stop must be below the entry price")
        return
    exit_fees = sale_fees(order.quantity * order.stop_price, order.quantity)
    max_loss = order.quantity * (entry - order.stop_price) + exit_fees
    c["stop_gap_note"] = "max loss assumes the stop fills at its price; gaps can lose more"
    _check_sizes(
        order,
        state,
        limits,
        result,
        exposure=notional,
        direction=1,
        cash_needed=notional,
        max_loss=max_loss,
    )


def _check_option(
    order: OrderIntent,
    state: AccountState,
    market: MarketSnapshot,
    limits: Limits,
    result: GuardResult,
) -> None:
    v = result.violations
    c = result.computed
    legs = order.legs
    if order.quantity != order.quantity.to_integral_value():
        v.append("option contracts must be whole numbers")
    if len(legs) not in (1, 2):
        v.append("only single-leg options and two-leg verticals are allowed")
        return
    if len(market.legs) != len(legs):
        v.append("a quote with open interest is needed for every leg")
        return
    for leg in legs:
        if leg.option_type not in ("call", "put") or leg.side not in ("buy", "sell"):
            v.append("each leg needs option_type call/put and side buy/sell")
            return
        if leg.ratio != 1:
            v.append("ratio structures are not allowed")
            return

    today = state.as_of.date()
    for leg, quote in zip(legs, market.legs, strict=True):
        dte = (leg.expiration - today).days
        if order.intent == "open" and dte < limits.min_dte_any:
            v.append(f"leg expiring {leg.expiration} is inside the last 7 days")
        if quote.open_interest < limits.option_min_oi:
            v.append(f"open interest {quote.open_interest} below {limits.option_min_oi}")
        if quote.bid < 0 or quote.ask <= 0 or quote.ask < quote.bid:
            v.append("invalid option quote")
            continue
        mid = (quote.bid + quote.ask) / 2
        spread = _pct(quote.ask - quote.bid, mid)
        if spread > limits.option_max_spread_pct_of_mid:
            v.append(
                f"option spread {_fmt(spread)}% of mid exceeds {limits.option_max_spread_pct_of_mid}%"
            )

    if order.limit_price is None or order.limit_price < 0:
        return
    contracts = order.quantity
    taf = _round_up_cent(TAF_PER_OPTION_CONTRACT * contracts * len(legs))

    if order.intent == "close":
        # Closing a long single leg is a sell; closing a spread reverses both legs.
        if len(legs) == 1 and legs[0].side != "sell":
            v.append("closing a long option means selling it")
        return

    if len(legs) == 1:
        leg = legs[0]
        if leg.side != "buy" or order.side != "buy":
            v.append("single-leg options must be bought (no naked short options)")
            return
        dte = (leg.expiration - today).days
        if not limits.long_min_dte <= dte <= limits.long_max_dte:
            v.append(f"long option DTE {dte} outside {limits.long_min_dte}-{limits.long_max_dte}")
        if leg.delta is None:
            v.append("long option delta not given")
        elif not limits.long_delta_min <= abs(leg.delta) <= limits.long_delta_max:
            v.append(
                f"|delta| {abs(leg.delta)} outside {limits.long_delta_min}-{limits.long_delta_max}"
            )
        if market.underlying_price is None:
            v.append("underlying price not given (needed to confirm out of the money)")
        else:
            otm = (
                leg.strike > market.underlying_price
                if leg.option_type == "call"
                else leg.strike < market.underlying_price
            )
            if not otm:
                v.append("long options must be out of the money")
        max_loss = order.limit_price * CONTRACT_MULTIPLIER * contracts + taf
        cash_needed = max_loss
        direction = 1 if leg.option_type == "call" else -1
    else:
        a, b = legs
        if a.expiration != b.expiration:
            v.append("vertical spreads need the same expiry (no calendars)")
            return
        if a.option_type != b.option_type:
            v.append("vertical spreads need two calls or two puts")
            return
        if {a.side, b.side} != {"buy", "sell"}:
            v.append("a vertical needs one bought and one sold leg")
            return
        if a.strike == b.strike:
            v.append("vertical legs need different strikes")
            return
        width = (a.strike - b.strike).copy_abs()
        long_leg = a if a.side == "buy" else b
        short_leg = b if long_leg is a else a
        if order.price_effect == "debit":
            if order.limit_price >= width:
                v.append("debit is not below the strike width")
            max_loss_per = order.limit_price
            cash_per = order.limit_price
        elif order.price_effect == "credit":
            if order.limit_price >= width:
                v.append("credit is not below the strike width")
            max_loss_per = width - order.limit_price
            cash_per = width - order.limit_price  # collateral net of credit
        else:
            v.append("spreads need price_effect debit or credit")
            return
        max_loss = max_loss_per * CONTRACT_MULTIPLIER * contracts + taf
        cash_needed = cash_per * CONTRACT_MULTIPLIER * contracts + taf
        if a.option_type == "call":
            direction = 1 if long_leg.strike < short_leg.strike else -1
        else:
            direction = -1 if long_leg.strike > short_leg.strike else 1
        c["spread_width"] = _fmt(width)

    c["direction"] = "bullish" if direction == 1 else "bearish"
    _check_sizes(
        order,
        state,
        limits,
        result,
        exposure=max_loss,
        direction=direction,
        cash_needed=cash_needed,
        max_loss=max_loss,
    )
