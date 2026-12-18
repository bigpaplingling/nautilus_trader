"""Load the owner's hard limits (Section 3) from a TOML file as exact decimals."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

SLEEVES = ("A", "B", "C", "D", "E")
MODES = ("PROPOSE", "CONFIRM", "AUTO")

DEFAULT_LIMITS_PATH = Path(__file__).resolve().parents[2] / "limits.toml"


@dataclass(frozen=True)
class Limits:
    min_cash: Decimal
    margin_allowed: bool
    max_loss_per_trade: Decimal
    max_daily_loss: Decimal
    max_weekly_loss: Decimal
    max_drawdown_from_peak: Decimal
    max_position: Decimal
    max_gross: Decimal
    max_net_long: Decimal
    sleeve_caps: dict[str, Decimal]
    max_open_orders: int
    max_orders_per_day: int
    owner_yes_above: Decimal
    owner_yes_above_by_sleeve: dict[str, Decimal]
    min_adv: Decimal
    news_min_adv: Decimal
    max_spread_pct: Decimal
    option_min_oi: int
    option_max_spread_pct_of_mid: Decimal
    news_max_limit_above_pct: Decimal
    modes: dict[str, str]
    approved_strategies: frozenset[str]
    long_delta_min: Decimal
    long_delta_max: Decimal
    long_min_dte: int
    long_max_dte: int
    min_dte_any: int
    max_quote_age_seconds: int

    def mode(self, sleeve: str) -> str:
        """Return the sleeve's mode; a missing or unknown mode reads as PROPOSE (Section 2)."""
        mode = self.modes.get(sleeve, "PROPOSE")
        return mode if mode in MODES else "PROPOSE"

    def owner_yes_threshold(self, sleeve: str) -> Decimal:
        """Return the order size above which the owner's yes is needed, even in AUTO."""
        return self.owner_yes_above_by_sleeve.get(sleeve, self.owner_yes_above)


def _dec(value: object, name: str) -> Decimal:
    if isinstance(value, float):
        raise ValueError(f"{name} must be a string or integer, not a float, to stay exact")
    try:
        result = Decimal(str(value))
    except Exception as e:
        raise ValueError(f"{name} is not a number: {value!r}") from e
    if not result.is_finite() or result < 0:
        raise ValueError(f"{name} must be a finite non-negative number: {value!r}")
    return result


def load_limits(path: str | Path | None = None) -> Limits:
    path = Path(path) if path else DEFAULT_LIMITS_PATH
    with open(path, "rb") as f:
        raw = tomllib.load(f)

    caps = raw["size"]["sleeve_caps"]
    missing = [s for s in SLEEVES if s not in caps]
    if missing:
        raise ValueError(f"sleeve_caps missing sleeves: {missing}")
    by_sleeve = raw["orders"].get("owner_yes_above_by_sleeve", {})
    unknown = [s for s in by_sleeve if s not in SLEEVES]
    if unknown:
        raise ValueError(f"owner_yes_above_by_sleeve has unknown sleeves: {unknown}")

    return Limits(
        min_cash=_dec(raw["account"]["min_cash"], "min_cash"),
        margin_allowed=bool(raw["account"]["margin_allowed"]),
        max_loss_per_trade=_dec(raw["loss"]["max_loss_per_trade"], "max_loss_per_trade"),
        max_daily_loss=_dec(raw["loss"]["max_daily_loss"], "max_daily_loss"),
        max_weekly_loss=_dec(raw["loss"]["max_weekly_loss"], "max_weekly_loss"),
        max_drawdown_from_peak=_dec(
            raw["loss"]["max_drawdown_from_peak"],
            "max_drawdown_from_peak",
        ),
        max_position=_dec(raw["size"]["max_position"], "max_position"),
        max_gross=_dec(raw["size"]["max_gross"], "max_gross"),
        max_net_long=_dec(raw["size"]["max_net_long"], "max_net_long"),
        sleeve_caps={s: _dec(caps[s], f"sleeve_caps.{s}") for s in SLEEVES},
        max_open_orders=int(raw["orders"]["max_open_orders"]),
        max_orders_per_day=int(raw["orders"]["max_orders_per_day"]),
        owner_yes_above=_dec(raw["orders"]["owner_yes_above"], "owner_yes_above"),
        owner_yes_above_by_sleeve={
            s: _dec(v, f"owner_yes_above_by_sleeve.{s}")
            for s, v in by_sleeve.items()
        },
        min_adv=_dec(raw["liquidity"]["min_avg_daily_dollar_volume"], "min_adv"),
        news_min_adv=_dec(raw["liquidity"]["news_min_avg_daily_dollar_volume"], "news_min_adv"),
        max_spread_pct=_dec(raw["liquidity"]["max_spread_pct_of_price"], "max_spread_pct"),
        option_min_oi=int(raw["liquidity"]["option_min_open_interest"]),
        option_max_spread_pct_of_mid=_dec(
            raw["liquidity"]["option_max_spread_pct_of_mid"],
            "option_max_spread_pct_of_mid",
        ),
        news_max_limit_above_pct=_dec(
            raw["news"]["max_limit_above_pre_news_pct"],
            "news_max_limit_above_pct",
        ),
        modes={s: str(raw.get("modes", {}).get(s, "PROPOSE")).upper() for s in SLEEVES},
        approved_strategies=frozenset(raw.get("strategies", {}).get("approved", [])),
        long_delta_min=_dec(raw["options"]["long_delta_min"], "long_delta_min"),
        long_delta_max=_dec(raw["options"]["long_delta_max"], "long_delta_max"),
        long_min_dte=int(raw["options"]["long_min_dte"]),
        long_max_dte=int(raw["options"]["long_max_dte"]),
        min_dte_any=int(raw["options"]["min_dte_any"]),
        max_quote_age_seconds=int(raw["data"]["max_quote_age_seconds"]),
    )
