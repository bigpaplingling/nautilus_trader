"""Trading cost model for Robinhood US equities: no commission, spread, slippage, sale fees."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class CostModel:
    # Half the quoted spread, in basis points of price. The default is the worst case the
    # liquidity filter allows (0.10% spread). Liquid ETFs such as SPY trade far tighter.
    half_spread_bps: float = 5.0
    # Extra adverse move on every fill (market impact, latency, payment-for-order-flow fills).
    slippage_bps: float = 2.0
    # Extra adverse move when a stop triggers, on top of the gap itself.
    stop_slippage_bps: float = 10.0
    commission: float = 0.0
    sec_fee_per_million: float = 20.60  # SEC Section 31, from 2026-04-04
    taf_per_share: float = 0.000195  # FINRA TAF 2026
    taf_max: float = 9.79
    round_fees_up_to_cent: bool = True  # assumption: brokers pass fees through rounded up

    def _adverse(self, extra_bps: float = 0.0) -> float:
        return (self.half_spread_bps + self.slippage_bps + extra_bps) / 10_000

    def buy_fill(self, reference: float) -> float:
        return reference * (1 + self._adverse())

    def sell_fill(self, reference: float, *, stop: bool = False) -> float:
        return reference * (1 - self._adverse(self.stop_slippage_bps if stop else 0.0))

    def _round(self, fee: float) -> float:
        if fee <= 0:
            return 0.0
        return math.ceil(fee * 100 - 1e-9) / 100 if self.round_fees_up_to_cent else fee

    def sale_fees(self, notional: float, shares: float) -> float:
        sec = self._round(notional * self.sec_fee_per_million / 1_000_000)
        taf = self._round(min(shares * self.taf_per_share, self.taf_max))
        return sec + taf + self.commission

    def buy_fees(self) -> float:
        return self.commission
