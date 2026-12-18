"""Persistent loss counters: peak equity, start-of-day and start-of-week equity, kill switch.

Record a snapshot at the start of every run (Section 4.3), before any order. The first snapshot
of a New York trading date sets that day's starting equity, and the first of an ISO week sets the
week's. Take the first snapshot of the day before the open (the 9:00 ET run) so intraday losses
are counted from the right base.

Once the drawdown from peak reaches the limit, the kill switch latches and stays on until the
owner resets it, even if equity recovers.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

from rh_agent.limits import Limits

NEW_YORK = ZoneInfo("America/New_York")


@dataclass
class Ledger:
    peak_equity: str | None = None
    day: str | None = None
    day_start_equity: str | None = None
    week: str | None = None
    week_start_equity: str | None = None
    kill_switch_latched: bool = False
    kill_switch_at: str | None = None
    history: list[dict[str, str]] = field(default_factory=list)

    @classmethod
    def load(cls, path: str | Path) -> Ledger:
        path = Path(path)
        if not path.exists():
            return cls()
        with open(path, encoding="utf-8") as f:
            return cls(**json.load(f))

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)
        os.replace(tmp, path)

    def snapshot(self, equity: Decimal, as_of: datetime, limits: Limits) -> None:
        if as_of.tzinfo is None:
            raise ValueError("as_of must carry a UTC offset")
        local = as_of.astimezone(NEW_YORK)
        day = local.date().isoformat()
        iso = local.isocalendar()
        week = f"{iso[0]}-W{iso[1]:02d}"
        if self.day != day:
            self.day, self.day_start_equity = day, str(equity)
        if self.week != week:
            self.week, self.week_start_equity = week, str(equity)
        if self.peak_equity is None or equity > Decimal(self.peak_equity):
            self.peak_equity = str(equity)
        if (
            Decimal(self.peak_equity) - equity >= limits.max_drawdown_from_peak
            and not self.kill_switch_latched
        ):
            self.kill_switch_latched = True
            self.kill_switch_at = as_of.isoformat()
        self.history.append({"as_of": as_of.isoformat(), "equity": str(equity)})
        self.history = self.history[-500:]

    def reset_kill_switch(self, equity: Decimal, as_of: datetime, owner_note: str) -> None:
        """Only on the owner's written instruction: clear the latch and restart the peak."""
        if not owner_note.strip():
            raise ValueError("a note quoting the owner's instruction is required")
        self.kill_switch_latched = False
        self.kill_switch_at = None
        self.peak_equity = str(equity)
        self.history.append(
            {"as_of": as_of.isoformat(), "equity": str(equity), "kill_switch_reset": owner_note},
        )

    def fill_state(self, state: dict) -> dict:
        """Add the ledger's counters to a guard state dict where the caller did not supply them."""
        if self.peak_equity is None:
            raise ValueError("ledger has no snapshot yet; run `rh-guard snapshot` first")
        merged = dict(state)
        merged.setdefault("peak_equity", self.peak_equity)
        merged.setdefault("day_start_equity", self.day_start_equity)
        merged.setdefault("week_start_equity", self.week_start_equity)
        merged["kill_switch_latched"] = (
            bool(merged.get("kill_switch_latched")) or self.kill_switch_latched
        )
        return merged
