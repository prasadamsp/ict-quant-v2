"""
time_engine.py — Institutional Clock for the Universal ICT-IPDA Framework V2.0.

Provides minute-precise session classification, macro pulse detection,
killzone gating, and the 90-minute cycle segmentation used by ICT models.

All comparisons use datetime.time objects for O(1) range checks.
No pandas dependency — designed for low-latency live signal generation.
"""
from __future__ import annotations

import json
from datetime import datetime, time
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo          # stdlib 3.9+; falls back to pytz below

try:
    _EST = ZoneInfo("America/New_York")
except Exception:
    import pytz
    _EST = pytz.timezone("America/New_York")   # type: ignore[assignment]


# ── Helper ─────────────────────────────────────────────────────────────────────

def _in(t: time, start: time, end: time) -> bool:
    """True if start <= t < end. Handles overnight ranges (start > end)."""
    if start <= end:
        return start <= t < end
    return t >= start or t < end          # crosses midnight


# ── Window Definitions (all US/Eastern) ───────────────────────────────────────

class _KZ:
    LONDON_S = time(2,  0)
    LONDON_E = time(5,  0)
    NY_AM_S  = time(8, 30)
    NY_AM_E  = time(11,  0)
    NY_PM_S  = time(13, 30)
    NY_PM_E  = time(16,  0)


class _SB:
    """Silver Bullet windows (tightest institutional entry windows)."""
    LONDON_S = time(3,  0)
    LONDON_E = time(4,  0)
    NY_AM_S  = time(10,  0)
    NY_AM_E  = time(11,  0)
    NY_PM_S  = time(14,  0)
    NY_PM_E  = time(15,  0)


# Macro pulse windows — hard-coded algorithmic release zones
_MACROS: list[tuple[time, time, str]] = [
    # London macros
    (time(2, 33),  time(3,  0),  "LONDON_MACRO_1"),
    (time(4,  3),  time(4, 30),  "LONDON_MACRO_2"),
    # NY AM macros
    (time(8, 50),  time(9, 10),  "NY_AM_MACRO_1"),
    (time(9, 50),  time(10, 10), "NY_AM_MACRO_2"),
    (time(10, 50), time(11, 10), "NY_AM_MACRO_3"),
    # Lunch / PM macros
    (time(11, 50), time(12, 10), "LUNCH_MACRO_1"),
    (time(13, 50), time(14, 10), "PM_MACRO_1"),
    (time(15, 50), time(16, 10), "PM_MACRO_2"),
]

# 90-minute quarters anchored at 08:00 EST
_QUARTERS: list[tuple[time, time, int, str]] = [
    (time(8,  0),  time(9, 30),  1, "Accumulation"),
    (time(9, 30),  time(11,  0), 2, "Manipulation"),   # NYSE open inside
    (time(11,  0), time(12, 30), 3, "Distribution"),
    (time(12, 30), time(14,  0), 4, "Reversal/Reset"),
]


# ── TimeEngine ─────────────────────────────────────────────────────────────────

class TimeEngine:
    """
    Institutional Clock — classifies any timestamp into the full ICT time model.

    Instantiate once per session; call get_market_state(dt) on every tick/bar.
    """

    def __init__(self, params_path: Optional[str | Path] = None, instrument: str = "NQ"):
        if params_path is None:
            params_path = Path(__file__).parent.parent.parent / "config" / "params.json"
        with open(params_path) as f:
            cfg = json.load(f)
        self._cfg = cfg.get(instrument, {})
        try:
            self._tz = ZoneInfo(self._cfg.get("timezone", "US/Eastern"))
        except Exception:
            import pytz
            self._tz = pytz.timezone(self._cfg.get("timezone", "US/Eastern"))  # type: ignore

    # ── Core classification methods ────────────────────────────────────────────

    def _to_local(self, dt: datetime) -> datetime:
        """Convert any datetime to the instrument's local timezone."""
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=ZoneInfo("UTC"))
        return dt.astimezone(self._tz)

    def get_killzone(self, t: time) -> str:
        """Return the killzone name or 'NONE'."""
        if _in(t, _KZ.LONDON_S, _KZ.LONDON_E):
            return "LONDON"
        if _in(t, _KZ.NY_AM_S, _KZ.NY_AM_E):
            return "NY_AM"
        if _in(t, _KZ.NY_PM_S, _KZ.NY_PM_E):
            return "NY_PM"
        return "NONE"

    def get_macro(self, t: time) -> tuple[bool, str]:
        """Return (is_active, macro_name). O(n) over 8 hard-coded windows."""
        for start, end, name in _MACROS:
            if _in(t, start, end):
                return True, name
        return False, ""

    def get_quarter(self, t: time) -> tuple[Optional[int], str]:
        """Return (quarter_number, label) or (None, '') outside the 08:00–14:00 range."""
        for start, end, q, label in _QUARTERS:
            if _in(t, start, end):
                return q, label
        return None, ""

    def is_silver_bullet(self, t: time) -> bool:
        """True if inside any Silver Bullet window."""
        return (
            _in(t, _SB.LONDON_S, _SB.LONDON_E) or
            _in(t, _SB.NY_AM_S,  _SB.NY_AM_E)  or
            _in(t, _SB.NY_PM_S,  _SB.NY_PM_E)
        )

    # ── Primary interface ──────────────────────────────────────────────────────

    def get_market_state(self, current_time: datetime) -> dict:
        """
        Return the full institutional time state for a given datetime.

        Args:
            current_time: timezone-aware or naive UTC datetime.

        Returns:
            {
                "timestamp":        ISO-8601 string (local TZ),
                "killzone":         "LONDON" | "NY_AM" | "NY_PM" | "NONE",
                "macro_active":     bool,
                "macro_name":       str  (empty string if not active),
                "current_quarter":  1 | 2 | 3 | 4 | None,
                "quarter_label":    str  (e.g. "Accumulation"),
                "is_silver_bullet": bool,
                "is_tradable_window": bool  (True if killzone OR macro active),
            }
        """
        local_dt = self._to_local(current_time)
        t        = local_dt.time()

        kz              = self.get_killzone(t)
        macro_active, macro_name = self.get_macro(t)
        quarter, qlabel = self.get_quarter(t)
        silver          = self.is_silver_bullet(t)

        return {
            "timestamp":          local_dt.isoformat(),
            "killzone":           kz,
            "macro_active":       macro_active,
            "macro_name":         macro_name,
            "current_quarter":    quarter,
            "quarter_label":      qlabel,
            "is_silver_bullet":   silver,
            "is_tradable_window": kz != "NONE" or macro_active,
        }

    # ── Batch helper (for backtesting on a DatetimeIndex) ─────────────────────

    def classify_series(self, timestamps) -> list[dict]:
        """
        Classify a sequence of datetimes. Returns a list of market state dicts.
        Useful for annotating historical bars without loading pandas in this module.
        """
        return [self.get_market_state(ts) for ts in timestamps]


# ── Smoke test ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import json as _json
    from datetime import timezone

    engine = TimeEngine()

    test_cases = [
        ("02:45 EST — London Macro 1",    datetime(2026, 4, 18,  7, 45, tzinfo=timezone.utc)),
        ("03:30 EST — London Silver Bullet", datetime(2026, 4, 18,  8, 30, tzinfo=timezone.utc)),
        ("09:55 EST — NY AM Macro 2",     datetime(2026, 4, 18, 13, 55, tzinfo=timezone.utc)),
        ("10:15 EST — NY AM Killzone",    datetime(2026, 4, 18, 14, 15, tzinfo=timezone.utc)),
        ("10:30 EST — NY AM Silver Bullet", datetime(2026, 4, 18, 14, 30, tzinfo=timezone.utc)),
        ("12:00 EST — Outside all zones", datetime(2026, 4, 18, 16,  0, tzinfo=timezone.utc)),
        ("14:30 EST — NY PM Killzone",    datetime(2026, 4, 18, 18, 30, tzinfo=timezone.utc)),
        ("14:30 EST — NY PM Silver Bullet", datetime(2026, 4, 18, 18, 30, tzinfo=timezone.utc)),
    ]

    print(f"\n{'='*65}")
    print(f"  ICT TimeEngine — Institutional Clock Audit")
    print(f"{'='*65}\n")

    for label, dt in test_cases:
        state = engine.get_market_state(dt)
        print(f"  [{label}]")
        print(f"    Killzone:        {state['killzone']}")
        print(f"    Macro active:    {state['macro_active']} ({state['macro_name']})")
        print(f"    Quarter:         {state['current_quarter']} — {state['quarter_label']}")
        print(f"    Silver Bullet:   {state['is_silver_bullet']}")
        print(f"    Tradable window: {state['is_tradable_window']}")
        print()

    print("  ✓ TimeEngine audit complete.\n")
