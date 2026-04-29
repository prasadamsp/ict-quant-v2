"""
benchmarks.py — Opening Benchmarks & Gap Engine for ICT-IPDA Framework V2.0.

Tracks the "True North" institutional price references:
  - Midnight Open (00:00 EST): Power of Three anchor — defines Premium/Discount for the day
  - 08:30 Open: US Equities/Futures volatility benchmark
  - NWOG: New Week Opening Gap (Friday 17:00 → Sunday 18:00 EST)
  - NDOG: New Day Opening Gap (previous day 17:00 → current day 18:00 EST)
  - CE:   Consequent Encroachment = 50% of each gap (institutional magnet level)

Permission Gate:
  is_long_allowed()  → price BELOW midnight open AND HTF bias BULLISH
  is_short_allowed() → price ABOVE midnight open AND HTF bias BEARISH

Design notes:
  - All benchmark levels are computed once per session and cached in _state.
  - Works with any OHLCV DataFrame that has a DatetimeIndex.
  - For equity index proxies (^NDX, ^GSPC) that only have RTH data (09:30–16:00),
    midnight open is approximated by the previous day's close or the RTH open.
    For CME futures (NQ=F, ES=F) with Globex overnight data, the exact 00:00 bar is used.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import time
from typing import Optional
from zoneinfo import ZoneInfo

import pandas as pd

try:
    _EST = ZoneInfo("America/New_York")
except Exception:
    import pytz
    _EST = pytz.timezone("America/New_York")   # type: ignore[assignment]


# ── Data Structures ────────────────────────────────────────────────────────────

@dataclass
class Gap:
    """An opening gap with its Consequent Encroachment midpoint."""
    name: str            # "NWOG" | "NDOG"
    upper: float         # higher price of the gap
    lower: float         # lower price of the gap
    ce: float            # 50% midpoint — the magnet level
    bullish: bool        # True if gap is above prior close (bullish gap-up)
    size: float          # absolute gap size in points

    @classmethod
    def build(cls, name: str, prior_close: float, new_open: float) -> "Gap":
        upper  = max(prior_close, new_open)
        lower  = min(prior_close, new_open)
        ce     = (upper + lower) / 2
        size   = upper - lower
        bullish = new_open > prior_close
        return cls(name, round(upper, 4), round(lower, 4), round(ce, 4), bullish, round(size, 4))

    @property
    def is_valid(self) -> bool:
        """A gap only exists if there is an actual price discontinuity."""
        return self.size > 0


@dataclass
class BenchmarkState:
    """Full opening benchmark snapshot for the current trading session."""
    date: str                         # YYYY-MM-DD (EST)
    midnight_open: Optional[float]    # 00:00 EST bar open
    rth_open: Optional[float]         # 08:30 EST open (equity/futures benchmark)
    ndog: Optional[Gap]               # New Day Opening Gap
    nwog: Optional[Gap]               # New Week Opening Gap (None on non-Mondays)
    htf_bias: str                     # "BULLISH" | "BEARISH" | "NEUTRAL" (from IPDA)
    current_price: float = 0.0

    @property
    def ndog_ce(self) -> Optional[float]:
        return self.ndog.ce if self.ndog and self.ndog.is_valid else None

    @property
    def nwog_ce(self) -> Optional[float]:
        return self.nwog.ce if self.nwog and self.nwog.is_valid else None

    def is_long_allowed(self) -> bool:
        """
        Buy permission gate.
        ICT Rule: Long ONLY if price is in Discount (below Midnight Open)
                  AND the HTF bias is Bullish.
        """
        if self.midnight_open is None:
            return False
        return self.current_price < self.midnight_open and self.htf_bias == "BULLISH"

    def is_short_allowed(self) -> bool:
        """
        Sell permission gate.
        ICT Rule: Short ONLY if price is in Premium (above Midnight Open)
                  AND the HTF bias is Bearish.
        """
        if self.midnight_open is None:
            return False
        return self.current_price > self.midnight_open and self.htf_bias == "BEARISH"

    def trade_permission(self) -> bool:
        """True if either long OR short is permitted."""
        return self.is_long_allowed() or self.is_short_allowed()

    def to_dict(self) -> dict:
        return {
            "date":        self.date,
            "benchmarks": {
                "midnight": self.midnight_open,
                "830am":    self.rth_open,
            },
            "gaps": {
                "ndog_upper":  self.ndog.upper  if self.ndog else None,
                "ndog_lower":  self.ndog.lower  if self.ndog else None,
                "ndog_ce":     self.ndog_ce,
                "nwog_upper":  self.nwog.upper  if self.nwog else None,
                "nwog_lower":  self.nwog.lower  if self.nwog else None,
                "nwog_ce":     self.nwog_ce,
            },
            "price_vs_midnight": (
                "DISCOUNT" if (self.midnight_open and self.current_price < self.midnight_open)
                else "PREMIUM" if (self.midnight_open and self.current_price > self.midnight_open)
                else "AT_OPEN"
            ),
            "long_allowed":  self.is_long_allowed(),
            "short_allowed": self.is_short_allowed(),
            "trade_permission": self.trade_permission(),
        }


# ── BenchmarkEngine ────────────────────────────────────────────────────────────

class BenchmarkEngine:
    """
    Extracts and persists institutional opening benchmarks for any trading date.

    Instantiate once with the full historical OHLCV dataframe.
    Call get_benchmark_state(bar_time, current_price, htf_bias) on each bar.
    Results are cached per trading date — benchmarks are computed once per day.
    """

    # Exact EST times used for benchmark extraction
    _MIDNIGHT_H, _MIDNIGHT_M = 0,  0
    _RTH_H,      _RTH_M      = 8, 30
    _SESSION_CLOSE_H          = 17   # CME Globex daily settlement
    _SESSION_OPEN_H           = 18   # CME Globex daily re-open

    def __init__(self, intraday_df: pd.DataFrame) -> None:
        """
        Args:
            intraday_df: OHLCV DataFrame with UTC DatetimeIndex.
                         Works best with 1m/5m data; degrades gracefully to H1.
                         For RTH-only proxies (^NDX), midnight open uses prev close.
        """
        self._df   = intraday_df.copy()
        self._df.columns = [c.lower() for c in self._df.columns]
        self._cache: dict[str, BenchmarkState] = {}   # keyed by "YYYY-MM-DD"

    # ── Internal Helpers ───────────────────────────────────────────────────────

    def _to_est(self, ts: pd.Timestamp) -> pd.Timestamp:
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        return ts.tz_convert(_EST)

    def _est_date(self, ts: pd.Timestamp) -> str:
        return self._to_est(ts).strftime("%Y-%m-%d")

    def _find_price_at(
        self,
        date_str: str,
        hour: int,
        minute: int,
        col: str = "open",
        tolerance_minutes: int = 60,
    ) -> Optional[float]:
        """
        Return the open/close price for a bar as close to (date, hour, minute) EST
        as possible within tolerance_minutes. Returns None if not found.
        """
        target_h = hour * 60 + minute
        day_bars = self._df[
            [self._est_date(ts) == date_str for ts in self._df.index]
        ]
        if day_bars.empty:
            return None

        best_bar  = None
        best_diff = float("inf")
        for ts in day_bars.index:
            est = self._to_est(ts)
            diff = abs(est.hour * 60 + est.minute - target_h)
            if diff < best_diff and diff <= tolerance_minutes:
                best_diff = diff
                best_bar  = ts

        if best_bar is None:
            return None
        return float(day_bars.loc[best_bar, col])

    def _get_prev_session_close(self, date_str: str) -> Optional[float]:
        """
        Previous session's close: the bar nearest to 17:00 EST on the prior
        trading day. For CME Globex instruments this is the daily settlement.
        For RTH-only data, uses the last bar of the prior trading day.
        """
        day_bars = self._df[
            [self._est_date(ts) == date_str for ts in self._df.index]
        ]
        if day_bars.empty:
            return None
        # Last bar of that day
        return float(day_bars.iloc[-1]["close"])

    def _build_ndog(self, date_str: str, trading_dates: list[str]) -> Optional[Gap]:
        """
        NDOG = gap between prior day's 17:00 close and current day's 18:00 open.
        For RTH-only data: prior day last close vs current day first open.
        """
        idx = trading_dates.index(date_str) if date_str in trading_dates else -1
        if idx <= 0:
            return None

        prior_date = trading_dates[idx - 1]
        prior_close = self._find_price_at(prior_date, 17, 0, col="close", tolerance_minutes=120)
        if prior_close is None:
            prior_close = self._get_prev_session_close(prior_date)

        current_open = self._find_price_at(date_str, 18, 0, col="open", tolerance_minutes=120)
        if current_open is None:
            # Fallback to RTH open for equity proxies
            current_open = self._find_price_at(date_str, 8, 30, col="open", tolerance_minutes=120)

        if prior_close is None or current_open is None:
            return None

        return Gap.build("NDOG", prior_close, current_open)

    def _build_nwog(self, date_str: str, trading_dates: list[str]) -> Optional[Gap]:
        """
        NWOG = gap between Friday 17:00 close and Sunday/Monday 18:00 open.
        Only computed on Mondays (first day of the new trading week).
        """
        from datetime import datetime
        try:
            dt = datetime.strptime(date_str, "%Y-%m-%d")
        except ValueError:
            return None

        if dt.weekday() != 0:    # 0 = Monday
            return None

        idx = trading_dates.index(date_str) if date_str in trading_dates else -1
        if idx <= 0:
            return None

        friday_date  = trading_dates[idx - 1]
        friday_close = self._find_price_at(friday_date, 17, 0, col="close", tolerance_minutes=120)
        if friday_close is None:
            friday_close = self._get_prev_session_close(friday_date)

        monday_open = self._find_price_at(date_str, 18, 0, col="open", tolerance_minutes=120)
        if monday_open is None:
            monday_open = self._find_price_at(date_str, 8, 30, col="open", tolerance_minutes=120)

        if friday_close is None or monday_open is None:
            return None

        return Gap.build("NWOG", friday_close, monday_open)

    # ── Primary Interface ──────────────────────────────────────────────────────

    def get_benchmark_state(
        self,
        bar_time: pd.Timestamp,
        current_price: float,
        htf_bias: str = "NEUTRAL",
    ) -> BenchmarkState:
        """
        Return the full benchmark state for the current bar.

        Args:
            bar_time:      Current bar's UTC timestamp.
            current_price: Current close or last price.
            htf_bias:      Higher-timeframe bias from IPDA ("BULLISH"/"BEARISH"/"NEUTRAL").

        Returns:
            BenchmarkState — fully populated for the current trading date.
        """
        date_str = self._est_date(bar_time)

        if date_str not in self._cache:
            self._cache[date_str] = self._compute(date_str, htf_bias)

        state = self._cache[date_str]
        state.current_price = current_price
        state.htf_bias = htf_bias
        return state

    def _compute(self, date_str: str, htf_bias: str) -> BenchmarkState:
        """Compute and cache all benchmarks for a single trading date."""
        trading_dates = sorted({
            self._est_date(ts) for ts in self._df.index
        })

        midnight_open = self._find_price_at(date_str, 0, 0, col="open", tolerance_minutes=90)
        rth_open      = self._find_price_at(date_str, 8, 30, col="open", tolerance_minutes=60)

        # Fallbacks for RTH-only data (e.g., ^NDX equity proxy)
        if midnight_open is None:
            idx = trading_dates.index(date_str) if date_str in trading_dates else -1
            if idx > 0:
                midnight_open = self._get_prev_session_close(trading_dates[idx - 1])

        ndog = self._build_ndog(date_str, trading_dates)
        nwog = self._build_nwog(date_str, trading_dates)

        return BenchmarkState(
            date=date_str,
            midnight_open=midnight_open,
            rth_open=rth_open,
            ndog=ndog,
            nwog=nwog,
            htf_bias=htf_bias,
            current_price=0.0,
        )

    def get_all_gaps(self, bar_time: pd.Timestamp) -> dict:
        """Return a flat dict of all gap levels for the current date."""
        date_str = self._est_date(bar_time)
        if date_str not in self._cache:
            self._compute(date_str, "NEUTRAL")
        state = self._cache[date_str]
        return {
            "nwog_ce":  state.nwog_ce,
            "ndog_ce":  state.ndog_ce,
        }


# ── Combined InstitutionalContext Builder ──────────────────────────────────────

def build_institutional_context(
    ipda_ctx,         # IPDAContext from ipda_engine.py
    bench_state: BenchmarkState,
) -> dict:
    """
    Merge IPDA dealing range + benchmark state into the unified
    InstitutionalContext dict required by the signal engine.
    """
    ipda_dict  = ipda_ctx.to_dict()
    bench_dict = bench_state.to_dict()

    return {
        "dealing_range": ipda_dict["dealing_range"],
        "state":         ipda_dict["state"],
        "nested_state":  ipda_dict["nested_state"],
        "benchmarks": {
            "midnight": bench_dict["benchmarks"]["midnight"],
            "830am":    bench_dict["benchmarks"]["830am"],
        },
        "gaps": {
            "nwog_ce": bench_dict["gaps"]["nwog_ce"],
            "ndog_ce": bench_dict["gaps"]["ndog_ce"],
        },
        "liquidity_void":      ipda_dict["liquidity_void"],
        "turtle_soup_side":    ipda_dict["turtle_soup_side"],
        "confluence_discount": ipda_dict["confluence_discount"],
        "confluence_premium":  ipda_dict["confluence_premium"],
        "trade_permission":    bench_dict["trade_permission"],
        "long_allowed":        bench_dict["long_allowed"],
        "short_allowed":       bench_dict["short_allowed"],
    }


# ── Smoke test ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import numpy as np
    from ipda_engine import IPDAEngine

    rng = np.random.default_rng(7)

    # Build 90 days of daily data (for IPDA)
    d_dates = pd.date_range("2025-10-01", periods=90, freq="B", tz="UTC")
    d_close = 21000 + np.cumsum(rng.normal(0, 80, 90))
    daily_df = pd.DataFrame({
        "open":  d_close - rng.uniform(10, 40, 90),
        "high":  d_close + rng.uniform(30, 90, 90),
        "low":   d_close - rng.uniform(30, 90, 90),
        "close": d_close,
    }, index=d_dates)

    # Build 5 days of H1 intraday data (for Benchmarks)
    h1_dates = pd.date_range("2026-01-05 14:30", periods=30, freq="h", tz="UTC")
    h1_close = 21500 + np.cumsum(rng.normal(0, 20, 30))
    intraday_df = pd.DataFrame({
        "open":  h1_close - rng.uniform(5, 15, 30),
        "high":  h1_close + rng.uniform(5, 25, 30),
        "low":   h1_close - rng.uniform(5, 25, 30),
        "close": h1_close,
    }, index=h1_dates)

    ipda    = IPDAEngine(daily_df)
    benches = BenchmarkEngine(intraday_df)

    test_time  = h1_dates[-1]
    test_price = float(h1_close[-1])

    ipda_ctx   = ipda.get_ipda_context(test_price, as_of=test_time)
    htf_bias   = ipda_ctx.primary_state.replace("EQUILIBRIUM", "NEUTRAL")
    bench_state = benches.get_benchmark_state(test_time, test_price, htf_bias)
    ctx        = build_institutional_context(ipda_ctx, bench_state)

    print(f"\n{'='*65}")
    print(f"  BenchmarkEngine + InstitutionalContext — Audit")
    print(f"{'='*65}")
    print(f"  Current price:      {test_price:.2f}")
    print(f"  IPDA state:         {ctx['state']}  ({ctx['nested_state']})")
    print(f"  Midnight open:      {ctx['benchmarks']['midnight']}")
    print(f"  8:30 open:          {ctx['benchmarks']['830am']}")
    print(f"  NDOG CE:            {ctx['gaps']['ndog_ce']}")
    print(f"  NWOG CE:            {ctx['gaps']['nwog_ce']}")
    print(f"  Liquidity void:     {ctx['liquidity_void']} ({ctx['turtle_soup_side']})")
    print(f"  Long allowed:       {ctx['long_allowed']}")
    print(f"  Short allowed:      {ctx['short_allowed']}")
    print(f"  Trade permission:   {ctx['trade_permission']}")
    print(f"\n  ✓ BenchmarkEngine audit complete.\n")
