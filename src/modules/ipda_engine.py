"""
ipda_engine.py — Interbank Price Delivery Algorithm (IPDA) Dealing Range Engine.

Calculates the institutional 3-tier dealing range (20/40/60-day lookbacks)
and identifies whether price is in Premium, Discount, or Equilibrium relative
to smart-money reference ranges.

Key concepts implemented:
  - Nested dealing ranges (20d short-term, 40d intermediate, 60d institutional)
  - Equilibrium (50% Fibonacci of each range) as the neutral dividing line
  - Liquidity void flag: price trading outside the 20-day range = Turtle Soup zone
  - Nested state detection: can be in 60d Discount but 20d Premium simultaneously
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import pandas as pd


# ── Data Structures ────────────────────────────────────────────────────────────

@dataclass
class DealingRange:
    """A single IPDA lookback range with its key levels."""
    period: int              # 20, 40, or 60
    high: float
    low: float
    equilibrium: float       # (high + low) / 2 — the 50% CE level
    state: str               # "PREMIUM" | "DISCOUNT" | "EQUILIBRIUM"
    outside_range: bool      # True if price is beyond high or low (Turtle Soup zone)

    @classmethod
    def build(cls, period: int, high: float, low: float, price: float) -> "DealingRange":
        eq = (high + low) / 2
        band = (high - low) * 0.02        # 2% neutral band around EQ
        if price > eq + band:
            state = "PREMIUM"
        elif price < eq - band:
            state = "DISCOUNT"
        else:
            state = "EQUILIBRIUM"
        outside = price > high or price < low
        return cls(period, round(high, 4), round(low, 4), round(eq, 4), state, outside)


@dataclass
class IPDAContext:
    """Full IPDA state snapshot for the current bar."""
    price: float
    range_20d: DealingRange
    range_40d: DealingRange
    range_60d: DealingRange

    # Derived fields
    primary_state: str       # Based on 60d range (highest-timeframe bias)
    nested_state: str        # e.g. "60d_DISCOUNT / 20d_PREMIUM" for complex reversals
    liquidity_void: bool     # Price outside 20d range → Turtle Soup territory
    turtle_soup_side: str    # "ABOVE" | "BELOW" | "NONE"
    confluence_discount: bool  # All 3 ranges agree on DISCOUNT
    confluence_premium: bool   # All 3 ranges agree on PREMIUM

    def to_dict(self) -> dict:
        return {
            "dealing_range": {
                "20d_high":        self.range_20d.high,
                "20d_low":         self.range_20d.low,
                "20d_eq":          self.range_20d.equilibrium,
                "20d_state":       self.range_20d.state,
                "40d_high":        self.range_40d.high,
                "40d_low":         self.range_40d.low,
                "40d_eq":          self.range_40d.equilibrium,
                "40d_state":       self.range_40d.state,
                "60d_high":        self.range_60d.high,
                "60d_low":         self.range_60d.low,
                "60d_eq":          self.range_60d.equilibrium,
                "60d_state":       self.range_60d.state,
            },
            "state":               self.primary_state,
            "nested_state":        self.nested_state,
            "liquidity_void":      self.liquidity_void,
            "turtle_soup_side":    self.turtle_soup_side,
            "confluence_discount": self.confluence_discount,
            "confluence_premium":  self.confluence_premium,
        }


# ── IPDAEngine ─────────────────────────────────────────────────────────────────

class IPDAEngine:
    """
    Calculates IPDA dealing ranges and state for any given date.

    Args:
        daily_df: DataFrame with columns [open, high, low, close] and a
                  DatetimeIndex (UTC-aware). Must have at least 60 rows of
                  daily history before the evaluation date.
    """

    PERIODS = [20, 40, 60]

    def __init__(self, daily_df: pd.DataFrame) -> None:
        self._validate(daily_df)
        self.df = daily_df.copy()
        # Normalise column names to lowercase
        self.df.columns = [c.lower() for c in self.df.columns]

    # ── Validation ─────────────────────────────────────────────────────────────

    def _validate(self, df: pd.DataFrame) -> None:
        required = {"high", "low", "close"}
        cols = {c.lower() for c in df.columns}
        missing = required - cols
        if missing:
            raise ValueError(f"IPDAEngine: daily_df missing columns: {missing}")
        if len(df) < 60:
            raise ValueError(
                f"IPDAEngine: need at least 60 daily bars, got {len(df)}. "
                "Ensure historical data loads enough warmup."
            )

    # ── Core Calculation ───────────────────────────────────────────────────────

    def _dealing_range(
        self, period: int, bars_before: pd.DataFrame, price: float
    ) -> DealingRange:
        """
        Calculate the High/Low/EQ for `period` daily bars ending at bars_before.

        Uses only bars strictly before the current evaluation date to prevent
        lookahead bias during backtesting.
        """
        window = bars_before.tail(period)
        if len(window) < period:
            raise ValueError(
                f"IPDAEngine: need {period} daily bars, only {len(window)} available."
            )
        high = float(window["high"].max())
        low  = float(window["low"].min())
        return DealingRange.build(period, high, low, price)

    # ── Primary Interface ──────────────────────────────────────────────────────

    def get_ipda_context(
        self,
        current_price: float,
        as_of: Optional[pd.Timestamp] = None,
    ) -> IPDAContext:
        """
        Return the full IPDA state for a given price at a given point in time.

        Args:
            current_price: The instrument's current price (close or last).
            as_of: Evaluation timestamp. If None, uses the latest bar in df.
                   All lookback windows are calculated strictly before this date.

        Returns:
            IPDAContext — full dealing range snapshot.
        """
        if as_of is None:
            bars_before = self.df.iloc[:-1]   # exclude current bar
        else:
            bars_before = self.df[self.df.index < as_of]

        if len(bars_before) < 60:
            raise ValueError(
                f"IPDAEngine: insufficient history before {as_of}. "
                f"Need 60 daily bars, have {len(bars_before)}."
            )

        r20 = self._dealing_range(20, bars_before, current_price)
        r40 = self._dealing_range(40, bars_before, current_price)
        r60 = self._dealing_range(60, bars_before, current_price)

        # Turtle Soup detection: price outside the tightest (20d) range
        if current_price > r20.high:
            turtle_side = "ABOVE"
        elif current_price < r20.low:
            turtle_side = "BELOW"
        else:
            turtle_side = "NONE"

        nested = f"60d_{r60.state} / 40d_{r40.state} / 20d_{r20.state}"

        return IPDAContext(
            price=current_price,
            range_20d=r20,
            range_40d=r40,
            range_60d=r60,
            primary_state=r60.state,
            nested_state=nested,
            liquidity_void=turtle_side != "NONE",
            turtle_soup_side=turtle_side,
            confluence_discount=all(
                r.state == "DISCOUNT" for r in [r20, r40, r60]
            ),
            confluence_premium=all(
                r.state == "PREMIUM" for r in [r20, r40, r60]
            ),
        )

    def get_market_premium_discount(
        self,
        current_price: float,
        as_of: Optional[pd.Timestamp] = None,
    ) -> str:
        """
        Simplified interface: returns "PREMIUM", "DISCOUNT", or "EQUILIBRIUM"
        based on the 60-day institutional dealing range.
        """
        ctx = self.get_ipda_context(current_price, as_of)
        return ctx.primary_state


# ── Smoke test ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import numpy as np

    rng = np.random.default_rng(42)
    dates = pd.date_range("2025-06-01", periods=120, freq="B", tz="UTC")
    closes = 18000 + np.cumsum(rng.normal(0, 50, 120))
    daily_df = pd.DataFrame({
        "open":  closes - rng.uniform(10, 30, 120),
        "high":  closes + rng.uniform(20, 60, 120),
        "low":   closes - rng.uniform(20, 60, 120),
        "close": closes,
    }, index=dates)

    engine = IPDAEngine(daily_df)
    test_price = float(daily_df["close"].iloc[-1])

    ctx = engine.get_ipda_context(test_price)

    print(f"\n{'='*60}")
    print(f"  IPDA Engine — Dealing Range Audit")
    print(f"{'='*60}")
    print(f"  Current price:      {test_price:.2f}")
    print(f"  Primary state:      {ctx.primary_state}")
    print(f"  Nested state:       {ctx.nested_state}")
    print(f"  Liquidity void:     {ctx.liquidity_void} ({ctx.turtle_soup_side})")
    print(f"  Full confluence:    discount={ctx.confluence_discount}  premium={ctx.confluence_premium}")
    print()
    for r in [ctx.range_20d, ctx.range_40d, ctx.range_60d]:
        print(f"  {r.period:>2}d  H={r.high:>10.2f}  L={r.low:>10.2f}  EQ={r.equilibrium:>10.2f}  → {r.state}")
    print(f"\n  ✓ IPDAEngine audit complete.\n")
