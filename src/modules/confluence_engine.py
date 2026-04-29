"""
confluence_engine.py — Universal SMT (Smart Money Technique) Confluence Engine.

Detects divergence between two correlated assets. When Asset A makes a new extreme
but Asset B fails to confirm, Smart Money is signalling a trap — the move is
institutionally engineered, not organic.

The check is limited to the last 5 candles for speed and relevance. Divergences
older than 5 bars are considered stale and carry no actionable information.

Validation requires the divergence to occur at a PD Array or during a Liquidity
Sweep — without that context it is noise, not signal.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd

try:
    from .pd_array_matrix import PDArray
except ImportError:
    from pd_array_matrix import PDArray  # type: ignore[no-redef]


# ── Data Structures ────────────────────────────────────────────────────────────

@dataclass
class SMTDivergence:
    """A confirmed Smart Money divergence between two correlated assets."""
    direction: str           # "BULLISH" | "BEARISH"
    asset_a_extreme: float   # the extreme Asset A made
    asset_b_extreme: float   # what Asset B made (non-confirmation)
    bar_index: int           # position in the aligned window where confirmed
    at_pd_array: bool        # True if extreme is inside an active PD Array
    at_sweep: bool           # True if a liquidity level was swept (Turtle Soup)
    is_valid: bool           # True only when at_pd_array OR at_sweep


# ── ConfluenceEngine ───────────────────────────────────────────────────────────

class ConfluenceEngine:
    """
    Detects Universal SMT divergence between two correlated instruments.

    Bullish SMT : Asset A makes a Lower Low, Asset B makes a Higher Low.
                  Big players are NOT confirming the sell-side sweep → reversal up.
    Bearish SMT : Asset A makes a Higher High, Asset B fails (Lower High).
                  Big players are NOT confirming the buy-side sweep → reversal down.

    Args:
        window : Number of recent candles to compare. Default 5. Must be ≥ 2.
    """

    def __init__(self, window: int = 5) -> None:
        self.window = max(window, 2)

    # ── Alignment ─────────────────────────────────────────────────────────────

    @staticmethod
    def _align(df_a: pd.DataFrame, df_b: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Inner join on index — compare only bars that exist on both assets."""
        try:
            shared = df_a.index.intersection(df_b.index)
            return df_a.loc[shared], df_b.loc[shared]
        except Exception:
            # If index types mismatch, fall back to position-aligned tail
            n = min(len(df_a), len(df_b))
            return df_a.iloc[-n:], df_b.iloc[-n:]

    # ── Context Validation ─────────────────────────────────────────────────────

    @staticmethod
    def _at_pd_array(price: float, pd_arrays: list) -> bool:
        """True if price is inside any active PD Array's range."""
        for arr in pd_arrays:
            if hasattr(arr, "is_mitigated") and arr.is_mitigated:
                continue
            if hasattr(arr, "contains") and arr.contains(price):
                return True
        return False

    @staticmethod
    def _at_sweep(
        price: float,
        direction: str,
        df: pd.DataFrame,
        swing_levels: list[float],
    ) -> bool:
        """
        True if the most recent bar's wick took out a swing level while
        the body closed back — the classic stop hunt / Turtle Soup signature.
        """
        if not swing_levels or df.empty:
            return False
        last = df.iloc[-1]
        for lvl in swing_levels:
            if direction == "BEARISH":
                if float(last["high"]) > lvl > float(last["close"]):
                    return True
            else:
                if float(last["low"]) < lvl < float(last["close"]):
                    return True
        return False

    # ── Primary Interface ──────────────────────────────────────────────────────

    def check_smt(
        self,
        df_a: pd.DataFrame,
        df_b: pd.DataFrame,
        pd_arrays: Optional[list] = None,
        swing_levels: Optional[list[float]] = None,
    ) -> Optional[SMTDivergence]:
        """
        Check for SMT Divergence in the last `window` candles.

        Args:
            df_a         : Primary asset OHLCV (e.g., NQ, EURUSD).
            df_b         : Correlated asset OHLCV (e.g., ES, DXY).
            pd_arrays    : Active PDArray list for context validation.
            swing_levels : Recent swing prices for sweep detection.

        Returns:
            SMTDivergence if divergence found, None otherwise.
            Note: is_valid may still be False if context validation fails.
        """
        pd_arrays    = pd_arrays    or []
        swing_levels = swing_levels or []

        df_a = df_a.copy(); df_a.columns = [c.lower() for c in df_a.columns]
        df_b = df_b.copy(); df_b.columns = [c.lower() for c in df_b.columns]

        df_a, df_b = self._align(df_a, df_b)
        if len(df_a) < 2:
            return None

        # Restrict to the comparison window
        w_a = df_a.iloc[-self.window:]
        w_b = df_b.iloc[-self.window:]

        a_high_now  = float(w_a["high"].max())
        a_high_prev = float(w_a["high"].iloc[:-1].max())
        a_low_now   = float(w_a["low"].min())
        a_low_prev  = float(w_a["low"].iloc[:-1].min())

        b_high_now  = float(w_b["high"].max())
        b_high_prev = float(w_b["high"].iloc[:-1].max())
        b_low_now   = float(w_b["low"].min())
        b_low_prev  = float(w_b["low"].iloc[:-1].min())

        # ── Bearish SMT: A Higher High, B fails (Lower High) ──────────────────
        if a_high_now > a_high_prev and b_high_now <= b_high_prev:
            at_arr   = self._at_pd_array(a_high_now, pd_arrays)
            at_sweep = self._at_sweep(a_high_now, "BEARISH", w_a, swing_levels)
            return SMTDivergence(
                direction="BEARISH",
                asset_a_extreme=round(a_high_now, 4),
                asset_b_extreme=round(b_high_now, 4),
                bar_index=len(df_a) - 1,
                at_pd_array=at_arr,
                at_sweep=at_sweep,
                is_valid=at_arr or at_sweep,
            )

        # ── Bullish SMT: A Lower Low, B holds (Higher Low) ────────────────────
        if a_low_now < a_low_prev and b_low_now >= b_low_prev:
            at_arr   = self._at_pd_array(a_low_now, pd_arrays)
            at_sweep = self._at_sweep(a_low_now, "BULLISH", w_a, swing_levels)
            return SMTDivergence(
                direction="BULLISH",
                asset_a_extreme=round(a_low_now, 4),
                asset_b_extreme=round(b_low_now, 4),
                bar_index=len(df_a) - 1,
                at_pd_array=at_arr,
                at_sweep=at_sweep,
                is_valid=at_arr or at_sweep,
            )

        return None

    def check_smt_series(
        self,
        df_a: pd.DataFrame,
        df_b: pd.DataFrame,
        pd_arrays: Optional[list] = None,
        swing_levels: Optional[list[float]] = None,
    ) -> list[SMTDivergence]:
        """
        Scan all windows of `df_a` / `df_b` for historical SMT divergences.
        Useful for backtesting annotation.
        """
        df_a = df_a.copy(); df_a.columns = [c.lower() for c in df_a.columns]
        df_b = df_b.copy(); df_b.columns = [c.lower() for c in df_b.columns]
        df_a, df_b = self._align(df_a, df_b)

        results: list[SMTDivergence] = []
        for end in range(self.window, len(df_a) + 1):
            smt = self.check_smt(
                df_a.iloc[:end], df_b.iloc[:end], pd_arrays, swing_levels
            )
            if smt:
                results.append(smt)
        return results


# ── Smoke test ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import numpy as np

    rng = np.random.default_rng(7)

    # ── Synthetic intraday bars (5-min, same timestamps on both assets) ────────
    n     = 30
    dates = pd.date_range("2026-01-05 09:30", periods=n, freq="5min",
                          tz="America/New_York")

    # Asset A (NQ-like): makes a clear Higher High on last 2 bars
    a_closes = 18_000 + np.cumsum(rng.normal(0, 10, n))
    a_closes[-1] = 18_250   # force a new high
    a_closes[-2] = 18_200
    df_nq = pd.DataFrame({
        "open":  a_closes - rng.uniform(2, 8, n),
        "high":  np.maximum(a_closes + rng.uniform(5, 15, n), a_closes),
        "low":   a_closes - rng.uniform(5, 15, n),
        "close": a_closes,
    }, index=dates)
    df_nq.at[dates[-1], "high"] = 18_260     # NQ new high
    df_nq.at[dates[-2], "high"] = 18_210

    # Asset B (ES-like): fails to make a new high → SMT Bearish divergence
    b_closes = 4_500 + np.cumsum(rng.normal(0, 2, n))
    df_es = pd.DataFrame({
        "open":  b_closes - rng.uniform(0.5, 2, n),
        "high":  b_closes + rng.uniform(1, 4, n),
        "low":   b_closes - rng.uniform(1, 4, n),
        "close": b_closes,
    }, index=dates)
    df_es.at[dates[-1], "high"] = float(df_es["high"].iloc[-3]) - 5  # ES fails (lower high)

    # Add a swing level for sweep validation
    swing_highs = [18_230.0]   # NQ's previous high that was swept

    engine = ConfluenceEngine(window=5)
    smt    = engine.check_smt(df_nq, df_es, swing_levels=swing_highs)

    print(f"\n{'='*62}")
    print(f"  ConfluenceEngine — SMT Divergence Audit")
    print(f"{'='*62}")

    if smt:
        print(f"  SMT detected:        {smt.direction}")
        print(f"  Asset A extreme:     {smt.asset_a_extreme:.2f}  (NQ new high)")
        print(f"  Asset B extreme:     {smt.asset_b_extreme:.2f}  (ES failed high)")
        print(f"  At PD Array:         {smt.at_pd_array}")
        print(f"  At Sweep:            {smt.at_sweep}")
        print(f"  Is valid signal:     {smt.is_valid}")
    else:
        print(f"  No SMT divergence detected in the last 5 bars.")

    # ── Test Bullish SMT ───────────────────────────────────────────────────────
    df_nq2 = df_nq.copy()
    df_es2 = df_es.copy()
    df_nq2.at[dates[-1], "low"]   = 17_800   # NQ makes Lower Low
    df_nq2.at[dates[-1], "close"] = 17_820
    df_es2.at[dates[-1], "low"]   = float(df_es2["low"].iloc[-3]) + 5   # ES holds Higher Low
    swing_lows = [17_820.0]

    smt2 = engine.check_smt(df_nq2, df_es2, swing_levels=swing_lows)
    print()
    if smt2:
        print(f"  Bullish SMT:         {smt2.direction}")
        print(f"  NQ Low:              {smt2.asset_a_extreme:.2f}")
        print(f"  ES Low:              {smt2.asset_b_extreme:.2f}")
        print(f"  At Sweep:            {smt2.at_sweep}")
        print(f"  Valid:               {smt2.is_valid}")

    print(f"\n  ✓ ConfluenceEngine audit complete.\n")
