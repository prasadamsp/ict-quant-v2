"""
market_structure.py — ICT Market Structure Engine for the Universal ICT-IPDA Framework V2.0.

Detects swing points, Market Structure Shifts (MSS), and enforces the Displacement
Filter: an MSS is only valid when the breaking candle's body exceeds 1.5× ATR(14).

No displacement = no signal. The filter eliminates "lazy" retail-driven breaks
that carry no institutional force. Displacement is the institutional fingerprint.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd


# ── Data Structures ────────────────────────────────────────────────────────────

@dataclass
class SwingPoint:
    kind: str        # "SH" (Swing High) | "SL" (Swing Low)
    price: float
    bar_index: int
    is_broken: bool = False


@dataclass
class MSSEvent:
    direction: str             # "BULLISH" | "BEARISH"
    broken_swing: SwingPoint   # the swing violated
    break_bar: int             # position of breaking candle in df
    displacement_score: float  # candle_body / ATR — the institutional force metric
    is_displaced: bool         # True = meets displacement threshold
    price: float               # close of breaking candle


# ── StructureEngine ────────────────────────────────────────────────────────────

class StructureEngine:
    """
    Detects institutional-grade Market Structure Shifts.

    Args:
        atr_period        : ATR lookback period. Default 14.
        displacement_mult : Minimum body/ATR ratio for a valid MSS. Default 1.5.
        swing_n           : Bars each side for pivot detection. Default 1 (3-candle).
    """

    def __init__(
        self,
        atr_period: int = 14,
        displacement_mult: float = 1.5,
        swing_n: int = 1,
    ) -> None:
        self.atr_period        = atr_period
        self.displacement_mult = displacement_mult
        self.swing_n           = swing_n

    # ── ATR (Wilder's RMA) ─────────────────────────────────────────────────────

    def _calc_atr(self, df: pd.DataFrame) -> pd.Series:
        h      = df["high"]
        l      = df["low"]
        c_prev = df["close"].shift(1)
        tr = pd.concat(
            [h - l, (h - c_prev).abs(), (l - c_prev).abs()], axis=1
        ).max(axis=1)
        return tr.ewm(alpha=1.0 / self.atr_period, adjust=False).mean()

    # ── Swing Detection ────────────────────────────────────────────────────────

    def _detect_swings(self, df: pd.DataFrame) -> list[SwingPoint]:
        """
        N-candle pivot detection.
        Swing High: bar i.high > all N bars on each side.
        Swing Low : bar i.low  < all N bars on each side.
        """
        n      = self.swing_n
        swings: list[SwingPoint] = []

        for i in range(n, len(df) - n):
            h = float(df.iloc[i]["high"])
            l = float(df.iloc[i]["low"])

            if all(h > float(df.iloc[i - k]["high"]) and
                   h > float(df.iloc[i + k]["high"]) for k in range(1, n + 1)):
                swings.append(SwingPoint("SH", round(h, 4), i))

            if all(l < float(df.iloc[i - k]["low"]) and
                   l < float(df.iloc[i + k]["low"]) for k in range(1, n + 1)):
                swings.append(SwingPoint("SL", round(l, 4), i))

        return swings

    # ── MSS Detection ─────────────────────────────────────────────────────────

    def _detect_mss(
        self,
        df: pd.DataFrame,
        swings: list[SwingPoint],
        atr: pd.Series,
    ) -> list[MSSEvent]:
        """
        Scan each bar for MSS:
          Bullish MSS: candle body (close) above a prior unbroken Swing High.
          Bearish MSS: candle body (close) below a prior unbroken Swing Low.

        Displacement gate: body must be ≥ displacement_mult × ATR to be valid.
        """
        events: list[MSSEvent] = []

        for i in range(len(df)):
            bar     = df.iloc[i]
            close   = float(bar["close"])
            open_   = float(bar["open"])
            body    = abs(close - open_)
            atr_val = float(atr.iloc[i]) or 1.0
            d_score = round(body / atr_val, 3)
            displaced = d_score >= self.displacement_mult

            for sw in swings:
                if sw.bar_index >= i or sw.is_broken:
                    continue

                if sw.kind == "SH" and close > sw.price:
                    sw.is_broken = True
                    events.append(MSSEvent(
                        direction="BULLISH",
                        broken_swing=sw,
                        break_bar=i,
                        displacement_score=d_score,
                        is_displaced=displaced,
                        price=round(close, 4),
                    ))

                elif sw.kind == "SL" and close < sw.price:
                    sw.is_broken = True
                    events.append(MSSEvent(
                        direction="BEARISH",
                        broken_swing=sw,
                        break_bar=i,
                        displacement_score=d_score,
                        is_displaced=displaced,
                        price=round(close, 4),
                    ))

        return events

    # ── Primary Interface ──────────────────────────────────────────────────────

    def get_structure(self, df: pd.DataFrame) -> dict:
        """
        Analyse df and return the full market structure snapshot.

        Returns:
            mss_confirmed      : True if the most recent valid MSS passed displacement.
            mss_direction      : "BULLISH" | "BEARISH" | "NONE"
            displacement_score : Score of the latest displaced MSS (or current bar).
            current_atr        : ATR value at the last bar.
            active_swing_highs : Up to 5 most recent unbroken swing highs.
            active_swing_lows  : Up to 5 most recent unbroken swing lows.
            all_events         : Full list of MSSEvent (including undisplaced).
            latest_mss         : The most recent displaced MSSEvent, or None.
        """
        df = df.copy()
        df.columns = [c.lower() for c in df.columns]
        df = df.reset_index(drop=True)

        atr    = self._calc_atr(df)
        swings = self._detect_swings(df)
        events = self._detect_mss(df, swings, atr)

        latest_mss  = next((e for e in reversed(events) if e.is_displaced), None)
        current_atr = float(atr.iloc[-1])
        last        = df.iloc[-1]
        last_body   = abs(float(last["close"]) - float(last["open"]))
        d_score     = round(last_body / current_atr, 3) if current_atr > 0 else 0.0

        return {
            "mss_confirmed":      latest_mss is not None,
            "mss_direction":      latest_mss.direction if latest_mss else "NONE",
            "displacement_score": latest_mss.displacement_score if latest_mss else d_score,
            "current_atr":        round(current_atr, 4),
            "active_swing_highs": [s.price for s in swings
                                   if s.kind == "SH" and not s.is_broken][-5:],
            "active_swing_lows":  [s.price for s in swings
                                   if s.kind == "SL" and not s.is_broken][-5:],
            "all_events":         events,
            "latest_mss":         latest_mss,
        }


# ── Smoke test ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import numpy as np

    rng = np.random.default_rng(0)
    n   = 120

    # Build a trending series with a deliberate impulse at bar 80 (displacement)
    closes = 18_000 + np.cumsum(rng.normal(0, 15, n))
    closes[80:] -= 400                               # force a strong bearish move

    df = pd.DataFrame({
        "open":  closes - rng.uniform(3, 10, n),
        "high":  closes + rng.uniform(10, 30, n),
        "low":   closes - rng.uniform(10, 30, n),
        "close": closes,
    })
    # Make bar 80 a clear displacement candle
    df.at[80, "open"]  = df.at[79, "close"]
    df.at[80, "close"] = df.at[79, "close"] - 150
    df.at[80, "low"]   = df.at[80, "close"] - 5
    df.at[80, "high"]  = df.at[79, "close"] + 5

    engine = StructureEngine(atr_period=14, displacement_mult=1.5, swing_n=1)
    result = engine.get_structure(df)

    print(f"\n{'='*62}")
    print(f"  StructureEngine — MSS Audit")
    print(f"{'='*62}")
    print(f"  Bars analysed:        {n}")
    print(f"  MSS confirmed:        {result['mss_confirmed']}")
    print(f"  MSS direction:        {result['mss_direction']}")
    print(f"  Displacement score:   {result['displacement_score']}x ATR")
    print(f"  Current ATR:          {result['current_atr']:.2f}")
    print(f"  Active swing highs:   {result['active_swing_highs']}")
    print(f"  Active swing lows:    {result['active_swing_lows']}")
    print(f"  Total MSS events:     {len(result['all_events'])}")
    displaced = [e for e in result['all_events'] if e.is_displaced]
    print(f"  Displaced events:     {len(displaced)}")
    if result["latest_mss"]:
        m = result["latest_mss"]
        print(f"\n  Latest displaced MSS:")
        print(f"    Direction:   {m.direction}")
        print(f"    Broke swing: {m.broken_swing.kind} @ {m.broken_swing.price:.2f}")
        print(f"    Break bar:   {m.break_bar}  close={m.price:.2f}")
        print(f"    Body / ATR:  {m.displacement_score:.2f}x")

    print(f"\n  ✓ StructureEngine audit complete.\n")
