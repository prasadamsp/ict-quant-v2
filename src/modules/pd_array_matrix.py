"""
pd_array_matrix.py — ICT PD Array Matrix Scanner for the Universal ICT-IPDA Framework V2.0.

Identifies and ranks institutional reference points (PD Arrays):
  Imbalance magnets  : BPR (highest priority), FVG, Volume Imbalance
  Institutional blocks: Breaker Block, Order Block, Propulsion Block, Rejection Block
  50% rules          : CE for gaps/wicks, MT for blocks

Validation rule: an Order Block is only valid when followed by an FVG (imbalance).
Mitigation rule : a PD Array is inactive once price trades through its 50% level.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd


# ── Priority constants (lower = higher priority) ───────────────────────────────

PRIORITY: dict[str, int] = {
    "BPR": 1,
    "FVG": 2,
    "BB":  3,   # Breaker Block
    "OB":  4,   # Order Block
    "PB":  5,   # Propulsion Block
    "VI":  6,   # Volume Imbalance
    "RB":  7,   # Rejection Block
}


# ── Data Structures ────────────────────────────────────────────────────────────

@dataclass
class PDArray:
    """A single institutional reference point."""
    kind: str           # e.g. "FVG_BULL", "OB_BEAR", "BPR", "BB_BULL"
    top: float
    bottom: float
    midpoint: float     # CE (gaps/wicks) or MT (blocks) — the 50% level
    bullish: bool       # True = acts as support / buy-side array
    bar_index: int      # origin bar index in the scanned window
    is_mitigated: bool = False
    priority: int = 9

    @property
    def size(self) -> float:
        return round(self.top - self.bottom, 4)

    def contains(self, price: float) -> bool:
        return self.bottom <= price <= self.top

    def to_dict(self) -> dict:
        return {
            "type":         self.kind,
            "top":          self.top,
            "bottom":       self.bottom,
            "midpoint":     self.midpoint,
            "level":        self.midpoint,   # alias for spec compatibility
            "bullish":      self.bullish,
            "bar_index":    self.bar_index,
            "is_mitigated": self.is_mitigated,
            "priority":     self.priority,
        }


# ── PDArrayScanner ─────────────────────────────────────────────────────────────

class PDArrayScanner:
    """
    Scans a price DataFrame for all active ICT PD Arrays.

    Args:
        lookback: Rolling window — only the most recent N bars are scanned.
        swing_n : Number of bars on each side for swing high/low detection.
    """

    def __init__(self, lookback: int = 100, swing_n: int = 3) -> None:
        self.lookback = lookback
        self.swing_n  = swing_n

    # ── Helpers ────────────────────────────────────────────────────────────────

    @staticmethod
    def _mid(top: float, bottom: float) -> float:
        return round((top + bottom) / 2, 4)

    def _mitigated(
        self, arr: PDArray, df: pd.DataFrame, after_idx: int
    ) -> bool:
        """True if price traded through the array's 50% level after formation."""
        sub = df.iloc[after_idx:]
        if sub.empty:
            return False
        if arr.bullish:
            return bool((sub["low"] <= arr.midpoint).any())
        return bool((sub["high"] >= arr.midpoint).any())

    # ── FVG ────────────────────────────────────────────────────────────────────

    def _scan_fvgs(self, df: pd.DataFrame) -> list[PDArray]:
        arrays: list[PDArray] = []
        for i in range(1, len(df) - 1):
            c0_high = float(df.iloc[i - 1]["high"])
            c0_low  = float(df.iloc[i - 1]["low"])
            c2_high = float(df.iloc[i + 1]["high"])
            c2_low  = float(df.iloc[i + 1]["low"])

            # Bullish FVG: gap between candle-0 high and candle-2 low
            if c0_high < c2_low:
                top, bottom = round(c2_low, 4), round(c0_high, 4)
                arr = PDArray("FVG_BULL", top, bottom, self._mid(top, bottom),
                              True, i, priority=PRIORITY["FVG"])
                arr.is_mitigated = self._mitigated(arr, df, i + 2)
                arrays.append(arr)

            # Bearish FVG: gap between candle-0 low and candle-2 high
            if c0_low > c2_high:
                top, bottom = round(c0_low, 4), round(c2_high, 4)
                arr = PDArray("FVG_BEAR", top, bottom, self._mid(top, bottom),
                              False, i, priority=PRIORITY["FVG"])
                arr.is_mitigated = self._mitigated(arr, df, i + 2)
                arrays.append(arr)

        return arrays

    # ── BPR ────────────────────────────────────────────────────────────────────

    def _scan_bprs(self, fvgs: list[PDArray]) -> list[PDArray]:
        """Overlapping Bullish + Bearish FVG = Balanced Price Range (highest priority)."""
        bull = [f for f in fvgs if f.kind == "FVG_BULL" and not f.is_mitigated]
        bear = [f for f in fvgs if f.kind == "FVG_BEAR" and not f.is_mitigated]
        bprs: list[PDArray] = []
        for bf in bull:
            for nf in bear:
                ov_top    = min(bf.top, nf.top)
                ov_bottom = max(bf.bottom, nf.bottom)
                if ov_bottom < ov_top:
                    bprs.append(PDArray(
                        kind="BPR", top=ov_top, bottom=ov_bottom,
                        midpoint=self._mid(ov_top, ov_bottom),
                        bullish=True,
                        bar_index=max(bf.bar_index, nf.bar_index),
                        priority=PRIORITY["BPR"],
                    ))
        return bprs

    # ── Volume Imbalance ───────────────────────────────────────────────────────

    def _scan_vis(self, df: pd.DataFrame) -> list[PDArray]:
        """Body-to-body gap, ignoring wicks."""
        arrays: list[PDArray] = []
        for i in range(1, len(df) - 1):
            c0_close = float(df.iloc[i - 1]["close"])
            c0_open  = float(df.iloc[i - 1]["open"])
            c2_close = float(df.iloc[i + 1]["close"])
            c2_open  = float(df.iloc[i + 1]["open"])

            if c0_close < c2_open:                    # Bullish VI
                top, bottom = round(c2_open, 4), round(c0_close, 4)
                if top > bottom:
                    arrays.append(PDArray("VI_BULL", top, bottom,
                                          self._mid(top, bottom), True, i,
                                          priority=PRIORITY["VI"]))

            if c0_open > c2_close:                    # Bearish VI
                top, bottom = round(c0_open, 4), round(c2_close, 4)
                if top > bottom:
                    arrays.append(PDArray("VI_BEAR", top, bottom,
                                          self._mid(top, bottom), False, i,
                                          priority=PRIORITY["VI"]))

        return arrays

    # ── Order Block ────────────────────────────────────────────────────────────

    def _scan_obs(self, df: pd.DataFrame, fvgs: list[PDArray]) -> list[PDArray]:
        """
        OB = last opposing candle before an impulsive move that creates an FVG.
        Validity enforced: OB is only registered when an FVG exists after it.
        """
        arrays: list[PDArray] = []
        bull_fvg_bars = {f.bar_index for f in fvgs if f.kind == "FVG_BULL"}
        bear_fvg_bars = {f.bar_index for f in fvgs if f.kind == "FVG_BEAR"}

        for fvg_bar in bull_fvg_bars:
            # Scan backward from the expansion candle for the last bearish bar
            for j in range(fvg_bar - 1, max(-1, fvg_bar - 6), -1):
                c = df.iloc[j]
                if float(c["close"]) < float(c["open"]):   # bearish
                    top, bottom = round(float(c["high"]), 4), round(float(c["low"]), 4)
                    arr = PDArray("OB_BULL", top, bottom, self._mid(top, bottom),
                                  True, j, priority=PRIORITY["OB"])
                    arr.is_mitigated = self._mitigated(arr, df, j + 1)
                    arrays.append(arr)
                    break

        for fvg_bar in bear_fvg_bars:
            for j in range(fvg_bar - 1, max(-1, fvg_bar - 6), -1):
                c = df.iloc[j]
                if float(c["close"]) > float(c["open"]):   # bullish
                    top, bottom = round(float(c["high"]), 4), round(float(c["low"]), 4)
                    arr = PDArray("OB_BEAR", top, bottom, self._mid(top, bottom),
                                  False, j, priority=PRIORITY["OB"])
                    arr.is_mitigated = self._mitigated(arr, df, j + 1)
                    arrays.append(arr)
                    break

        return arrays

    # ── Rejection Block ────────────────────────────────────────────────────────

    def _scan_rejection_blocks(self, df: pd.DataFrame) -> list[PDArray]:
        """Candle with a wick > 2× body at a local swing extreme."""
        arrays: list[PDArray] = []
        n = self.swing_n
        for i in range(n, len(df) - n):
            c       = df.iloc[i]
            open_   = float(c["open"])
            close   = float(c["close"])
            high    = float(c["high"])
            low     = float(c["low"])
            body    = abs(close - open_) or (high - low) * 0.01
            upper   = high - max(open_, close)
            lower   = min(open_, close) - low

            is_swing_high = all(high >= float(df.iloc[i - k]["high"]) and
                                high >= float(df.iloc[i + k]["high"]) for k in range(1, n + 1))
            is_swing_low  = all(low  <= float(df.iloc[i - k]["low"])  and
                                low  <= float(df.iloc[i + k]["low"])  for k in range(1, n + 1))

            if upper > 2 * body and is_swing_high:
                top, bottom = round(high, 4), round(max(open_, close), 4)
                arrays.append(PDArray("RB_BEAR", top, bottom, self._mid(top, bottom),
                                      False, i, priority=PRIORITY["RB"]))

            if lower > 2 * body and is_swing_low:
                top, bottom = round(min(open_, close), 4), round(low, 4)
                arrays.append(PDArray("RB_BULL", top, bottom, self._mid(top, bottom),
                                      True, i, priority=PRIORITY["RB"]))

        return arrays

    # ── Breaker Block ──────────────────────────────────────────────────────────

    def _scan_breakers(self, df: pd.DataFrame, obs: list[PDArray]) -> list[PDArray]:
        """
        Breaker = a failed OB.
        Bullish OB violated (close < OB.low) + subsequent MSS up  → Bearish Breaker.
        Bearish OB violated (close > OB.high) + subsequent MSS down → Bullish Breaker.
        """
        arrays: list[PDArray] = []
        for ob in obs:
            sub = df.iloc[ob.bar_index + 1:]
            if sub.empty:
                continue

            if ob.kind == "OB_BULL":
                violated = sub[sub["close"] < ob.bottom]
                if violated.empty:
                    continue
                viol_pos = violated.index[0]
                after = df.iloc[viol_pos + 1:]
                if not after.empty and (after["close"] > ob.top).any():
                    arrays.append(PDArray(
                        "BB_BEAR", ob.top, ob.bottom, ob.midpoint,
                        False, viol_pos, priority=PRIORITY["BB"]
                    ))

            elif ob.kind == "OB_BEAR":
                violated = sub[sub["close"] > ob.top]
                if violated.empty:
                    continue
                viol_pos = violated.index[0]
                after = df.iloc[viol_pos + 1:]
                if not after.empty and (after["close"] < ob.bottom).any():
                    arrays.append(PDArray(
                        "BB_BULL", ob.top, ob.bottom, ob.midpoint,
                        True, viol_pos, priority=PRIORITY["BB"]
                    ))

        return arrays

    # ── Propulsion Block ───────────────────────────────────────────────────────

    def _scan_propulsion_blocks(
        self, df: pd.DataFrame, obs: list[PDArray], fvgs: list[PDArray]
    ) -> list[PDArray]:
        """
        Propulsion Block = price retests a previous OB then expands with a new FVG
        in the same direction.
        """
        arrays: list[PDArray] = []
        for ob in obs:
            sub = df.iloc[ob.bar_index + 1:]
            if len(sub) < 3:
                continue

            if ob.kind == "OB_BULL":
                retest = sub[(sub["low"] <= ob.top) & (sub["low"] >= ob.bottom)]
            else:
                retest = sub[(sub["high"] >= ob.bottom) & (sub["high"] <= ob.top)]

            if retest.empty:
                continue

            r_pos = retest.index[0]
            target_kind = "FVG_BULL" if ob.kind == "OB_BULL" else "FVG_BEAR"
            new_fvgs = [f for f in fvgs if f.kind == target_kind and f.bar_index > r_pos]

            if new_fvgs:
                kind = "PB_BULL" if ob.kind == "OB_BULL" else "PB_BEAR"
                arrays.append(PDArray(
                    kind, ob.top, ob.bottom, ob.midpoint,
                    ob.bullish, r_pos, priority=PRIORITY["PB"]
                ))

        return arrays

    # ── Primary Interface ──────────────────────────────────────────────────────

    def scan(self, df: pd.DataFrame) -> list[PDArray]:
        """
        Scan the DataFrame and return all PD Arrays ranked by priority.

        Args:
            df: OHLCV DataFrame with columns [open, high, low, close].
                Uses the last `lookback` bars.

        Returns:
            All PDArray objects sorted by priority (1=BPR) then recency.
        """
        df = df.copy()
        df.columns = [c.lower() for c in df.columns]
        window = df.iloc[-self.lookback:].reset_index(drop=True)

        fvgs     = self._scan_fvgs(window)
        bprs     = self._scan_bprs(fvgs)
        vis      = self._scan_vis(window)
        obs      = self._scan_obs(window, fvgs)
        breakers = self._scan_breakers(window, obs)
        props    = self._scan_propulsion_blocks(window, obs, fvgs)
        rbs      = self._scan_rejection_blocks(window)

        all_arrays = bprs + fvgs + vis + obs + breakers + props + rbs
        all_arrays.sort(key=lambda a: (a.priority, -a.bar_index))
        return all_arrays

    def get_active(self, df: pd.DataFrame) -> list[PDArray]:
        """Return only unmitigated arrays."""
        return [a for a in self.scan(df) if not a.is_mitigated]


# ── Smoke test ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import numpy as np

    rng = np.random.default_rng(42)
    n   = 150
    closes = 18_000 + np.cumsum(rng.normal(0, 50, n))
    df = pd.DataFrame({
        "open":  closes - rng.uniform(5, 15, n),
        "high":  closes + rng.uniform(20, 60, n),
        "low":   closes - rng.uniform(20, 60, n),
        "close": closes,
    })

    scanner = PDArrayScanner(lookback=100)
    arrays  = scanner.scan(df)
    active  = [a for a in arrays if not a.is_mitigated]

    kind_counts: dict[str, int] = {}
    for a in arrays:
        kind_counts[a.kind] = kind_counts.get(a.kind, 0) + 1

    print(f"\n{'='*62}")
    print(f"  PD Array Matrix — Audit")
    print(f"{'='*62}")
    print(f"  Total arrays found:   {len(arrays)}")
    print(f"  Active (unmitigated): {len(active)}")
    print()
    for kind, count in sorted(kind_counts.items()):
        print(f"  {kind:<14} {count:>3}")
    print()
    print("  Top 5 active arrays (by priority):")
    for a in active[:5]:
        print(f"    [{a.priority}] {a.kind:<12} "
              f"T={a.top:>10.2f}  B={a.bottom:>10.2f}  MID={a.midpoint:>10.2f}")

    print(f"\n  ✓ PDArrayScanner audit complete.\n")
