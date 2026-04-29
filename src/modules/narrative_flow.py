"""
narrative_flow.py — ICT Narrative Engine & Draw on Liquidity for the Universal ICT-IPDA Framework V2.0.

Tracks the Internal-to-External liquidity pendulum:
  ERL (External Range Liquidity) = Old Highs/Lows, PDH/PDL, Session Highs/Lows
  IRL (Internal Range Liquidity) = Unmitigated FVGs and BPRs within the dealing range

The pendulum:
  Swept ERL  → DOL shifts to nearest IRL (price hunting internal imbalances)
  Filled IRL → DOL shifts to nearest ERL (price targeting external liquidity)

Inversion FVG (iFVG): a FVG closed through by a candle body flips polarity and
acts as the opposite structural support/resistance.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

try:
    from .pd_array_matrix import PDArray, PDArrayScanner
except ImportError:
    from pd_array_matrix import PDArray, PDArrayScanner  # type: ignore[no-redef]


# ── Data Structures ────────────────────────────────────────────────────────────

@dataclass
class LiquidityLevel:
    """A single external liquidity pool."""
    kind: str           # "PDH" | "PDL" | "SESSION_H" | "SESSION_L" | "SWING_H" | "SWING_L"
    price: float
    is_swept: bool = False
    bar_index: int = -1


@dataclass
class MatrixStatus:
    """Full narrative + PD array snapshot for the current bar."""
    active_draw_on_liquidity: float   # The specific target price
    dol_side: str                      # "INTERNAL" | "EXTERNAL" | "NONE"
    dol_kind: str                      # e.g. "FVG_BULL", "PDH", "BPR"
    primary_pd_array: dict             # highest-priority unmitigated array
    inversion_levels: list[dict]       # all detected iFVG flips
    hierarchy_score: int               # 1-10 setup probability score
    all_arrays: list[PDArray]          # full ranked active array list
    erl_levels: list[LiquidityLevel]   # all external liquidity pools detected
    irl_levels: list[PDArray]          # active FVG/BPR = internal targets

    def to_dict(self) -> dict:
        """Spec-compliant output dict."""
        return {
            "active_draw_on_liquidity": self.active_draw_on_liquidity,
            "primary_pd_array": self.primary_pd_array,
            "inversion_levels": self.inversion_levels,
            "hierarchy_score":  self.hierarchy_score,
        }


# ── NarrativeEngine ────────────────────────────────────────────────────────────

class NarrativeEngine:
    """
    Determines the Draw on Liquidity and overall ICT narrative state.

    Args:
        scanner      : PDArrayScanner (shared instance). Created fresh if None.
        swing_n      : Bars each side for swing high/low detection. Default 5.
        erl_lookback : Multiplier for swing history depth. Default 20.
    """

    def __init__(
        self,
        scanner: Optional[PDArrayScanner] = None,
        swing_n: int = 5,
        erl_lookback: int = 20,
    ) -> None:
        self.scanner     = scanner or PDArrayScanner()
        self.swing_n     = swing_n
        self.erl_lookback = erl_lookback

    # ── ERL: Previous Day H/L ─────────────────────────────────────────────────

    def _get_pdh_pdl(
        self, df: pd.DataFrame, current_time: pd.Timestamp
    ) -> list[LiquidityLevel]:
        try:
            daily = df.resample("1D").agg({"high": "max", "low": "min"})
            daily = daily[daily.index.date < current_time.date()]
            if daily.empty:
                return []
            prev = daily.iloc[-1]
            return [
                LiquidityLevel("PDH", round(float(prev["high"]), 4)),
                LiquidityLevel("PDL", round(float(prev["low"]),  4)),
            ]
        except Exception:
            return []

    # ── ERL: Session Extremes ─────────────────────────────────────────────────

    def _get_session_extremes(
        self, df: pd.DataFrame, current_time: pd.Timestamp
    ) -> list[LiquidityLevel]:
        try:
            today = df[df.index.date == current_time.date()]
            if today.empty:
                return []
            return [
                LiquidityLevel("SESSION_H", round(float(today["high"].max()), 4)),
                LiquidityLevel("SESSION_L", round(float(today["low"].min()),  4)),
            ]
        except Exception:
            return []

    # ── ERL: Swing Highs/Lows ─────────────────────────────────────────────────

    def _get_swing_levels(self, df: pd.DataFrame) -> list[LiquidityLevel]:
        """Pivot highs and lows as old liquidity pools."""
        n = self.swing_n
        depth = self.erl_lookback * n * 2
        window = df.iloc[-depth:] if len(df) > depth else df
        window = window.reset_index(drop=True)
        levels: list[LiquidityLevel] = []

        for i in range(n, len(window) - n):
            h = float(window.iloc[i]["high"])
            l = float(window.iloc[i]["low"])

            if all(h >= float(window.iloc[i - k]["high"]) and
                   h >= float(window.iloc[i + k]["high"]) for k in range(1, n + 1)):
                levels.append(LiquidityLevel("SWING_H", round(h, 4), bar_index=i))

            if all(l <= float(window.iloc[i - k]["low"]) and
                   l <= float(window.iloc[i + k]["low"]) for k in range(1, n + 1)):
                levels.append(LiquidityLevel("SWING_L", round(l, 4), bar_index=i))

        return levels

    def _get_erl(
        self, df: pd.DataFrame, current_time: pd.Timestamp
    ) -> list[LiquidityLevel]:
        erl  = self._get_pdh_pdl(df, current_time)
        erl += self._get_session_extremes(df, current_time)
        erl += self._get_swing_levels(df)
        return erl

    # ── Sweep Detection ────────────────────────────────────────────────────────

    def _mark_swept(
        self, df: pd.DataFrame, erl: list[LiquidityLevel]
    ) -> list[LiquidityLevel]:
        """
        An ERL level is swept when the last bar's wick exceeds it but the
        candle body closes back on the opposite side (classic Turtle Soup / Stop Hunt).
        """
        if df.empty:
            return erl
        last = df.iloc[-1]
        last_high  = float(last["high"])
        last_low   = float(last["low"])
        last_close = float(last["close"])

        for lvl in erl:
            if lvl.kind in ("PDH", "SESSION_H", "SWING_H"):
                if last_high > lvl.price and last_close < lvl.price:
                    lvl.is_swept = True
            elif lvl.kind in ("PDL", "SESSION_L", "SWING_L"):
                if last_low < lvl.price and last_close > lvl.price:
                    lvl.is_swept = True
        return erl

    # ── IRL Detection ─────────────────────────────────────────────────────────

    @staticmethod
    def _get_irl(arrays: list[PDArray]) -> list[PDArray]:
        """Unmitigated FVGs and BPRs = internal range liquidity targets."""
        return [a for a in arrays
                if a.kind in ("FVG_BULL", "FVG_BEAR", "BPR") and not a.is_mitigated]

    # ── iFVG Detection ─────────────────────────────────────────────────────────

    @staticmethod
    def _detect_ifvg(df: pd.DataFrame, arrays: list[PDArray]) -> list[dict]:
        """
        Inversion FVG: a FVG closed through by a candle body flips polarity.
          Bearish FVG: candle closes above FVG top  → becomes iFVG_BULL (support)
          Bullish FVG: candle closes below FVG bottom → becomes iFVG_BEAR (resistance)
        """
        inversions: list[dict] = []
        for arr in arrays:
            if arr.kind not in ("FVG_BULL", "FVG_BEAR"):
                continue
            sub = df.iloc[arr.bar_index + 1:]
            if sub.empty:
                continue

            if arr.kind == "FVG_BEAR" and (sub["close"] > arr.top).any():
                inversions.append({
                    "type":     "iFVG_BULL",
                    "range":    [arr.bottom, arr.top],
                    "midpoint": arr.midpoint,
                })
            elif arr.kind == "FVG_BULL" and (sub["close"] < arr.bottom).any():
                inversions.append({
                    "type":     "iFVG_BEAR",
                    "range":    [arr.bottom, arr.top],
                    "midpoint": arr.midpoint,
                })

        return inversions

    # ── Pendulum: DOL Resolution ───────────────────────────────────────────────

    @staticmethod
    def _nearest_erl(
        price: float, erl: list[LiquidityLevel]
    ) -> tuple[float, str, str]:
        if not erl:
            return price, "NONE", "NONE"
        unswept = [e for e in erl if not e.is_swept] or erl
        nearest = min(unswept, key=lambda e: abs(e.price - price))
        return nearest.price, "EXTERNAL", nearest.kind

    def _resolve_dol(
        self,
        current_price: float,
        erl: list[LiquidityLevel],
        irl: list[PDArray],
        erl_swept: bool,
        irl_filled: bool,
    ) -> tuple[float, str, str]:
        """
        The Pendulum:
          Swept ERL  → target nearest IRL
          Filled IRL → target nearest ERL
          Default    → nearest IRL if available, else nearest ERL
        """
        if erl_swept:
            if irl:
                nearest = min(irl, key=lambda a: abs(a.midpoint - current_price))
                return nearest.midpoint, "INTERNAL", nearest.kind
            return self._nearest_erl(current_price, erl)

        if irl_filled:
            return self._nearest_erl(current_price, erl)

        if irl:
            nearest = min(irl, key=lambda a: abs(a.midpoint - current_price))
            return nearest.midpoint, "INTERNAL", nearest.kind

        return self._nearest_erl(current_price, erl)

    # ── Hierarchy Score ────────────────────────────────────────────────────────

    @staticmethod
    def _score(
        active: list[PDArray],
        inversions: list[dict],
        erl_swept: bool,
    ) -> int:
        """
        Score 1-10 based on structural confluence:
          BPR present            : +3
          Unmitigated FVG        : +2
          OB or Propulsion Block : +2
          Breaker Block          : +1
          iFVG inversion         : +1
          ERL swept (Turtle Soup): +1
        """
        score = 0
        kinds = {a.kind for a in active}
        if "BPR" in kinds:                                  score += 3
        if any(k.startswith("FVG") for k in kinds):         score += 2
        if any(k.startswith("OB") or k.startswith("PB")
               for k in kinds):                             score += 2
        if any(k.startswith("BB") for k in kinds):          score += 1
        if inversions:                                       score += 1
        if erl_swept:                                        score += 1
        return min(score, 10)

    # ── Primary Interface ──────────────────────────────────────────────────────

    def get_matrix_status(
        self,
        df: pd.DataFrame,
        current_price: float,
        current_time: pd.Timestamp,
        irl_filled: bool = False,
    ) -> MatrixStatus:
        """
        Compute the full PD Array Matrix + narrative DOL state.

        Args:
            df            : OHLCV DataFrame with DatetimeIndex (timezone-aware preferred).
            current_price : Latest price (close or last).
            current_time  : Timestamp of the current bar.
            irl_filled    : Pass True if an IRL was just mitigated this bar to
                            force the pendulum to swing back to ERL.

        Returns:
            MatrixStatus — full snapshot including DOL target, primary array,
            iFVG inversions, and hierarchy score.
        """
        df = df.copy()
        df.columns = [c.lower() for c in df.columns]

        # Scan and filter
        arrays = self.scanner.scan(df)
        active = [a for a in arrays if not a.is_mitigated]

        # Liquidity pools
        erl       = self._get_erl(df, current_time)
        erl       = self._mark_swept(df, erl)
        irl       = self._get_irl(active)
        erl_swept = any(e.is_swept for e in erl)

        # DOL pendulum
        dol_price, dol_side, dol_kind = self._resolve_dol(
            current_price, erl, irl, erl_swept, irl_filled
        )

        # iFVG inversions
        inversions = self._detect_ifvg(df, arrays)

        # Hierarchy score
        score = self._score(active, inversions, erl_swept)

        # Primary = highest priority, unmitigated
        primary = active[0].to_dict() if active else {
            "type": "NONE", "level": current_price, "is_mitigated": False
        }

        return MatrixStatus(
            active_draw_on_liquidity=round(dol_price, 4),
            dol_side=dol_side,
            dol_kind=dol_kind,
            primary_pd_array=primary,
            inversion_levels=inversions,
            hierarchy_score=score,
            all_arrays=active,
            erl_levels=erl,
            irl_levels=irl,
        )


# ── Smoke test ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import numpy as np

    rng = np.random.default_rng(42)
    n   = 200
    dates  = pd.date_range("2026-01-02 09:30", periods=n, freq="5min",
                           tz="America/New_York")
    closes = 18_000 + np.cumsum(rng.normal(0, 10, n))
    df = pd.DataFrame({
        "open":  closes - rng.uniform(2, 8, n),
        "high":  closes + rng.uniform(5, 20, n),
        "low":   closes - rng.uniform(5, 20, n),
        "close": closes,
    }, index=dates)

    engine        = NarrativeEngine()
    current_price = float(df["close"].iloc[-1])
    current_time  = dates[-1]

    status = engine.get_matrix_status(df, current_price, current_time)

    print(f"\n{'='*65}")
    print(f"  NarrativeEngine — Matrix Status Audit")
    print(f"{'='*65}")
    print(f"  Current price:        {current_price:.2f}")
    print(f"  Draw on Liquidity:    {status.active_draw_on_liquidity:.2f}"
          f"  ({status.dol_side} / {status.dol_kind})")
    print(f"  Primary PD Array:     {status.primary_pd_array.get('type', 'NONE')}"
          f"  @  {status.primary_pd_array.get('level', 0):.2f}")
    print(f"  Hierarchy Score:      {status.hierarchy_score}/10")
    print(f"  iFVG inversions:      {len(status.inversion_levels)}")
    print(f"  Active arrays:        {len(status.all_arrays)}")
    print(f"  ERL levels:           {len(status.erl_levels)}")
    print(f"  IRL (FVG/BPR):        {len(status.irl_levels)}")
    print()

    print("  Spec-compliant to_dict():")
    for k, v in status.to_dict().items():
        if k != "inversion_levels":
            print(f"    {k}: {v}")
    print(f"    inversion_levels: [{len(status.inversion_levels)} items]")

    if status.inversion_levels:
        print("\n  iFVG detail (first 3):")
        for iv in status.inversion_levels[:3]:
            print(f"    {iv['type']}  {iv['range'][0]:.2f} – {iv['range'][1]:.2f}")

    if status.erl_levels:
        print("\n  ERL levels (first 5):")
        for e in status.erl_levels[:5]:
            swept = " ← SWEPT" if e.is_swept else ""
            print(f"    {e.kind:<12} {e.price:.2f}{swept}")

    print(f"\n  ✓ NarrativeEngine audit complete.\n")
