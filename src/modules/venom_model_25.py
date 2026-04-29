"""
venom_model_25.py — The Venom 2025 Model for the Universal ICT-IPDA Framework V2.0.

Implements the 2025 index-trading execution sequence targeting the NYSE open trap:
  1. Calculate the Initial Balance Range (IBR) from 08:00–09:30 EST.
  2. After the 09:30 NYSE open, wait for a Judas Swing that sweeps the IBR.
  3. Identify the BPR or iFVG entry zone in the aggressive reversal.
  4. Project Take Profit at -2.0, -2.5, and -4.0 Standard Deviations of the
     manipulation leg (the Judas Swing range).

Fail-safe: If MSS displacement < 1.5× ATR, SignatureStatus.mss_confirmed = False
and the trade is vetoed regardless of price action. No displacement = no venom.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import time
from typing import Optional

import pandas as pd

try:
    from .market_structure import StructureEngine, MSSEvent
    from .confluence_engine import ConfluenceEngine, SMTDivergence
    from .pd_array_matrix import PDArrayScanner, PDArray
except ImportError:
    from market_structure import StructureEngine, MSSEvent        # type: ignore
    from confluence_engine import ConfluenceEngine, SMTDivergence # type: ignore
    from pd_array_matrix import PDArrayScanner, PDArray           # type: ignore


# ── Data Structures ────────────────────────────────────────────────────────────

@dataclass
class VenomSetup:
    """Execution context for a single Venom strike."""
    direction: str            # "BULLISH" | "BEARISH"
    ibr_high: float
    ibr_low: float
    sweep_extreme: float      # IBR level that was violated (the Judas tip)
    sweep_bar: int            # bar index in post_open slice
    entry_type: str           # "BPR" | "iFVG" | "OB" | "NONE"
    entry_top: float
    entry_bottom: float
    entry_price: float        # midpoint of entry zone
    sl_price: float           # 1 tick beyond sweep extreme
    tp1: float                # -2.0 SD
    tp2: float                # -2.5 SD
    tp3: float                # -4.0 SD
    manipulation_range: float # |sweep_extreme − ibr_anchor|


@dataclass
class SignatureStatus:
    """Full Venom 2025 execution signal output."""
    mss_confirmed: bool
    displacement_score: float  # actual body / ATR of the breaking candle
    smt_divergence: bool       # True when SMT was confirmed AND valid
    entry_type: str            # "BPR" | "iFVG" | "OB" | "NONE"
    tp_targets: dict           # {"tp1_sd2", "tp2_sd2.5", "tp3_sd4"}
    direction: str             # "BULLISH" | "BEARISH" | "NONE"
    venom_setup: Optional[VenomSetup]
    smt_detail: Optional[SMTDivergence]

    def to_dict(self) -> dict:
        """Spec-compliant flat output."""
        return {
            "mss_confirmed":      self.mss_confirmed,
            "displacement_score": self.displacement_score,
            "smt_divergence":     self.smt_divergence,
            "entry_type":         self.entry_type,
            "tp_targets":         self.tp_targets,
        }


# ── VenomModel25 ───────────────────────────────────────────────────────────────

class VenomModel25:
    """
    Venom 2025 — ICT's index-trading model targeting the NYSE open trap.

    Args:
        tick_size  : Minimum price increment (SL buffer). Default 0.25 (NQ).
        atr_period : ATR period for displacement gate. Default 14.
        disp_mult  : Displacement threshold (body / ATR). Default 1.5.
        smt_window : Candle window for SMT divergence check. Default 5.
    """

    IBR_START = time(8,  0)    # Initial Balance opens
    IBR_END   = time(9, 30)    # NYSE Open — Judas Swing begins

    def __init__(
        self,
        tick_size: float  = 0.25,
        atr_period: int   = 14,
        disp_mult: float  = 1.5,
        smt_window: int   = 5,
    ) -> None:
        self.tick_size     = tick_size
        self.structure_eng = StructureEngine(atr_period, disp_mult)
        self.confluence    = ConfluenceEngine(smt_window)
        self.scanner       = PDArrayScanner(lookback=80)

    # ── IBR Calculation ────────────────────────────────────────────────────────

    def _calc_ibr(
        self, df: pd.DataFrame, current_date: pd.Timestamp
    ) -> tuple[Optional[float], Optional[float]]:
        """
        Isolate the Initial Balance Range (08:00–09:30 EST) for the current date.
        Returns (ibr_high, ibr_low) or (None, None) if no IBR data exists.
        """
        try:
            mask = (
                (df.index.date == current_date.date()) &
                (df.index.time >= self.IBR_START) &
                (df.index.time <  self.IBR_END)
            )
            ibr = df[mask]
            if ibr.empty:
                return None, None
            return round(float(ibr["high"].max()), 4), round(float(ibr["low"].min()), 4)
        except Exception:
            return None, None

    # ── Judas Swing / IBR Sweep ────────────────────────────────────────────────

    def _detect_ibr_sweep(
        self,
        df_post_open: pd.DataFrame,
        ibr_high: float,
        ibr_low: float,
    ) -> tuple[str, float, int]:
        """
        Scan post-09:30 bars for the first bar that sweeps either IBR extreme.

        A bearish sweep (Judas Swing up) = wick above ibr_high.
        A bullish sweep (Judas Swing down) = wick below ibr_low.

        Returns (direction, sweep_extreme, bar_index).
        """
        for i, (_, bar) in enumerate(df_post_open.iterrows()):
            high = float(bar["high"])
            low  = float(bar["low"])

            bull_dev = ibr_low - low    # positive if swept low
            bear_dev = high - ibr_high  # positive if swept high

            if bear_dev > 0 and bull_dev > 0:
                # Both extremes hit in one bar — take the larger violation
                return ("BEARISH", round(high, 4), i) if bear_dev >= bull_dev \
                    else ("BULLISH", round(low, 4), i)

            if bear_dev > 0:
                return "BEARISH", round(high, 4), i
            if bull_dev > 0:
                return "BULLISH", round(low, 4), i

        return "NONE", 0.0, -1

    # ── Entry Zone Selection ───────────────────────────────────────────────────

    def _find_entry_zone(
        self,
        df_post_open: pd.DataFrame,
        direction: str,
        inversions: list[dict],
    ) -> tuple[str, float, float]:
        """
        Identify the best entry zone within the post-open reversal segment.

        Priority order: BPR > iFVG > OB.

        BPR is the overlap between:
          - An FVG formed during the sweep leg (in the sweep direction)
          - An FVG formed during the aggressive reversal (opposite direction)
        The reversal FVG must occur after the sweep FVG (temporal ordering).

        Returns (entry_type, zone_top, zone_bottom).
        """
        if df_post_open.empty:
            return "NONE", 0.0, 0.0

        arrays = self.scanner.scan(df_post_open)
        active = [a for a in arrays if not a.is_mitigated]

        # Bearish setup: swept IBR high (bull FVG during sweep, bear FVG during reversal)
        if direction == "BEARISH":
            sweep_fvgs   = [a for a in active if a.kind == "FVG_BULL"]
            reversal_fvgs = [a for a in active if a.kind == "FVG_BEAR"]
        else:
            sweep_fvgs   = [a for a in active if a.kind == "FVG_BEAR"]
            reversal_fvgs = [a for a in active if a.kind == "FVG_BULL"]

        # ── BPR: overlap between sweep FVG and reversal FVG ───────────────────
        for sf in sweep_fvgs:
            for rf in reversal_fvgs:
                if rf.bar_index <= sf.bar_index:
                    continue                          # reversal must come after sweep
                ov_top    = min(sf.top, rf.top)
                ov_bottom = max(sf.bottom, rf.bottom)
                if ov_bottom < ov_top:
                    return "BPR", round(ov_top, 4), round(ov_bottom, 4)

        # ── iFVG: secondary entry anchor ──────────────────────────────────────
        target_ifvg = "iFVG_BULL" if direction == "BEARISH" else "iFVG_BEAR"
        for iv in (inversions or []):
            if iv.get("type") == target_ifvg:
                r = iv["range"]
                return "iFVG", round(max(r), 4), round(min(r), 4)

        # ── OB: last resort ───────────────────────────────────────────────────
        target_ob = "OB_BEAR" if direction == "BEARISH" else "OB_BULL"
        for a in active:
            if a.kind == target_ob:
                return "OB", a.top, a.bottom

        return "NONE", 0.0, 0.0

    # ── Standard Deviation TP Projections ─────────────────────────────────────

    @staticmethod
    def _calc_tp_targets(
        ibr_anchor: float,
        sweep_extreme: float,
        direction: str,
    ) -> tuple[float, float, float]:
        """
        Project Take Profit levels at -2.0, -2.5, and -4.0 Standard Deviations
        of the Manipulation Leg (the Judas Swing).

        The Judas Swing is anchored at ibr_anchor (the IBR extreme opposite to
        the sweep) and terminates at sweep_extreme.
        Leg size = |sweep_extreme − ibr_anchor|.

        SD projections go beyond the sweep_extreme in the reversal direction:
          BEARISH: TP = sweep_extreme − (multiplier × leg)
          BULLISH: TP = sweep_extreme + (multiplier × leg)
        """
        leg = abs(sweep_extreme - ibr_anchor)
        if direction == "BEARISH":
            return (
                round(sweep_extreme - 2.0 * leg, 4),
                round(sweep_extreme - 2.5 * leg, 4),
                round(sweep_extreme - 4.0 * leg, 4),
            )
        return (
            round(sweep_extreme + 2.0 * leg, 4),
            round(sweep_extreme + 2.5 * leg, 4),
            round(sweep_extreme + 4.0 * leg, 4),
        )

    # ── Primary Interface ──────────────────────────────────────────────────────

    def get_signature(
        self,
        df_primary: pd.DataFrame,
        df_corr: pd.DataFrame,
        current_time: pd.Timestamp,
        pd_arrays: Optional[list] = None,
        inversions: Optional[list] = None,
        swing_levels: Optional[list[float]] = None,
    ) -> SignatureStatus:
        """
        Run the full Venom 2025 execution sequence.

        Args:
            df_primary   : Primary asset OHLCV (e.g., NQ). DatetimeIndex in EST.
            df_corr      : Correlated asset OHLCV (e.g., ES) for SMT divergence.
            current_time : Current bar timestamp (timezone-aware).
            pd_arrays    : Active PD Arrays from PDArrayScanner (Phase 3).
            inversions   : iFVG inversions from NarrativeEngine (Phase 3).
            swing_levels : Recent swing prices for SMT sweep context.

        Returns:
            SignatureStatus — execution-ready signal with all confirmation flags.
        """
        _null = SignatureStatus(
            mss_confirmed=False, displacement_score=0.0,
            smt_divergence=False, entry_type="NONE",
            tp_targets={"tp1_sd2": 0.0, "tp2_sd2.5": 0.0, "tp3_sd4": 0.0},
            direction="NONE", venom_setup=None, smt_detail=None,
        )

        df_primary = df_primary.copy()
        df_primary.columns = [c.lower() for c in df_primary.columns]
        df_corr = df_corr.copy()
        df_corr.columns = [c.lower() for c in df_corr.columns]

        # ── 1. Initial Balance Range ───────────────────────────────────────────
        ibr_high, ibr_low = self._calc_ibr(df_primary, current_time)
        if ibr_high is None:
            return _null

        # ── 2. MSS + Displacement Gate ─────────────────────────────────────────
        structure   = self.structure_eng.get_structure(df_primary)
        mss_ok      = structure["mss_confirmed"]
        d_score     = structure["displacement_score"]

        if not mss_ok:   # Fail-safe: no displacement → veto
            _null.displacement_score = d_score
            return _null

        # ── 3. IBR Sweep (Judas Swing Detection) ──────────────────────────────
        try:
            post_open = df_primary[
                (df_primary.index.date == current_time.date()) &
                (df_primary.index.time >= self.IBR_END)
            ]
        except Exception:
            return _null

        if post_open.empty:
            return _null

        direction, sweep_extreme, sweep_bar = self._detect_ibr_sweep(
            post_open, ibr_high, ibr_low
        )
        if direction == "NONE":
            return _null

        # ── 4. SMT Divergence Check (last 5 candles) ──────────────────────────
        smt = self.confluence.check_smt(
            df_primary.iloc[-self.confluence.window:],
            df_corr.iloc[-self.confluence.window:],
            pd_arrays=pd_arrays or [],
            swing_levels=swing_levels or [],
        )
        smt_ok = smt is not None and smt.is_valid

        # ── 5. Entry Zone (BPR > iFVG > OB) ──────────────────────────────────
        entry_type, entry_top, entry_bottom = self._find_entry_zone(
            post_open, direction, inversions or []
        )

        # ── 6. SD Take-Profit Projections ─────────────────────────────────────
        ibr_anchor = ibr_low if direction == "BEARISH" else ibr_high
        tp1, tp2, tp3 = self._calc_tp_targets(ibr_anchor, sweep_extreme, direction)

        # ── 7. Stop Loss and Entry Price ──────────────────────────────────────
        sl = (
            round(sweep_extreme + self.tick_size, 4) if direction == "BEARISH"
            else round(sweep_extreme - self.tick_size, 4)
        )
        entry_price = round((entry_top + entry_bottom) / 2, 4) if entry_top else 0.0
        manip_range = round(abs(sweep_extreme - ibr_anchor), 4)

        venom_setup = VenomSetup(
            direction=direction,
            ibr_high=ibr_high, ibr_low=ibr_low,
            sweep_extreme=sweep_extreme, sweep_bar=sweep_bar,
            entry_type=entry_type,
            entry_top=entry_top, entry_bottom=entry_bottom, entry_price=entry_price,
            sl_price=sl,
            tp1=tp1, tp2=tp2, tp3=tp3,
            manipulation_range=manip_range,
        )

        return SignatureStatus(
            mss_confirmed=mss_ok,
            displacement_score=d_score,
            smt_divergence=smt_ok,
            entry_type=entry_type,
            tp_targets={"tp1_sd2": tp1, "tp2_sd2.5": tp2, "tp3_sd4": tp3},
            direction=direction,
            venom_setup=venom_setup,
            smt_detail=smt,
        )


# ── Smoke test ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import numpy as np
    from zoneinfo import ZoneInfo

    EST = ZoneInfo("America/New_York")

    # ── Build synthetic 5-minute intraday session ──────────────────────────────
    # Date: 2026-01-05 | IBR: 08:00–09:30 | Bearish Venom setup
    date_str = "2026-01-05"
    ibr_times  = pd.date_range(f"{date_str} 08:00", f"{date_str} 09:25",
                                freq="5min", tz="America/New_York")
    post_times = pd.date_range(f"{date_str} 09:30", f"{date_str} 11:00",
                                freq="5min", tz="America/New_York")
    all_times  = ibr_times.append(post_times)

    rng = np.random.default_rng(99)
    n   = len(all_times)

    # IBR: stable 18000–18100 range
    closes = np.full(n, 18_050.0) + rng.normal(0, 15, n)
    highs  = closes + rng.uniform(10, 30, n)
    lows   = closes - rng.uniform(10, 30, n)
    opens  = closes - rng.uniform(3, 10, n)

    # Force IBR high/low
    highs[3]  = 18_100.0    # swing high within IBR
    lows[10]  = 17_980.0    # swing low within IBR

    # Post-open: bar 0 (09:30) = Judas Swing UP, sweeps IBR high
    ibr_n = len(ibr_times)
    highs[ibr_n + 0]  = 18_135.0   # sweep above 18100 ← Judas tip
    closes[ibr_n + 0] = 18_090.0
    opens[ibr_n + 0]  = 18_055.0

    # Bar 1 (09:35) = Displacement DOWN — large body, closes below IBR low = BEARISH MSS
    opens[ibr_n + 1]  = 18_085.0
    highs[ibr_n + 1]  = 18_092.0
    lows[ibr_n + 1]   = 17_960.0
    closes[ibr_n + 1] = 17_965.0   # body = 120 pts, ATR ≈ 25 → 4.8× ✓

    # Bar 2 (09:40): FVG-creating continuation (part of reversal)
    opens[ibr_n + 2]  = 17_965.0
    highs[ibr_n + 2]  = 17_975.0
    lows[ibr_n + 2]   = 17_930.0
    closes[ibr_n + 2] = 17_940.0

    # Remaining bars: drift lower
    for j in range(3, len(post_times)):
        opens[ibr_n + j]  = closes[ibr_n + j - 1]
        closes[ibr_n + j] = closes[ibr_n + j - 1] - rng.uniform(2, 8)
        highs[ibr_n + j]  = opens[ibr_n + j] + rng.uniform(3, 8)
        lows[ibr_n + j]   = closes[ibr_n + j] - rng.uniform(3, 8)

    df_nq = pd.DataFrame({
        "open": opens, "high": highs, "low": lows, "close": closes
    }, index=all_times)

    # Correlated asset (ES-like, scaled 10×): DOES NOT make new high → SMT
    df_es = pd.DataFrame({
        "open":  closes / 10 - rng.uniform(0.5, 2, n),
        "high":  closes / 10 + rng.uniform(1, 3, n),
        "low":   closes / 10 - rng.uniform(1, 3, n),
        "close": closes / 10,
    }, index=all_times)
    # ES does NOT sweep its high at 09:30 (non-confirmation = SMT)
    df_es.at[all_times[ibr_n + 0], "high"] = float(df_es["high"].iloc[3]) - 1.0

    current_time  = all_times[-1]
    swing_highs   = [18_100.0]   # IBR high = the level swept

    model  = VenomModel25(tick_size=0.25, atr_period=14, disp_mult=1.5)
    status = model.get_signature(
        df_nq, df_es, current_time,
        swing_levels=swing_highs,
    )

    print(f"\n{'='*65}")
    print(f"  VenomModel25 — Signature Audit  [{date_str}]")
    print(f"{'='*65}")
    print(f"  MSS confirmed:        {status.mss_confirmed}")
    print(f"  Displacement score:   {status.displacement_score:.2f}× ATR")
    print(f"  SMT divergence:       {status.smt_divergence}")
    print(f"  Direction:            {status.direction}")
    print(f"  Entry type:           {status.entry_type}")

    v = status.venom_setup
    if v:
        print(f"\n  — Venom Setup ————————————————————————————")
        print(f"  IBR high / low:       {v.ibr_high:.2f} / {v.ibr_low:.2f}")
        print(f"  Sweep extreme:        {v.sweep_extreme:.2f}  (bar {v.sweep_bar})")
        print(f"  Manipulation range:   {v.manipulation_range:.2f} pts")
        print(f"  Entry zone:           {v.entry_bottom:.2f} – {v.entry_top:.2f}  ({v.entry_type})")
        print(f"  Entry price (mid):    {v.entry_price:.2f}")
        print(f"  Stop Loss:            {v.sl_price:.2f}")
        print(f"\n  — TP Targets (SD Projections) —————————————")
        print(f"  TP1  −2.0 SD:         {status.tp_targets['tp1_sd2']:.2f}")
        print(f"  TP2  −2.5 SD:         {status.tp_targets['tp2_sd2.5']:.2f}")
        print(f"  TP3  −4.0 SD:         {status.tp_targets['tp3_sd4']:.2f}")

    print(f"\n  — Spec to_dict() ——————————————————————————")
    for k, v2 in status.to_dict().items():
        print(f"  {k}: {v2}")

    print(f"\n  ✓ VenomModel25 audit complete.\n")
