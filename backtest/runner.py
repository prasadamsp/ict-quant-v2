"""
runner.py — Bar-by-bar ICT-IPDA backtest engine.

Replays the 10-gate decision sequence across historical M5 data and
simulates trade execution with the full 3-tier scale-out protocol.

The 10 gates:
  01 Killzone/Macro   — bar timestamp inside tradable window
  02 Bias             — BULLISH or BEARISH (CLI parameter)
  03 Midnight Open    — price on discount/premium side of midnight open
  04 IPDA Context     — 60d dealing range alignment
  05 ERL Swept        — external liquidity swept (Turtle Soup condition)
  06 SMT Divergence   — correlated asset divergence (auto-pass if no corr data)
  07 MSS + Disp       — displaced market structure shift ≥ 1.5× ATR
  08 PD Array         — price retracing into BPR, FVG, or iFVG
  09 RRR              — reward ≥ 2× risk at TP1 (−2.0 SD)
  10 Risk             — equity above floor, lot size valid

Trade exit simulation:
  TP1 (50% close)     — bar's high/low touches TP1 price
  TP2 (25% close)     — bar's high/low touches TP2 price, SL → BE
  Runner (25%)        — held to TP3 or session auto-flatten at 15:50 EST

Usage:
  python backtest/runner.py --instrument GBPUSD --bias BEARISH --days 60
  python backtest/runner.py --instrument XAUUSD --bias BULLISH --csv backtest/data/XAUUSD_M5.csv
  python backtest/runner.py --instrument GBPUSD --bias BEARISH --corr-csv backtest/data/EURUSD_M5.csv
"""
from __future__ import annotations

import argparse
import json
import sys
import time as time_module
from dataclasses import dataclass, field
from datetime import date, datetime, time as dtime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from modules.time_engine       import TimeEngine
from modules.ipda_engine       import IPDAEngine
from modules.benchmarks        import BenchmarkEngine, build_institutional_context
from modules.pd_array_matrix   import PDArrayScanner
from modules.narrative_flow    import NarrativeEngine
from modules.market_structure  import StructureEngine
from modules.confluence_engine import ConfluenceEngine
from modules.venom_model_25    import VenomModel25
from modules.risk_manager      import RiskManager, STATUS_APPROVED, STATUS_TERMINATE

from backtest.data_loader import (
    load_m5, load_daily, resample_daily, load_correlated, align_bars,
)

try:
    from zoneinfo import ZoneInfo
    EST = ZoneInfo("America/New_York")
except ImportError:
    import pytz
    EST = pytz.timezone("America/New_York")  # type: ignore

FLATTEN_TIME = dtime(15, 50)
LOOKBACK     = 100    # minimum M5 bars needed before first evaluation
DAILY_MIN    = 62     # minimum daily bars needed for IPDA


# ── Trade data structures ──────────────────────────────────────────────────────

@dataclass
class OpenTrade:
    direction:    str          # "BULLISH" | "BEARISH"
    entry:        float
    sl:           float
    tp1:          float
    tp2:          float
    tp3:          float
    lot_total:    float
    lot_open:     float        # remaining lots (after partial closes)
    sl_moved:     bool = False # True once moved to BE
    tp1_hit:      bool = False
    tp2_hit:      bool = False
    entry_bar:    int  = 0
    entry_equity: float = 0.0


@dataclass
class ClosedTrade:
    direction:   str
    entry:       float
    exit:        float
    sl:          float
    tp1:         float
    exit_reason: str           # "TP1", "TP2", "TP3", "SL", "FLATTEN"
    lot:         float
    pnl_eur:     float
    bars_held:   int
    entry_dt:    Optional[datetime] = None
    exit_dt:     Optional[datetime] = None

    @property
    def is_win(self) -> bool:
        return self.pnl_eur > 0


@dataclass
class BacktestResult:
    instrument:    str
    bias:          str
    start_equity:  float
    end_equity:    float
    trades:        list[ClosedTrade] = field(default_factory=list)
    gate_rejections: dict[int, int]  = field(default_factory=lambda: {i: 0 for i in range(1, 11)})

    @property
    def total_trades(self) -> int:
        return len(self.trades)

    @property
    def wins(self) -> int:
        return sum(1 for t in self.trades if t.is_win)

    @property
    def win_rate(self) -> float:
        return self.wins / self.total_trades if self.total_trades else 0.0

    @property
    def total_pnl(self) -> float:
        return sum(t.pnl_eur for t in self.trades)

    @property
    def max_drawdown(self) -> float:
        equity = self.start_equity
        peak   = equity
        max_dd = 0.0
        for t in self.trades:
            equity += t.pnl_eur
            peak    = max(peak, equity)
            dd      = (peak - equity) / peak
            max_dd  = max(max_dd, dd)
        return max_dd

    @property
    def avg_win_eur(self) -> float:
        wins = [t.pnl_eur for t in self.trades if t.is_win]
        return sum(wins) / len(wins) if wins else 0.0

    @property
    def avg_loss_eur(self) -> float:
        losses = [t.pnl_eur for t in self.trades if not t.is_win]
        return sum(losses) / len(losses) if losses else 0.0

    @property
    def profit_factor(self) -> float:
        gross_win  = sum(t.pnl_eur for t in self.trades if t.is_win)
        gross_loss = abs(sum(t.pnl_eur for t in self.trades if not t.is_win))
        return gross_win / gross_loss if gross_loss else float("inf")

    def print_summary(self) -> None:
        print(f"\n{'='*60}")
        print(f"  ICT Backtest — {self.instrument}  ({self.bias} bias)")
        print(f"{'='*60}")
        print(f"  Trades       : {self.total_trades}")
        print(f"  Win rate     : {self.win_rate:.1%}")
        print(f"  Total P&L    : €{self.total_pnl:+,.2f}")
        print(f"  Equity       : €{self.start_equity:,.2f} → €{self.end_equity:,.2f}")
        print(f"  Max drawdown : {self.max_drawdown:.2%}")
        print(f"  Avg win      : €{self.avg_win_eur:+,.2f}")
        print(f"  Avg loss     : €{self.avg_loss_eur:+,.2f}")
        print(f"  Profit factor: {self.profit_factor:.2f}")
        print(f"\n  Gate rejections:")
        for gate, count in sorted(self.gate_rejections.items()):
            if count:
                print(f"    Gate {gate:02d}: {count:,} rejections")
        if self.trades:
            print(f"\n  Last 5 trades:")
            for t in self.trades[-5:]:
                sign = "+" if t.is_win else ""
                print(f"    {t.direction[:1]} {sign}€{t.pnl_eur:.2f} via {t.exit_reason} "
                      f"({t.bars_held} bars)")
        print(f"{'='*60}\n")


# ── Backtest engine ────────────────────────────────────────────────────────────

class ICTBacktest:
    """
    Bar-by-bar ICT backtest engine.

    For each M5 bar (starting at LOOKBACK), slices history up to that bar,
    runs all 10 gates, and simulates trade entry + exit.
    """

    def __init__(
        self,
        instrument:   str,
        bias:         str   = "BEARISH",
        start_equity: float = 5_000.0,
        params_path:  Optional[Path] = None,
        strict_smt:   bool  = False,
    ) -> None:
        """
        strict_smt=True  : Gate 06 hard-rejects if SMT divergence not found in last 5 bars.
                           Use for conservative live-mode simulation.
        strict_smt=False : Gate 06 logs a miss but does not veto. Use to measure SMT filter
                           value — compare results vs strict_smt=True to see the edge.
        """
        self.instrument   = instrument
        self.bias         = bias.upper()
        self.start_equity = start_equity

        params_path = params_path or ROOT / "config" / "params.json"
        with open(params_path) as f:
            all_params = json.load(f)

        if instrument not in all_params:
            raise ValueError(f"Instrument '{instrument}' not in params.json. "
                             f"Available: {list(all_params.keys())}")
        p = all_params[instrument]
        self._params = p

        self.time_eng   = TimeEngine(params_path=params_path, instrument=instrument)
        self.scanner    = PDArrayScanner(lookback=80)
        self.narrative  = NarrativeEngine(scanner=self.scanner)
        self.structure  = StructureEngine(p["atr_period"], p["displacement_multiplier"])
        self.confluence = ConfluenceEngine(window=5)
        self.venom      = VenomModel25(p["tick_size"], p["atr_period"], p["displacement_multiplier"])
        self.risk       = RiskManager(pip_value_per_lot=p["pip_value_per_lot_eur"])

        self.strict_smt = strict_smt
        self._result    = BacktestResult(
            instrument=instrument, bias=self.bias, start_equity=start_equity,
            end_equity=start_equity,
        )
        self._equity    = start_equity
        self._open      : Optional[OpenTrade] = None

    # ── Main entry point ───────────────────────────────────────────────────────

    def run(
        self,
        m5:    pd.DataFrame,
        daily: Optional[pd.DataFrame] = None,
        corr:  Optional[pd.DataFrame] = None,
    ) -> BacktestResult:
        """
        Run bar-by-bar backtest over the supplied M5 DataFrame.

        Args:
            m5    : Primary instrument M5 bars (load_m5 output).
            daily : Daily OHLCV bars for IPDA engine (load_daily output).
                    If None, derived by resampling m5 (requires 60+ days of M5).
            corr  : Correlated asset M5 bars for SMT gate (optional).
        """
        if daily is None:
            daily = resample_daily(m5)
        if len(daily) < DAILY_MIN:
            raise ValueError(f"Need ≥{DAILY_MIN} daily bars for IPDA. Got {len(daily)}. "
                             f"Pass daily= from load_daily() or provide ≥62 days of M5.")

        if len(m5) < LOOKBACK:
            raise ValueError(f"Need ≥{LOOKBACK} M5 bars. Got {len(m5)}.")

        # Pre-compute EST-converted index for speed (avoid per-bar tz conversion)
        m5_est  = m5.index.tz_convert(EST)

        # Pre-compute daily dates array for fast slice lookup
        daily_dates = pd.to_datetime(daily.index).normalize().tz_convert(EST).date

        # Pre-compute midnight open and RTH open for every trading date in one pass.
        # BenchmarkEngine._find_price_at iterates the full DataFrame — doing it per-bar
        # over 50k rows is the primary bottleneck. A single grouped pass is O(n) total.
        _midnight_map:    dict[date, float] = {}
        _rth_map:         dict[date, float] = {}
        _asian_range_map: dict[date, dict]  = {}
        _m5_est_series = pd.Series(m5_est, index=range(len(m5_est)))

        _m5_dates = pd.Series(m5_est.date, name="d")
        for _d, _grp_idx in _m5_dates.groupby(_m5_dates).groups.items():
            _grp = m5.iloc[list(_grp_idx)]
            _times = pd.to_datetime(_grp.index).tz_convert(EST)
            # Midnight open: closest bar to 00:00 EST within ±90 minutes
            _min_diff = None
            for _ts, _row in zip(_times, _grp.itertuples()):
                _mins = _ts.hour * 60 + _ts.minute
                _diff = abs(_mins - 0)
                if _diff <= 90 and (_min_diff is None or _diff < _min_diff):
                    _min_diff = _diff
                    _midnight_map[_d] = float(_row.open)
            # RTH open: closest bar to 08:30 EST within ±60 minutes
            _min_diff = None
            for _ts, _row in zip(_times, _grp.itertuples()):
                _mins = _ts.hour * 60 + _ts.minute
                _diff = abs(_mins - 510)  # 510 = 8*60+30
                if _diff <= 60 and (_min_diff is None or _diff < _min_diff):
                    _min_diff = _diff
                    _rth_map[_d] = float(_row.open)

        # Asian range: bars at 19:00–23:55 EST belong to the NEXT day's setup.
        # London open sweeps this range — it defines the Gate 03 discount/premium anchor.
        for _j in range(len(m5)):
            _bt = m5_est[_j]
            if _bt.hour >= 19:
                _next_d = (_bt + pd.Timedelta(days=1)).date()
                _h = float(m5.iloc[_j]["high"])
                _l = float(m5.iloc[_j]["low"])
                if _next_d not in _asian_range_map:
                    _asian_range_map[_next_d] = {"high": _h, "low": _l}
                else:
                    _asian_range_map[_next_d]["high"] = max(_asian_range_map[_next_d]["high"], _h)
                    _asian_range_map[_next_d]["low"]  = min(_asian_range_map[_next_d]["low"],  _l)

        _bench_anchor = self._params.get("bench_anchor", "MIDNIGHT")

        def _get_bench_state(bar_d: date, price: float) -> dict:
            if _bench_anchor == "RTH":
                ref = _rth_map.get(bar_d)
                return {
                    "long_allowed":  ref is not None and price < ref,
                    "short_allowed": ref is not None and price > ref,
                    "midnight_open": ref,
                }
            if _bench_anchor == "ASIAN_RANGE":
                ar = _asian_range_map.get(bar_d)
                if ar is None:
                    return {"long_allowed": False, "short_allowed": False, "midnight_open": None}
                # Bullish: price in discount = below Asian range high
                # Bearish: price in premium = above Asian range low
                return {
                    "long_allowed":  price < ar["high"],
                    "short_allowed": price > ar["low"],
                    "midnight_open": (ar["high"] + ar["low"]) / 2,
                }
            # Default: MIDNIGHT
            mo = _midnight_map.get(bar_d)
            return {
                "long_allowed":  mo is not None and price < mo,
                "short_allowed": mo is not None and price > mo,
                "midnight_open": mo,
            }

        _bench_eng = None  # no longer used; kept for _run_gates signature compat

        # ── Pre-compute tradable-window mask (vectorised — replaces 304k TimeEngine calls) ──
        # Kill-zone windows in EST minutes-from-midnight:
        #   London  02:00–05:00 = [120, 300)
        #   NY AM   08:30–11:00 = [510, 660)
        #   NY PM   13:30–16:00 = [810, 960)
        # Extra macro windows that extend beyond kill zones:
        #   NY AM macro 3 spillover  10:50–11:10 → [660, 670)
        #   Lunch macro 1            11:50–12:10 → [710, 730)
        #   PM macro 2 spillover     15:50–16:10 → [960, 970)
        _tmins = (m5_est.hour.values * 60 + m5_est.minute.values).astype(np.int32)
        _tradable_mask: np.ndarray = (
            ((_tmins >= 120) & (_tmins < 300)) |   # London KZ
            ((_tmins >= 510) & (_tmins < 670)) |   # NY AM KZ + macro 3 tail
            ((_tmins >= 710) & (_tmins < 730)) |   # Lunch macro 1
            ((_tmins >= 810) & (_tmins < 970))     # NY PM KZ + PM macro 2 tail
        )

        self.risk.set_day_start(self._equity)
        last_day: Optional[date] = None

        # Day-level caches
        _cache_day:         Optional[date]         = None
        _cache_ipda:        Optional[IPDAEngine]   = None
        _cache_daily_slice: Optional[pd.DataFrame] = None
        # Pre-computed Gate 04 thresholds (60d dealing range) — constant within a day
        _cache_60d_premium:  Optional[float] = None   # price above this = PREMIUM
        _cache_60d_discount: Optional[float] = None   # price below this = DISCOUNT

        # 30-bar interval cache for narrative + structure (PD arrays change slowly)
        _cache_bar_key:   int           = -1
        _cache_matrix                   = None
        _cache_struct:    Optional[dict] = None

        _n_bars     = len(m5)
        _report_int = max(1, _n_bars // 20)   # progress every ~5%
        _t_start    = time_module.time()

        for i in range(LOOKBACK, _n_bars):
            bar_dt  = m5_est[i]
            bar_day = bar_dt.date()

            # Progress report (every 5% of bars)
            if (i - LOOKBACK) % _report_int == 0 and i > LOOKBACK:
                pct     = (i - LOOKBACK) / (_n_bars - LOOKBACK) * 100
                elapsed = time_module.time() - _t_start
                eta     = elapsed / (i - LOOKBACK) * (_n_bars - i)
                print(f"    {pct:4.0f}%  bar {i:,}/{_n_bars:,}  "
                      f"elapsed {elapsed:.0f}s  ETA {eta:.0f}s", flush=True)

            # Daily housekeeping
            if bar_day != last_day:
                self.risk.set_day_start(self._equity, today=bar_day)
                last_day = bar_day

            # Manage open trade (fetch bar only when needed)
            if self._open is not None:
                bar = m5.iloc[i]
                if bar_dt.time() >= FLATTEN_TIME:
                    self._close_trade(bar, bar_dt, i, reason="FLATTEN")
                    # self._open is now None — fall through to gate evaluation
                else:
                    self._update_open_trade(bar, bar_dt, i)
                    continue

            # ── Gate 01: kill-zone check (O(1) array lookup) ──────────────────
            if not _tradable_mask[i]:
                self._result.gate_rejections[1] += 1
                continue

            if self.bias == "NEUTRAL":
                self._result.gate_rejections[2] += 1
                continue

            # Fetch bar now that we know we need it
            bar = m5.iloc[i]

            # ── Rebuild day cache when date rolls ─────────────────────────────
            if bar_day != _cache_day:
                daily_mask    = [d <= bar_day for d in daily_dates]
                _cache_daily_slice = daily[daily_mask]
                _cache_ipda        = None
                _cache_60d_premium = None
                _cache_60d_discount = None
                if len(_cache_daily_slice) >= DAILY_MIN:
                    try:
                        _cache_ipda = IPDAEngine(_cache_daily_slice)
                        # Pre-compute 60d EQ thresholds (constant within a day);
                        # tail(60) on the full slice matches what get_ipda_context
                        # would compute via bars_before.tail(60) for any intraday bar.
                        w60 = _cache_daily_slice.tail(60)
                        w60_h = float(w60["high"].max())
                        w60_l = float(w60["low"].min())
                        w60_eq   = (w60_h + w60_l) / 2
                        w60_band = (w60_h - w60_l) * 0.02
                        _cache_60d_premium  = w60_eq + w60_band
                        _cache_60d_discount = w60_eq - w60_band
                    except Exception:
                        _cache_ipda = None
                _cache_day = bar_day

            if _cache_ipda is None or _cache_daily_slice is None:
                self._result.gate_rejections[4] += 1
                continue

            # ── Gate 04 fast pre-check (O(1) float comparison) ────────────────
            price = float(bar["close"])
            if _cache_60d_premium is not None:
                if self.bias == "BULLISH" and price > _cache_60d_premium:
                    self._result.gate_rejections[4] += 1
                    continue
                if self.bias == "BEARISH" and price < _cache_60d_discount:
                    self._result.gate_rejections[4] += 1
                    continue

            # ── Intraday slice ─────────────────────────────────────────────────
            hist_m5 = m5.iloc[max(0, i - 150):i]   # 150 bars ≈ 12.5 hours of M5

            corr_slice = None
            if corr is not None:
                lo     = hist_m5.index[0]
                mask_c = (corr.index >= lo) & (corr.index <= bar_dt)
                corr_slice = corr.loc[mask_c].iloc[-300:] if mask_c.any() else None

            # Refresh narrative + structure cache every 30 bars (~2.5 hours of M5)
            bar_key = i // 30
            if bar_key != _cache_bar_key:
                try:
                    price_now     = float(bar["close"])
                    _cache_matrix = self.narrative.get_matrix_status(hist_m5, price_now, bar_dt)
                    _cache_struct = self.structure.get_structure(hist_m5)
                    _cache_bar_key = bar_key
                except Exception as _exc:
                    print(f"    [WARN] cache refresh at bar {i}: {_exc}", flush=True)
                    _cache_matrix = None
                    _cache_struct = None

            bench_state = _get_bench_state(bar_day, float(bar["close"]))
            self._run_gates(
                hist_m5, _cache_daily_slice, _cache_ipda,
                corr_slice, bar, bar_dt, i,
                bench_state=bench_state,
                cached_matrix=_cache_matrix,
                cached_struct=_cache_struct,
                gate4_passed=(_cache_60d_premium is not None),
            )

        # Force-close any remaining open trade at end of data
        if self._open is not None and len(m5) > 0:
            last_bar = m5.iloc[-1]
            last_dt  = m5_est[-1]
            self._close_trade(last_bar, last_dt, len(m5) - 1, reason="FLATTEN")

        self._result.end_equity = self._equity
        return self._result

    # ── 10-gate evaluation ─────────────────────────────────────────────────────

    def _run_gates(
        self,
        hist_m5:       pd.DataFrame,
        hist_daily:    pd.DataFrame,
        ipda_eng:      IPDAEngine,
        corr:          Optional[pd.DataFrame],
        bar:           "pd.Series",
        bar_dt:        datetime,
        bar_idx:       int,
        bench_state:   Optional[dict] = None,
        cached_matrix = None,
        cached_struct: Optional[dict] = None,
        gate4_passed:  bool = False,
    ) -> None:
        # Gates 01, 02, and 04 are pre-checked in run() before this is called.
        reject = self._result.gate_rejections
        price  = float(bar["close"])

        # Gate 04 — IPDA context
        # Skipped when gate4_passed=True (pre-computed threshold check already passed).
        if not gate4_passed:
            try:
                ipda_ctx = ipda_eng.get_ipda_context(price, as_of=bar_dt)
            except Exception:
                reject[4] += 1
                return

        # EQUILIBRIUM is allowed — only hard-reject if price is on the wrong side.
        # BULLISH: reject if price is in PREMIUM (above 60d EQ). DISCOUNT or EQ = ok.
        # BEARISH: reject if price is in DISCOUNT (below 60d EQ). PREMIUM or EQ = ok.
        # When gate4_passed=True the run() loop already confirmed price is on the
        # correct side using pre-computed thresholds — skip the repeat check here.
        if not gate4_passed:
            ipda_wrong_side = (
                (self.bias == "BULLISH" and ipda_ctx.primary_state == "PREMIUM") or
                (self.bias == "BEARISH" and ipda_ctx.primary_state == "DISCOUNT")
            )
            if ipda_wrong_side:
                reject[4] += 1
                return

        # Gate 03 — Midnight open / PO3 alignment (O(1) lookup from pre-computed dict)
        bs = bench_state or {}
        if self.bias == "BULLISH" and not bs.get("long_allowed", False):
            reject[3] += 1
            return
        if self.bias == "BEARISH" and not bs.get("short_allowed", False):
            reject[3] += 1
            return

        # Gate 05 — ERL swept (Turtle Soup / Narrative) — uses 15-bar cache
        matrix = cached_matrix
        if matrix is None:
            reject[5] += 1
            return
        erl_swept = any(e.is_swept for e in matrix.erl_levels)
        if not erl_swept:
            reject[5] += 1
            return

        # Gate 06 — SMT divergence (auto-pass if no correlated data)
        # In strict_smt mode: hard veto on SMT failure (live-mode simulation).
        # In loose mode: count misses but don't veto — measures filter value.
        if corr is not None and len(corr) >= 5:
            try:
                swing_lows  = matrix.active_arrays[0].bottom if matrix.active_arrays else None
                smt_swings  = [swing_lows] if swing_lows else []
                smt = self.confluence.check_smt(
                    hist_m5.iloc[-5:], corr.iloc[-5:],
                    pd_arrays=matrix.all_arrays,
                    swing_levels=smt_swings,
                )
                smt_miss = smt is None or not smt.is_valid
            except Exception:
                smt_miss = True
            if smt_miss:
                reject[6] += 1
                if self.strict_smt:
                    return

        # Gate 07 — MSS + Displacement — uses 15-bar cache
        struct = cached_struct
        if struct is None:
            reject[7] += 1
            return
        if not struct["mss_confirmed"]:
            reject[7] += 1
            return
        if struct["mss_direction"] != self.bias:
            reject[7] += 1
            return

        # Gate 08 — PD Array (price retracing into BPR / FVG)
        active_arrays = matrix.all_arrays
        in_pd_zone = any(
            arr.kind in ("BPR", "FVG_BULL", "FVG_BEAR") and arr.contains(price)
            for arr in active_arrays
        )
        if not in_pd_zone:
            reject[8] += 1
            return

        in_zone = [a for a in active_arrays
                   if a.kind in ("BPR", "FVG_BULL", "FVG_BEAR") and a.contains(price)]
        array   = in_zone[0]

        # Gate 07b — Venom signature (entry + TP projections)
        try:
            sig = self.venom.get_signature(
                hist_m5,
                corr if corr is not None else hist_m5,
                bar_dt,
                pd_arrays=active_arrays,
                inversions=matrix.inversion_levels,
                swing_levels=[],
            )
        except Exception:
            reject[7] += 1
            return

        if not sig.mss_confirmed or sig.venom_setup is None:
            reject[7] += 1
            return

        # Venom detects direction from price action independently of bias.
        # Reject if its detected direction contradicts the required bias.
        if sig.direction != self.bias:
            reject[7] += 1
            return

        v           = sig.venom_setup
        entry_price = v.entry_price or price
        sl_price    = v.sl_price
        tp1_price   = sig.tp_targets.get("tp1_sd2",   0.0)
        tp2_price   = sig.tp_targets.get("tp2_sd2.5", 0.0)
        tp3_price   = sig.tp_targets.get("tp3_sd4",   0.0)

        if not (tp1_price and sl_price):
            reject[9] += 1
            return

        # Sanity check: TP and SL must be on the correct side of entry for the bias.
        # If Venom generated targets for the opposite direction, reject silently.
        if self.bias == "BULLISH":
            if tp1_price <= entry_price or sl_price >= entry_price:
                reject[9] += 1
                return
        else:  # BEARISH
            if tp1_price >= entry_price or sl_price <= entry_price:
                reject[9] += 1
                return

        # Gate 09 — RRR ≥ 2:1 at TP1
        risk_pts   = abs(entry_price - sl_price)
        reward_pts = abs(entry_price - tp1_price)
        if risk_pts <= 0 or (reward_pts / risk_pts) < self._params["min_rrr"]:
            reject[9] += 1
            return

        # Gate 10 — Risk manager
        risk_dec = self.risk.evaluate(
            self._equity, risk_pts,
            tp1=tp1_price, tp2=tp2_price,
        )
        if risk_dec.status == STATUS_TERMINATE:
            reject[10] += 1
            return
        if not risk_dec.is_approved():
            reject[10] += 1
            return

        # ── All 10 gates passed — open simulated trade ─────────────────────────
        self._open = OpenTrade(
            direction    = self.bias,
            entry        = entry_price,
            sl           = sl_price,
            tp1          = tp1_price,
            tp2          = tp2_price if tp2_price else tp1_price,
            tp3          = tp3_price if tp3_price else tp1_price,
            lot_total    = risk_dec.lot_size,
            lot_open     = risk_dec.lot_size,
            entry_bar    = bar_idx,
            entry_equity = self._equity,
        )

    # ── Open trade management ──────────────────────────────────────────────────

    def _update_open_trade(
        self, bar: "pd.Series", bar_dt: datetime, bar_idx: int
    ) -> None:
        t   = self._open
        hi  = float(bar["high"])
        lo  = float(bar["low"])
        pip = self._params["pip_value_per_lot_eur"]

        if t.direction == "BEARISH":
            # TP1 hit if low touches tp1
            if not t.tp1_hit and lo <= t.tp1:
                close_lots  = round(t.lot_total * 0.50, 2)
                pnl         = (t.entry - t.tp1) * close_lots * pip
                self._equity += pnl
                self.risk.register_pnl(self._equity)
                t.tp1_hit   = True
                t.lot_open  = round(t.lot_open - close_lots, 2)
                t.sl        = t.entry   # move SL to break-even

            if t.tp1_hit and not t.tp2_hit and lo <= t.tp2:
                close_lots  = round(t.lot_total * 0.25, 2)
                pnl         = (t.entry - t.tp2) * close_lots * pip
                self._equity += pnl
                self.risk.register_pnl(self._equity)
                t.tp2_hit   = True
                t.lot_open  = round(t.lot_open - close_lots, 2)

            if t.tp2_hit and lo <= t.tp3:
                self._close_trade(bar, bar_dt, bar_idx, reason="TP3")
                return

            # SL hit
            if hi >= t.sl:
                self._close_trade(bar, bar_dt, bar_idx, reason="SL")

        else:  # BULLISH
            if not t.tp1_hit and hi >= t.tp1:
                close_lots  = round(t.lot_total * 0.50, 2)
                pnl         = (t.tp1 - t.entry) * close_lots * pip
                self._equity += pnl
                self.risk.register_pnl(self._equity)
                t.tp1_hit   = True
                t.lot_open  = round(t.lot_open - close_lots, 2)
                t.sl        = t.entry

            if t.tp1_hit and not t.tp2_hit and hi >= t.tp2:
                close_lots  = round(t.lot_total * 0.25, 2)
                pnl         = (t.tp2 - t.entry) * close_lots * pip
                self._equity += pnl
                self.risk.register_pnl(self._equity)
                t.tp2_hit   = True
                t.lot_open  = round(t.lot_open - close_lots, 2)

            if t.tp2_hit and hi >= t.tp3:
                self._close_trade(bar, bar_dt, bar_idx, reason="TP3")
                return

            if lo <= t.sl:
                self._close_trade(bar, bar_dt, bar_idx, reason="SL")

    def _close_trade(
        self, bar: "pd.Series", bar_dt: datetime, bar_idx: int, reason: str
    ) -> None:
        t   = self._open
        pip = self._params["pip_value_per_lot_eur"]

        if reason == "SL":
            exit_price = t.sl
        elif reason in ("TP1", "TP2", "TP3"):
            exit_price = {"TP1": t.tp1, "TP2": t.tp2, "TP3": t.tp3}[reason]
        else:
            exit_price = float(bar["close"])

        if t.direction == "BEARISH":
            remaining_pnl = (t.entry - exit_price) * t.lot_open * pip
        else:
            remaining_pnl = (exit_price - t.entry) * t.lot_open * pip

        # Add partial-close P&L already booked to get total trade P&L
        partials_pnl = (self._equity - t.entry_equity) if t.tp1_hit else 0.0
        total_pnl    = partials_pnl + remaining_pnl

        self._equity += remaining_pnl
        self.risk.register_pnl(self._equity)

        closed = ClosedTrade(
            direction   = t.direction,
            entry       = t.entry,
            exit        = exit_price,
            sl          = t.sl,
            tp1         = t.tp1,
            exit_reason = reason,
            lot         = t.lot_total,
            pnl_eur     = total_pnl,
            bars_held   = bar_idx - t.entry_bar,
            entry_dt    = None,
            exit_dt     = bar_dt,
        )
        self._result.trades.append(closed)
        self._open = None


# ── CLI entry point ────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="ICT-IPDA Backtest Runner")
    parser.add_argument("--instrument", required=True,
                        help="Instrument key from params.json (e.g. GBPUSD, XAUUSD)")
    parser.add_argument("--bias",    default="BEARISH",
                        choices=["BULLISH", "BEARISH"],
                        help="Directional bias for Gate 02")
    parser.add_argument("--equity",  type=float, default=5_000.0,
                        help="Starting equity in EUR (default: 5000)")
    parser.add_argument("--days",    type=int,   default=60,
                        help="Days of history to pull via yfinance (max 60 for 5m)")
    parser.add_argument("--csv",     default=None,
                        help="Path to MT5 M5 CSV export for primary instrument")
    parser.add_argument("--corr-csv", default=None,
                        help="Path to MT5 M5 CSV export for correlated asset")
    parser.add_argument("--daily-csv", default=None,
                        help="Path to MT5 D1 CSV for IPDA engine (strongly recommended)")
    parser.add_argument("--strict-smt", action="store_true",
                        help="Hard-reject on SMT failure (live mode simulation)")
    parser.add_argument("--out",     default=None,
                        help="Optional CSV path to write trade log")
    args = parser.parse_args()

    print(f"\nLoading data for {args.instrument}...")

    # Load primary instrument
    params_path = ROOT / "config" / "params.json"
    with open(params_path) as f:
        params = json.load(f)

    if args.instrument not in params:
        print(f"ERROR: '{args.instrument}' not in params.json")
        sys.exit(1)

    p = params[args.instrument]
    m5 = load_m5(
        csv_path   = args.csv,
        instrument = args.instrument,
        yf_ticker  = p.get("yf_ticker"),
        days       = args.days,
    )
    print(f"  Primary M5: {len(m5)} bars  [{m5.index[0]} → {m5.index[-1]}]")

    # Load daily bars separately (yfinance 5m capped at 60d = only ~30 daily bars)
    if args.daily_csv:
        daily = load_daily(yf_ticker="", csv_path=args.daily_csv)
        print(f"  Daily bars (CSV): {len(daily)} bars")
    else:
        daily = load_daily(yf_ticker=p.get("yf_ticker", ""), n_days=120)
        print(f"  Daily bars (yfinance): {len(daily)} bars")

    # Load correlated asset
    corr = None
    if args.corr_csv:
        corr = load_correlated(yf_ticker="", csv_path=args.corr_csv)
        if corr is not None:
            print(f"  Corr (CSV): {len(corr)} bars")
    else:
        corr_ticker = p.get("corr_yf")
        if corr_ticker:
            corr = load_correlated(yf_ticker=corr_ticker, days=args.days)
            if corr is not None:
                print(f"  Corr ({corr_ticker}): {len(corr)} bars")
            else:
                print(f"  Corr ({corr_ticker}): unavailable — Gate 06 (SMT) will auto-pass")

    # Align timestamps if both available
    if corr is not None:
        m5, corr = align_bars(m5, corr)
        print(f"  Aligned to {len(m5)} shared bars")

    # Run backtest
    print(f"\nRunning backtest: {args.instrument}  bias={args.bias}  equity=€{args.equity:,.0f}")
    engine = ICTBacktest(
        instrument   = args.instrument,
        bias         = args.bias,
        start_equity = args.equity,
        params_path  = params_path,
        strict_smt   = args.strict_smt,
    )
    result = engine.run(m5, daily, corr)
    result.print_summary()

    # Optional trade log CSV
    if args.out and result.trades:
        rows = [
            {
                "direction":   t.direction,
                "entry":       t.entry,
                "exit":        t.exit,
                "sl":          t.sl,
                "tp1":         t.tp1,
                "exit_reason": t.exit_reason,
                "lot":         t.lot,
                "pnl_eur":     round(t.pnl_eur, 2),
                "bars_held":   t.bars_held,
                "exit_dt":     t.exit_dt,
            }
            for t in result.trades
        ]
        pd.DataFrame(rows).to_csv(args.out, index=False)
        print(f"Trade log saved: {args.out}")


if __name__ == "__main__":
    main()
