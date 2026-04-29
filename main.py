"""
main.py — The 10-Step Decision Gateway for the Universal ICT-IPDA Framework V2.0.

The central orchestrator. Every 60 seconds, it runs the full ICT Boolean Gate:

  Gate 01 — Time Check      : Killzone or Macro window active?
  Gate 02 — Bias Check      : Seasonality/COT supports direction?
  Gate 03 — Benchmark Check : Price below/above Midnight Open (PO3 alignment)?
  Gate 04 — IPDA Context    : Price in 20/40/60d Discount/Premium?
  Gate 05 — Narrative       : ERL (Old High/Low) swept?
  Gate 06 — SMT Check       : Crack in correlation confirmed?
  Gate 07 — Displacement    : MSS occurred with >1.5× ATR force?
  Gate 08 — PD Array        : Price retracing into BPR or iFVG?
  Gate 09 — RRR Check       : DOL at least 2:1 Reward-to-Risk?
  Gate 10 — Execution       : Pass to icm_bridge for limit order.

All 10 gates must pass. One failure = no trade. No exceptions.

Usage:
  python main.py                     # live mode (requires MT5 on Windows)
  python main.py --sim               # simulation mode (no MT5 needed)
  python main.py --sim --symbol ES   # simulate ES
"""
from __future__ import annotations

import argparse
import asyncio
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

# ── Path setup ─────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from modules.time_engine      import TimeEngine
from modules.ipda_engine      import IPDAEngine
from modules.benchmarks       import BenchmarkEngine, build_institutional_context
from modules.pd_array_matrix  import PDArrayScanner
from modules.narrative_flow   import NarrativeEngine
from modules.market_structure import StructureEngine
from modules.confluence_engine import ConfluenceEngine
from modules.venom_model_25   import VenomModel25, SignatureStatus
from modules.risk_manager     import RiskManager, STATUS_APPROVED, STATUS_TERMINATE
from modules.logger           import NarrativeLogger
from connectors.icm_bridge    import ICMBridge

try:
    from zoneinfo import ZoneInfo
except ImportError:
    import pytz
    ZoneInfo = None  # type: ignore

try:
    import pandas as pd
    import yfinance as yf
    YFINANCE_OK = True
except ImportError:
    YFINANCE_OK = False

EST = (ZoneInfo("America/New_York") if ZoneInfo
       else __import__("pytz").timezone("America/New_York"))

# ── Config ─────────────────────────────────────────────────────────────────────

CONFIG = {
    "NAS100": {
        "symbol":          "NAS100",          # IC Markets MT5 symbol
        "yf_ticker":       "^NDX",            # yfinance proxy for data
        "corr_yf":         "^GSPC",           # S&P 500 (ES proxy)
        "pip_value":       1.0,               # $/pip/lot on IC Markets USD
        "tick_size":       0.25,
        "atr_period":      14,
        "disp_mult":       1.5,
        "min_rrr":         2.0,               # minimum reward-to-risk for Gate 09
    },
    "XAGUSD": {
        "symbol":          "XAGUSD",          # Silver on IC Markets
        "yf_ticker":       "SI=F",
        "corr_yf":         "GC=F",            # Gold — SMT pair for Silver
        "pip_value":       46.51,             # €/pip/lot on EUR account at EURUSD 1.075
        "tick_size":       0.001,
        "atr_period":      14,
        "disp_mult":       1.5,
        "min_rrr":         2.0,
    },
    "US500": {
        "symbol":          "US500",           # S&P 500 CFD on IC Markets
        "yf_ticker":       "ES=F",
        "corr_yf":         "^NDX",            # NQ — classic ES/NQ SMT pair
        "pip_value":       0.93,              # €/point/lot on EUR account
        "tick_size":       0.25,
        "atr_period":      14,
        "disp_mult":       1.5,
        "min_rrr":         2.0,
    },
    "EURUSD": {
        "symbol":          "EURUSD",
        "yf_ticker":       "EURUSD=X",
        "corr_yf":         "DX-Y.NYB",        # DXY
        "pip_value":       10.0,
        "tick_size":       0.00001,
        "atr_period":      14,
        "disp_mult":       1.5,
        "min_rrr":         2.0,
    },
}

CYCLE_SECONDS  = 60
LOG_FILE       = ROOT / "logs" / "trade_narrative.log"
DAILY_BARS     = 100      # days of history for IPDA engine
INTRADAY_BARS  = 300      # intraday bars for structure + venom
NEWS_BLACKOUT  = ROOT / "config" / "news_blackout.json"


# ── Data helpers ───────────────────────────────────────────────────────────────

def _fetch_yf_daily(ticker: str, n_days: int = DAILY_BARS) -> Optional["pd.DataFrame"]:
    if not YFINANCE_OK:
        return None
    try:
        df = yf.download(ticker, period=f"{n_days + 10}d", interval="1d",
                         progress=False, auto_adjust=True)
        df.columns = [c.lower() for c in df.columns]
        return df.tail(n_days)
    except Exception:
        return None


def _fetch_yf_intraday(ticker: str, n_bars: int = INTRADAY_BARS) -> Optional["pd.DataFrame"]:
    if not YFINANCE_OK:
        return None
    try:
        df = yf.download(ticker, period="5d", interval="5m",
                         progress=False, auto_adjust=True)
        df.columns = [c.lower() for c in df.columns]
        df = df[df.index.time >= __import__("datetime").time(8, 0)]  # drop pre-pre-market
        return df.tail(n_bars)
    except Exception:
        return None


# ── Orchestrator ───────────────────────────────────────────────────────────────

class ICTOrchestrator:
    """
    The Command & Control hub. Runs the 10-gate ICT decision sequence
    every CYCLE_SECONDS and executes through ICMBridge when all gates pass.
    """

    def __init__(
        self,
        symbol_key: str       = "NAS100",
        sim_mode: bool        = True,
        manual_bias: str      = "BEARISH",   # "BULLISH" | "BEARISH" | "NEUTRAL"
    ) -> None:
        cfg = CONFIG.get(symbol_key, CONFIG["NAS100"])
        self.cfg         = cfg
        self.symbol      = cfg["symbol"]
        self.sim_mode    = sim_mode

        # ── Engines ────────────────────────────────────────────────────────────
        from pathlib import Path as _P
        params_path = ROOT / "config" / "params.json"
        self.time_eng   = TimeEngine(params_path=params_path,
                                     instrument=symbol_key.replace("NAS100", "NQ"))
        self.ipda_eng: Optional[IPDAEngine] = None        # built after data load
        self.bench_eng: Optional[BenchmarkEngine] = None
        self.scanner    = PDArrayScanner(lookback=80)
        self.narrative  = NarrativeEngine(scanner=self.scanner)
        self.structure  = StructureEngine(cfg["atr_period"], cfg["disp_mult"])
        self.confluence = ConfluenceEngine(window=5)
        self.venom      = VenomModel25(cfg["tick_size"], cfg["atr_period"], cfg["disp_mult"])
        self.risk       = RiskManager(pip_value_per_lot=cfg["pip_value"])

        # ── Infrastructure ─────────────────────────────────────────────────────
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        self.logger = NarrativeLogger(log_file=LOG_FILE)
        self.bridge = ICMBridge(symbol=self.symbol)

        # ── Runtime state ──────────────────────────────────────────────────────
        self.manual_bias    = manual_bias    # COT/seasonality override until live feed added
        self._cycle_count   = 0
        self._active_ticket = 0             # MT5 ticket of the live position (0 = none)

        # ── Trade management state (populated on entry, cleared on close) ──────
        self._trade_state: dict = {
            "ticket":   0,
            "direction": "",
            "entry":    0.0,
            "sl":       0.0,
            "tp1":      0.0,    # -2.0 SD  → close 50%, move SL to BE
            "tp2":      0.0,    # -2.5 SD  → close 50% of remainder (25% total)
            "tp3":      0.0,    # -4.0 SD  → runner closes here or at EOD
            "lots":     0.0,    # original lot size
            "tp1_done": False,
            "tp2_done": False,
        }

        # ── News blackout cache ────────────────────────────────────────────────
        self._blackout_dates: set = self._load_blackout_dates()

    # ── Data Loading ───────────────────────────────────────────────────────────

    def _load_data(self) -> tuple[Optional["pd.DataFrame"], Optional["pd.DataFrame"],
                                   Optional["pd.DataFrame"]]:
        """
        Fetch daily + intraday data.
        Attempts MT5 first (live mode); falls back to yfinance for sim/testing.
        """
        d1  = self.bridge.fetch_rates(1440, DAILY_BARS)
        m5  = self.bridge.fetch_rates(5,    INTRADAY_BARS)
        m5c = None   # correlated asset

        if d1 is None:
            d1 = _fetch_yf_daily(self.cfg["yf_ticker"])
        if m5 is None:
            m5 = _fetch_yf_intraday(self.cfg["yf_ticker"])
        if m5c is None:
            m5c = _fetch_yf_intraday(self.cfg["corr_yf"])

        return d1, m5, m5c

    # -- News blackout ---------------------------------------------------------

    def _load_blackout_dates(self) -> set:
        """Load high-impact news dates from config/news_blackout.json."""
        import json as _json
        try:
            with open(NEWS_BLACKOUT) as f:
                data = _json.load(f)
            return {entry["date"] for entry in data.get("events", [])}
        except (FileNotFoundError, KeyError, ValueError):
            return set()

    def _is_news_blackout(self, now: datetime) -> tuple:
        """Return (True, event_name) if today is a blackout day, else (False, '')."""
        import json as _json
        today = now.strftime("%Y-%m-%d")
        if today in self._blackout_dates:
            try:
                with open(NEWS_BLACKOUT) as f:
                    data = _json.load(f)
                for entry in data.get("events", []):
                    if entry["date"] == today:
                        return True, entry.get("event", "High-impact news")
            except Exception:
                pass
            return True, "High-impact news"
        return False, ""

    # -- Trade management (3-tier scale-out) -----------------------------------

    def _manage_open_trade(self, current_price: float) -> bool:
        """
        Check active position against TP1/TP2 and execute scale-outs.

        Returns True  = position still open, skip gate evaluation this cycle.
        Returns False = no active trade, proceed with gate evaluation.

        Scale-out plan:
          TP1 hit -> close 50% of position, move SL to entry (break-even)
          TP2 hit -> close 50% of remainder (25% of original), SL stays at BE
          TP3     -> runner, closes at EOD flatten or naturally at MT5 TP level
        """
        ts = self._trade_state
        if ts["ticket"] == 0:
            return False

        if not self.bridge.has_open_position():
            self.logger.info(
                f"[TRADE MGR] Position {ts['ticket']} no longer open. Resetting state."
            )
            self._trade_state = {
                "ticket": 0, "direction": "", "entry": 0.0, "sl": 0.0,
                "tp1": 0.0, "tp2": 0.0, "tp3": 0.0, "lots": 0.0,
                "tp1_done": False, "tp2_done": False,
            }
            self._active_ticket = 0
            return False

        direction = ts["direction"]
        is_bull   = direction == "BULLISH"

        # TP1: -2.0 SD -- close 50%, move SL to break-even
        if not ts["tp1_done"]:
            tp1_hit = (current_price >= ts["tp1"] if is_bull
                       else current_price <= ts["tp1"])
            if tp1_hit:
                lots_to_close = round(ts["lots"] * 0.50, 2)
                r1 = self.bridge.partial_close(ts["ticket"], lots_to_close, direction)
                r2 = self.bridge.move_sl_to_be(ts["ticket"], ts["entry"])
                self._trade_state["tp1_done"] = True
                self.logger.info(
                    f"[SCALE-OUT TP1] {direction} {self.symbol}  "
                    f"price={current_price:.4f}  tp1={ts['tp1']:.4f}  "
                    f"closed={lots_to_close} lots  SL->BE={ts['entry']:.4f}  "
                    f"close_ok={r1.success}  sl_ok={r2.success}"
                )

        # TP2: -2.5 SD -- close 50% of remaining 50% = 25% of original
        if ts["tp1_done"] and not ts["tp2_done"]:
            tp2_hit = (current_price >= ts["tp2"] if is_bull
                       else current_price <= ts["tp2"])
            if tp2_hit:
                lots_to_close = round(ts["lots"] * 0.25, 2)
                r3 = self.bridge.partial_close(ts["ticket"], lots_to_close, direction)
                self._trade_state["tp2_done"] = True
                self.logger.info(
                    f"[SCALE-OUT TP2] {direction} {self.symbol}  "
                    f"price={current_price:.4f}  tp2={ts['tp2']:.4f}  "
                    f"closed={lots_to_close} lots (25% runner remains)  "
                    f"close_ok={r3.success}"
                )

        return True

    # -- Gate helpers ----------------------------------------------------------

    def _gate_pass(self, n: int, desc: str, detail: str = "") -> bool:
        self.logger.log_gate_pass(n, desc, detail)
        return True

    def _gate_fail(self, n: int, desc: str, reason: str) -> bool:
        self.logger.log_gate_fail(n, desc, reason)
        return False

    # -- 10-Gate Evaluation Cycle ----------------------------------------------

    async def run_cycle(self) -> None:
        self._cycle_count += 1
        now = datetime.now(tz=EST)
        self.logger.info(
            f"Cycle {self._cycle_count:04d} | {now.strftime('%H:%M:%S')} EST | {self.symbol}"
        )

        # -- Data refresh ------------------------------------------------------
        d1, m5, m5c = self._load_data()
        if d1 is None or m5 is None:
            self.logger.warning("Data unavailable -- skipping cycle.")
            return
        if len(d1) < 60:
            self.logger.warning(f"Insufficient daily history ({len(d1)} bars < 60). Skip.")
            return

        current_price = float(m5["close"].iloc[-1])
        current_time  = m5.index[-1]
        if not hasattr(current_time, "tzinfo") or current_time.tzinfo is None:
            current_time = current_time.tz_localize("UTC").tz_convert(EST)

        # -- Auto-flatten check ------------------------------------------------
        if self.bridge.should_flatten_now():
            results = self.bridge.flatten_all(reason="15:50 EST auto-flatten")
            for r in results:
                self.logger.log_flatten(self.symbol, r.message)
            self._active_ticket = 0
            self._trade_state["ticket"] = 0
            return

        # -- Active trade management (3-tier scale-out) ------------------------
        # If a position is open, manage TP1/TP2 scale-outs before gate checks.
        # Returns True = still in a trade; skip new setup evaluation this cycle.
        if self._manage_open_trade(current_price):
            return

        # -- GATE 01: Killzone / Macro window ----------------------------------
        # 1a -- News blackout: block all trading on NFP/CPI/FOMC/BOE/ECB days
        blackout, blackout_event = self._is_news_blackout(now)
        if blackout:
            self._gate_fail(1, "Time Check",
                f"NEWS BLACKOUT -- {blackout_event}. No trading today.")
            return

        ts_state   = self.time_eng.get_market_state(now)
        in_window  = ts_state["is_tradable_window"]
        if not in_window:
            self._gate_fail(1, "Time Check",
                f"Outside killzone/macro. KZ={ts_state['killzone']}  "
                f"Macro={ts_state['macro_name'] or 'None'}")
            return
        self._gate_pass(1, "Time Check",
            f"KZ={ts_state['killzone']}  Silver={ts_state['is_silver_bullet']}  "
            f"Macro={ts_state['macro_name'] or 'None'}")

        # -- GATE 02: COT / Seasonality Bias -----------------------------------
        if self.manual_bias == "NEUTRAL":
            self._gate_fail(2, "Bias Check", "Manual bias set to NEUTRAL -- no directional conviction")
            return
        self._gate_pass(2, "Bias Check", f"Manual bias: {self.manual_bias}")
        direction = self.manual_bias

        # -- IPDA Engine (initialise/refresh once per day) ---------------------
        if self.ipda_eng is None:
            self.ipda_eng = IPDAEngine(d1)
        ipda_ctx  = self.ipda_eng.get_ipda_context(current_price, as_of=current_time)

        # -- Benchmark Engine --------------------------------------------------
        if self.bench_eng is None:
            self.bench_eng = BenchmarkEngine(m5, self.ipda_eng)
        bench = self.bench_eng.get_benchmark_state(current_time, current_price,
                                                    htf_bias=direction)
        inst_ctx = build_institutional_context(ipda_ctx, bench)

        # -- GATE 03: Benchmark / Midnight Open (PO3 alignment) ----------------
        if direction == "BULLISH" and not inst_ctx.get("long_allowed", False):
            self._gate_fail(3, "Benchmark Check",
                f"Bullish bias but price not below midnight open. "
                f"MO={bench.midnight_open}  Price={current_price:.2f}")
            return
        if direction == "BEARISH" and not inst_ctx.get("short_allowed", False):
            self._gate_fail(3, "Benchmark Check",
                f"Bearish bias but price not above midnight open. "
                f"MO={bench.midnight_open}  Price={current_price:.2f}")
            return
        self._gate_pass(3, "Benchmark Check",
            f"Midnight Open={bench.midnight_open}  RTH Open={bench.rth_open}")

        # -- GATE 04: IPDA Context ---------------------------------------------
        ipda_ok = (
            (direction == "BULLISH" and ipda_ctx.primary_state == "DISCOUNT") or
            (direction == "BEARISH" and ipda_ctx.primary_state == "PREMIUM")
        )
        if not ipda_ok:
            self._gate_fail(4, "IPDA Context",
                f"{direction} bias but 60d state is {ipda_ctx.primary_state}. "
                f"Nested: {ipda_ctx.nested_state}")
            return
        self._gate_pass(4, "IPDA Context", ipda_ctx.nested_state)

        # -- GATE 05: ERL Swept (Narrative / DOL) ------------------------------
        matrix = self.narrative.get_matrix_status(m5, current_price, current_time)
        erl_swept = any(e.is_swept for e in matrix.erl_levels)
        if not erl_swept:
            self._gate_fail(5, "Narrative",
                f"No ERL (old high/low) has been swept. DOL={matrix.dol_side}  "
                f"Score={matrix.hierarchy_score}/10. Waiting for Turtle Soup.")
            return
        swept_levels = [e.kind for e in matrix.erl_levels if e.is_swept]
        self._gate_pass(5, "Narrative",
            f"ERL swept: {swept_levels}  DOL={matrix.dol_side}/{matrix.dol_kind}")

        # -- GATE 06: SMT Divergence -------------------------------------------
        swing_lows  = matrix.active_arrays[0].bottom if matrix.active_arrays else None
        smt_swings  = [swing_lows] if swing_lows else []
        smt = None
        if m5c is not None:
            smt = self.confluence.check_smt(
                m5.iloc[-5:], m5c.iloc[-5:],
                pd_arrays=matrix.all_arrays,
                swing_levels=smt_swings,
            )
        if smt is None or not smt.is_valid:
            detail = f"SMT={smt.direction if smt else 'None'}  valid={smt.is_valid if smt else False}"
            self._gate_fail(6, "SMT Check",
                f"No valid SMT divergence between {self.symbol} and correlated asset. {detail}")
            return
        self._gate_pass(6, "SMT Check",
            f"SMT {smt.direction}  A={smt.asset_a_extreme:.2f}  B={smt.asset_b_extreme:.2f}  "
            f"at_sweep={smt.at_sweep}  at_array={smt.at_pd_array}")

        # -- GATE 07: MSS + Displacement ---------------------------------------
        struct = self.structure.get_structure(m5)
        if not struct["mss_confirmed"]:
            self._gate_fail(7, "Displacement",
                f"No displaced MSS. Score={struct['displacement_score']:.2f}x ATR "
                f"(need {self.cfg['disp_mult']}x). ATR={struct['current_atr']:.2f}")
            return
        if struct["mss_direction"] != direction:
            self._gate_fail(7, "Displacement",
                f"MSS direction ({struct['mss_direction']}) mismatches bias ({direction}).")
            return
        self._gate_pass(7, "Displacement",
            f"MSS {struct['mss_direction']}  score={struct['displacement_score']:.2f}x ATR")

        # -- GATE 08: PD Array -- Price in BPR or iFVG -------------------------
        active_arrays = matrix.all_arrays
        in_pd_zone = any(
            arr.kind in ("BPR", "FVG_BULL", "FVG_BEAR") and arr.contains(current_price)
            for arr in active_arrays
        )
        if not in_pd_zone:
            self._gate_fail(8, "PD Array",
                f"Price {current_price:.2f} not inside any BPR or FVG. "
                f"Primary array: {matrix.primary_pd_array.get('type')} "
                f"@ {matrix.primary_pd_array.get('level', 0):.2f}")
            return
        in_zone = [a for a in active_arrays
                   if a.kind in ("BPR", "FVG_BULL", "FVG_BEAR") and a.contains(current_price)]
        self._gate_pass(8, "PD Array",
            f"Price inside {in_zone[0].kind} "
            f"[{in_zone[0].bottom:.2f} - {in_zone[0].top:.2f}]")

        # -- Venom signature (entry zone + TP projections) ---------------------
        sig: SignatureStatus = self.venom.get_signature(
            m5, m5c if m5c is not None else m5,
            current_time,
            pd_arrays=active_arrays,
            inversions=matrix.inversion_levels,
            swing_levels=smt_swings,
        )

        if not sig.mss_confirmed or sig.venom_setup is None:
            self._gate_fail(7, "Venom Signature",
                "Venom model could not confirm setup (MSS or IBR sweep missing).")
            return

        v = sig.venom_setup

        # -- GATE 09: RRR Check (DOL >= 2:1 Reward-to-Risk) -------------------
        entry_price = v.entry_price or current_price
        sl_price    = v.sl_price
        tp1_price   = sig.tp_targets["tp1_sd2"]

        risk_pts   = abs(entry_price - sl_price)
        reward_pts = abs(entry_price - tp1_price)
        rrr        = reward_pts / risk_pts if risk_pts > 0 else 0.0

        if rrr < self.cfg["min_rrr"]:
            self._gate_fail(9, "RRR Check",
                f"RRR={rrr:.2f} is below minimum {self.cfg['min_rrr']}:1. "
                f"Entry={entry_price:.2f}  SL={sl_price:.2f}  TP1={tp1_price:.2f}")
            return
        self._gate_pass(9, "RRR Check", f"RRR={rrr:.2f}:1  TP1={tp1_price:.2f}")

        # -- GATE 10: Risk Check + Execution -----------------------------------
        acct   = self.bridge.get_account()
        equity = acct.equity
        sl_pts = abs(entry_price - sl_price)

        risk_dec = self.risk.evaluate(
            equity, sl_pts,
            tp1=tp1_price,
            tp2=sig.tp_targets["tp2_sd2.5"],
        )

        if risk_dec.status == STATUS_TERMINATE:
            self.logger.log_risk_terminate(equity, risk_dec.reason)
            return
        if not risk_dec.is_approved():
            self._gate_fail(10, "Execution", f"Risk vetoed: {risk_dec.reason}")
            return

        self._gate_pass(10, "Execution",
            f"Lot={risk_dec.lot_size:.2f}  Risk=${risk_dec.risk_amount:.2f}")

        # Over-trade guard
        if self.bridge.has_open_position() or self.bridge.has_pending_order():
            self.logger.warning("Active position or pending order exists. Skipping new entry.")
            return

        # -- Place the Limit Order ---------------------------------------------
        narrative = (
            f"ERL Sweep ({swept_levels}) + Judas Swing {sig.direction} above IBR "
            f"+ SMT {smt.direction} + MSS {struct['displacement_score']:.1f}x ATR "
            f"+ {sig.entry_type} entry + {ipda_ctx.nested_state}"
        )
        result = self.bridge.place_limit(
            direction=direction,
            entry_price=entry_price,
            sl_price=sl_price,
            tp_price=tp1_price,
            lot_size=risk_dec.lot_size,
            comment="ICT_VENOM_V2",
        )

        if result.success:
            self._active_ticket = result.ticket
            # -- Populate trade state for 3-tier scale-out management ----------
            self._trade_state = {
                "ticket":    result.ticket,
                "direction": direction,
                "entry":     entry_price,
                "sl":        sl_price,
                "tp1":       sig.tp_targets["tp1_sd2"],
                "tp2":       sig.tp_targets["tp2_sd2.5"],
                "tp3":       sig.tp_targets["tp3_sd4"],
                "lots":      risk_dec.lot_size,
                "tp1_done":  False,
                "tp2_done":  False,
            }
            self.logger.log_order_placed(
                symbol=self.symbol, direction=direction,
                entry=entry_price, sl=sl_price, tp1=tp1_price,
                lot=risk_dec.lot_size, entry_type=sig.entry_type,
                narrative=narrative,
            )
            self.logger.info(
                f"[TRADE MGR] Scale-out targets set -- "
                f"TP1={self._trade_state['tp1']:.4f} (50% close + SL to BE)  "
                f"TP2={self._trade_state['tp2']:.4f} (25% close)  "
                f"TP3={self._trade_state['tp3']:.4f} (runner)"
            )
        else:
            self.logger.critical(f"Order rejected by bridge: {result.message}")

    # -- Main Loop -------------------------------------------------------------

    async def run(self) -> None:
        """
        Async run loop. Executes run_cycle() every CYCLE_SECONDS.
        MT5 connection is kept alive between cycles.
        """
        self.bridge.connect()
        acct = self.bridge.get_account()
        self.risk.set_day_start(acct.equity)
        self.logger.log_session_start(self.symbol, acct.equity)

        self.logger.info(
            f"ICT-IPDA Framework V2.0 -- LIVE {'(SIMULATION)' if self.sim_mode else '(REAL)'}\n"
            f"Symbol: {self.symbol}  |  Bias: {self.manual_bias}  |  Cycle: {CYCLE_SECONDS}s\n"
            f"10 gates must pass simultaneously for any execution."
        )

        try:
            while True:
                cycle_start = time.monotonic()
                try:
                    await self.run_cycle()
                except Exception as e:
                    self.logger.log_cycle_error(str(e))
                    import traceback; traceback.print_exc()

                elapsed = time.monotonic() - cycle_start
                sleep_for = max(0.0, CYCLE_SECONDS - elapsed)
                await asyncio.sleep(sleep_for)

        except KeyboardInterrupt:
            self.logger.info("Keyboard interrupt -- shutting down gracefully.")
        finally:
            self.bridge.flatten_all(reason="Session terminated")
            acct_final = self.bridge.get_account()
            pnl = acct_final.equity - acct.equity
            self.logger.log_session_end(self.symbol, pnl)
            self.bridge.disconnect()


# -- Entry point ---------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="ICT-IPDA Framework V2.0")
    parser.add_argument("--symbol", default="NAS100",
                        choices=list(CONFIG.keys()),
                        help="Instrument to trade")
    parser.add_argument("--sim",    action="store_true",
                        help="Simulation mode -- no real orders")
    parser.add_argument("--bias",   default="BEARISH",
                        choices=["BULLISH", "BEARISH", "NEUTRAL"],
                        help="Manual COT/seasonality bias override")
    args = parser.parse_args()

    orch = ICTOrchestrator(
        symbol_key=args.symbol,
        sim_mode=args.sim,
        manual_bias=args.bias,
    )
    asyncio.run(orch.run())


if __name__ == "__main__":
    main()
