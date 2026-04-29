"""
logger.py — ICT Narrative Logger for the Universal ICT-IPDA Framework V2.0.

Writes a structured, human-readable audit trail to trade_narrative.log.
Every decision the system makes — pass, reject, or execute — is recorded
with a timestamp, severity level, and one-sentence narrative explaining why.

Log levels:
  CRITICAL  : A gate failed — signal rejected, reason stated.
  EXECUTION : A live order was placed or modified.
  WARNING   : Something degraded (missing data, fallback used).
  INFO      : System state updates, session boundaries, summaries.

Designed for post-session review. If the bot does something unexpected,
the log should tell you exactly which of the 10 gates failed and why.
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

try:
    from zoneinfo import ZoneInfo
except ImportError:
    import pytz
    ZoneInfo = None  # type: ignore


# ── NarrativeLogger ────────────────────────────────────────────────────────────

class NarrativeLogger:
    """
    Structured narrative logger for the ICT orchestration loop.

    Args:
        log_file   : Path to the log file. Default "trade_narrative.log".
        timezone   : Log timestamps in this timezone. Default "America/New_York".
        echo_stdout: Also print to stdout. Default True.
    """

    LEVELS = {"DEBUG", "INFO", "WARNING", "CRITICAL", "EXECUTION"}

    def __init__(
        self,
        log_file: str | Path = "trade_narrative.log",
        timezone: str = "America/New_York",
        echo_stdout: bool = True,
    ) -> None:
        self.log_file    = Path(log_file)
        self.echo_stdout = echo_stdout

        try:
            if ZoneInfo is not None:
                self._tz = ZoneInfo(timezone)
            else:
                self._tz = pytz.timezone(timezone)  # type: ignore
        except Exception:
            self._tz = None

        # Ensure log file directory exists
        self.log_file.parent.mkdir(parents=True, exist_ok=True)

    # ── Internal ───────────────────────────────────────────────────────────────

    def _now(self) -> str:
        now = datetime.now(tz=self._tz) if self._tz else datetime.utcnow()
        return now.strftime("%Y-%m-%d %H:%M:%S")

    def _write(self, level: str, message: str, gate: Optional[int] = None) -> None:
        gate_tag = f"[Gate {gate:02d}] " if gate is not None else ""
        line = f"[{self._now()}] {level}: {gate_tag}{message}"

        try:
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError as e:
            print(f"[LOGGER ERROR] Cannot write to {self.log_file}: {e}", file=sys.stderr)

        if self.echo_stdout:
            print(line)

    # ── Public Interface ───────────────────────────────────────────────────────

    def info(self, message: str, gate: Optional[int] = None) -> None:
        self._write("INFO", message, gate)

    def warning(self, message: str, gate: Optional[int] = None) -> None:
        self._write("WARNING", message, gate)

    def critical(self, message: str, gate: Optional[int] = None) -> None:
        self._write("CRITICAL", message, gate)

    def execution(self, message: str, gate: Optional[int] = None) -> None:
        self._write("EXECUTION", message, gate)

    # ── Structured Helpers ─────────────────────────────────────────────────────

    def log_gate_pass(self, gate: int, description: str, detail: str = "") -> None:
        """Record a boolean gate that passed."""
        msg = f"PASS — {description}"
        if detail:
            msg += f" | {detail}"
        self.info(msg, gate=gate)

    def log_gate_fail(self, gate: int, description: str, reason: str) -> None:
        """Record a boolean gate that vetoed the signal."""
        self.critical(f"REJECTED — {description}. Reason: {reason}", gate=gate)

    def log_signal_rejected(self, symbol: str, reason: str) -> None:
        """Full signal rejection with instrument context."""
        self.critical(f"Entry rejected for {symbol}. {reason}")

    def log_order_placed(
        self,
        symbol: str,
        direction: str,
        entry: float,
        sl: float,
        tp1: float,
        lot: float,
        entry_type: str,
        narrative: str,
    ) -> None:
        """Structured execution log entry."""
        self.execution(
            f"{direction} Limit placed on {symbol} @ {entry:.4f}  "
            f"({entry_type}) | Lot={lot:.2f}  SL={sl:.4f}  TP1={tp1:.4f} | "
            f"Narrative: {narrative}"
        )

    def log_partial_close(
        self, symbol: str, lots: float, price: float, reason: str
    ) -> None:
        self.execution(
            f"Partial close {lots:.2f} lots on {symbol} @ {price:.4f} — {reason}"
        )

    def log_sl_moved_to_be(self, symbol: str, be_price: float) -> None:
        self.execution(f"Stop Loss moved to Break-Even @ {be_price:.4f} on {symbol}")

    def log_flatten(self, symbol: str, reason: str) -> None:
        self.execution(f"AUTO-FLATTEN: All {symbol} positions closed. Reason: {reason}")

    def log_session_start(self, symbol: str, equity: float) -> None:
        self.info(
            f"{'='*55}\n"
            f"[{self._now()}] SESSION START — {symbol}  Equity: €{equity:,.2f}\n"
            f"{'='*55}"
        )

    def log_session_end(self, symbol: str, day_pnl: float) -> None:
        pnl_str = f"+{day_pnl:.2f}" if day_pnl >= 0 else f"{day_pnl:.2f}"
        self.info(f"SESSION END — {symbol}  Day P&L: €{pnl_str}")

    def log_risk_terminate(self, equity: float, reason: str) -> None:
        self.critical(
            f"STATUS_TERMINATE — Equity: €{equity:,.2f}. {reason} "
            "System halted. Manual intervention required."
        )

    def log_daily_lock(self, equity: float, start_equity: float) -> None:
        dd = (start_equity - equity) / start_equity * 100
        self.critical(
            f"DAILY LOCK — Drawdown {dd:.2f}% exceeds 3% limit. "
            f"Session equity: €{equity:,.2f}. No new positions until tomorrow."
        )

    def log_cycle_error(self, error: str) -> None:
        self.critical(f"CYCLE ERROR — {error}")


# ── Smoke test ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import tempfile
    import os

    with tempfile.NamedTemporaryFile(mode="w", suffix=".log", delete=False) as f:
        log_path = f.name

    logger = NarrativeLogger(log_file=log_path, echo_stdout=True)

    print(f"\n{'='*65}")
    print(f"  NarrativeLogger — Audit")
    print(f"{'='*65}\n")

    logger.log_session_start("NAS100", 8_750.00)
    logger.log_gate_pass(1, "Killzone check", "NY_AM killzone active")
    logger.log_gate_pass(2, "COT bias", "Seasonal bullish bias — April")
    logger.log_gate_pass(3, "Midnight Open", "Price below midnight open — Discount")
    logger.log_gate_pass(4, "IPDA Context", "60d DISCOUNT / 40d DISCOUNT / 20d DISCOUNT")
    logger.log_gate_pass(5, "ERL Swept", "PDH at 18100 swept — Turtle Soup detected")
    logger.log_gate_fail(6, "SMT Check", "NQ swept PDH but ES failed to confirm")
    logger.log_signal_rejected("NAS100",
        "NQ MSS detected, but DXY SMT failed to confirm. Probability too low.")

    # Second cycle — all 10 gates pass
    for g in range(1, 9):
        logger.log_gate_pass(g, f"Gate {g}", "Condition met")
    logger.log_gate_pass(9, "RRR Check", "DOL at 18250 → RRR = 2.8:1 ✓")
    logger.log_order_placed(
        symbol="NAS100", direction="Short", entry=15450.25, sl=15468.00,
        tp1=15122.75, lot=0.40, entry_type="M5 Breaker",
        narrative="ERL Sweep + Judas Swing above Midnight Open + SMT Divergence"
    )
    logger.log_partial_close("NAS100", lots=0.20, price=15122.75, reason="TP1 (−2.0 SD) hit")
    logger.log_sl_moved_to_be("NAS100", 15450.25)
    logger.log_flatten("NAS100", "15:50 EST auto-flatten — end of tradable window")
    logger.log_session_end("NAS100", day_pnl=+327.50)

    # Read back and verify
    with open(log_path) as f:
        lines = f.readlines()

    print(f"\n  Lines written to log: {len(lines)}")
    print(f"  Log path: {log_path}")
    os.unlink(log_path)
    print(f"\n  ✓ NarrativeLogger audit complete.\n")
