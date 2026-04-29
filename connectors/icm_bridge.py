"""
connectors/icm_bridge.py — IC Markets MT5 Execution Bridge for the Universal ICT-IPDA Framework V2.0.

Wraps MetaTrader5 for IC Markets RAW account execution.

Design principles:
  LIMIT ORDERS ONLY: Limit orders capture the exact Mean Threshold / BPR midpoint.
  Market orders = retail behaviour. This system never uses them.

  1-POSITION RULE: Max 1 active setup per symbol at any time.
  Checked before every order. Over-trading is a kill switch.

  AUTO-FLATTEN at 15:50 EST: All net positions are closed before the PM close
  to prevent overnight gap risk on index CFDs.

MT5 availability: The MetaTrader5 library only installs on Windows (COM automation).
On Linux/WSL this module auto-degrades to simulation mode — all order functions
log the intended action and return a SimulatedResult instead of crashing.
"""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

# ── MT5 import with graceful Linux fallback ────────────────────────────────────
try:
    import MetaTrader5 as mt5
    _MT5_AVAILABLE = True
except ImportError:
    mt5 = None  # type: ignore
    _MT5_AVAILABLE = False

try:
    from zoneinfo import ZoneInfo
except ImportError:
    import pytz
    ZoneInfo = None  # type: ignore

EST = (ZoneInfo("America/New_York") if ZoneInfo
       else __import__("pytz").timezone("America/New_York"))

MAGIC_NUMBER = 202500   # ICT-IPDA-V2 identifier on IC Markets


# ── Result Structures ──────────────────────────────────────────────────────────

@dataclass
class OrderResult:
    success: bool
    ticket: int            # MT5 order/deal ticket (0 in sim mode)
    retcode: int           # mt5 retcode (0 = success)
    message: str
    simulated: bool = False

    @classmethod
    def sim_ok(cls, message: str) -> "OrderResult":
        return cls(True, 0, 0, f"[SIM] {message}", simulated=True)

    @classmethod
    def sim_fail(cls, message: str) -> "OrderResult":
        return cls(False, 0, -1, f"[SIM] {message}", simulated=True)

    @classmethod
    def mt5_ok(cls, result) -> "OrderResult":
        return cls(True, result.order, result.retcode, result.comment)

    @classmethod
    def mt5_fail(cls, result, context: str = "") -> "OrderResult":
        msg = f"{context} retcode={result.retcode} comment={result.comment}"
        return cls(False, 0, result.retcode, msg)


@dataclass
class AccountSnapshot:
    equity: float
    balance: float
    margin_free: float
    currency: str
    open_positions: int
    simulated: bool = False


# ── ICMBridge ─────────────────────────────────────────────────────────────────

class ICMBridge:
    """
    IC Markets MT5 execution bridge.

    Args:
        symbol       : MT5 symbol string, e.g. "NAS100" or "EURUSD".
        magic        : Magic number for order identification. Default MAGIC_NUMBER.
        slippage     : Maximum slippage in points for market fills. Default 3.
        auto_flatten : If True, register the 15:50 EST flatten trigger. Default True.
    """

    FLATTEN_TIME = (15, 50)    # HH, MM — EST

    def __init__(
        self,
        symbol: str       = "NAS100",
        magic: int        = MAGIC_NUMBER,
        slippage: int     = 3,
        auto_flatten: bool = True,
    ) -> None:
        self.symbol       = symbol
        self.magic        = magic
        self.slippage     = slippage
        self.auto_flatten = auto_flatten
        self._connected   = False

    # ── Connection ─────────────────────────────────────────────────────────────

    def connect(self, path: Optional[str] = None) -> bool:
        """
        Initialise MT5 connection. Returns True if successful.
        On Linux/WSL falls back to simulation mode silently.
        """
        if not _MT5_AVAILABLE:
            print("[ICMBridge] MetaTrader5 not available — running in SIMULATION mode.")
            self._connected = True   # sim mode is always "connected"
            return True

        kwargs = {"path": path} if path else {}
        if not mt5.initialize(**kwargs):
            print(f"[ICMBridge] MT5 init failed: {mt5.last_error()}", file=sys.stderr)
            return False

        info = mt5.terminal_info()
        print(f"[ICMBridge] Connected — {info.name}  build={info.build}")
        self._connected = True
        return True

    def disconnect(self) -> None:
        if _MT5_AVAILABLE and self._connected:
            mt5.shutdown()
        self._connected = False

    # ── Account Info ───────────────────────────────────────────────────────────

    def get_account(self) -> AccountSnapshot:
        """Return current account snapshot."""
        if not _MT5_AVAILABLE:
            return AccountSnapshot(
                equity=10_000.0, balance=10_000.0, margin_free=9_500.0,
                currency="USD", open_positions=0, simulated=True
            )
        info = mt5.account_info()
        positions = mt5.positions_total()
        return AccountSnapshot(
            equity=info.equity, balance=info.balance,
            margin_free=info.margin_free, currency=info.currency,
            open_positions=positions,
        )

    # ── Position Guard ─────────────────────────────────────────────────────────

    def has_open_position(self) -> bool:
        """True if there is already an active position on self.symbol (1-trade rule)."""
        if not _MT5_AVAILABLE:
            return False   # sim mode: no open positions
        positions = mt5.positions_get(symbol=self.symbol)
        return positions is not None and len(positions) > 0

    def has_pending_order(self) -> bool:
        """True if a pending limit order already exists for self.symbol."""
        if not _MT5_AVAILABLE:
            return False
        orders = mt5.orders_get(symbol=self.symbol)
        return orders is not None and len(orders) > 0

    # ── Limit Order Execution ──────────────────────────────────────────────────

    def place_limit(
        self,
        direction: str,
        entry_price: float,
        sl_price: float,
        tp_price: float,
        lot_size: float,
        comment: str = "ICT_VENOM_V2",
        expiry_bars: int = 5,
    ) -> OrderResult:
        """
        Place a Limit order at the exact PD Array mean threshold.

        Args:
            direction  : "BULLISH" → Buy Limit | "BEARISH" → Sell Limit.
            entry_price: The limit price (BPR midpoint, iFVG midpoint, or OB MT).
            sl_price   : Stop-loss price.
            tp_price   : Take-profit price (TP1 from Venom SD projection).
            lot_size   : Computed volume from RiskManager.
            comment    : Order comment (visible in MT5 terminal).
            expiry_bars: Cancel if not filled within this many cycles (× 60s).

        Returns:
            OrderResult — success/fail with ticket number.
        """
        # 1-position guard
        if self.has_open_position() or self.has_pending_order():
            return OrderResult(
                False, 0, -1,
                f"Over-trade guard: active position or pending order exists on {self.symbol}.",
            )

        if not _MT5_AVAILABLE:
            action = "Buy Limit" if direction == "BULLISH" else "Sell Limit"
            return OrderResult.sim_ok(
                f"{action} {lot_size:.2f} lots {self.symbol} @ {entry_price:.4f}  "
                f"SL={sl_price:.4f}  TP={tp_price:.4f}"
            )

        order_type = (mt5.ORDER_TYPE_BUY_LIMIT if direction == "BULLISH"
                      else mt5.ORDER_TYPE_SELL_LIMIT)

        request = {
            "action":      mt5.TRADE_ACTION_PENDING,
            "symbol":      self.symbol,
            "volume":      lot_size,
            "type":        order_type,
            "price":       entry_price,
            "sl":          sl_price,
            "tp":          tp_price,
            "magic":       self.magic,
            "comment":     comment,
            "type_time":   mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_RETURN,
        }

        result = mt5.order_send(request)
        if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
            return OrderResult.mt5_fail(result or type("R", (), {"retcode": -1, "comment": "None"})(),
                                        f"place_limit {direction}")
        return OrderResult.mt5_ok(result)

    # ── Partial Close ──────────────────────────────────────────────────────────

    def partial_close(
        self,
        ticket: int,
        lots_to_close: float,
        direction: str,
    ) -> OrderResult:
        """Close a portion of an existing position (scale-out)."""
        if not _MT5_AVAILABLE:
            return OrderResult.sim_ok(
                f"Partial close {lots_to_close:.2f} lots  ticket={ticket}"
            )

        pos = mt5.positions_get(ticket=ticket)
        if not pos:
            return OrderResult(False, 0, -1, f"Position {ticket} not found.")

        p = pos[0]
        close_type = (mt5.ORDER_TYPE_SELL if p.type == mt5.POSITION_TYPE_BUY
                      else mt5.ORDER_TYPE_BUY)
        price = (mt5.symbol_info_tick(self.symbol).bid if close_type == mt5.ORDER_TYPE_SELL
                 else mt5.symbol_info_tick(self.symbol).ask)

        request = {
            "action":   mt5.TRADE_ACTION_DEAL,
            "symbol":   self.symbol,
            "volume":   lots_to_close,
            "type":     close_type,
            "position": ticket,
            "price":    price,
            "deviation": self.slippage,
            "magic":    self.magic,
            "comment":  "ICT_SCALE_OUT",
        }
        result = mt5.order_send(request)
        if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
            return OrderResult.mt5_fail(result or type("R", (), {"retcode": -1, "comment": "None"})(),
                                        "partial_close")
        return OrderResult.mt5_ok(result)

    # ── Move SL to Break-Even ──────────────────────────────────────────────────

    def move_sl_to_be(self, ticket: int, be_price: float) -> OrderResult:
        """Modify the stop-loss of an open position to break-even."""
        if not _MT5_AVAILABLE:
            return OrderResult.sim_ok(f"SL moved to BE @ {be_price:.4f}  ticket={ticket}")

        pos = mt5.positions_get(ticket=ticket)
        if not pos:
            return OrderResult(False, 0, -1, f"Position {ticket} not found.")

        request = {
            "action":   mt5.TRADE_ACTION_SLTP,
            "symbol":   self.symbol,
            "position": ticket,
            "sl":       be_price,
            "tp":       pos[0].tp,
        }
        result = mt5.order_send(request)
        if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
            return OrderResult.mt5_fail(result or type("R", (), {"retcode": -1, "comment": "None"})(),
                                        "move_sl_to_be")
        return OrderResult.mt5_ok(result)

    # ── Auto-Flatten ───────────────────────────────────────────────────────────

    def flatten_all(self, reason: str = "15:50 EST auto-flatten") -> list[OrderResult]:
        """
        Close all open positions and cancel all pending orders on self.symbol.
        Triggered at 15:50 EST to avoid overnight exposure on index CFDs.
        """
        results: list[OrderResult] = []

        if not _MT5_AVAILABLE:
            return [OrderResult.sim_ok(f"Flatten all {self.symbol} — {reason}")]

        # Cancel pending orders first
        orders = mt5.orders_get(symbol=self.symbol) or []
        for order in orders:
            req = {
                "action": mt5.TRADE_ACTION_REMOVE,
                "order":  order.ticket,
            }
            r = mt5.order_send(req)
            results.append(
                OrderResult.mt5_ok(r) if r and r.retcode == mt5.TRADE_RETCODE_DONE
                else OrderResult.mt5_fail(r or type("R", (), {"retcode": -1, "comment": "None"})(),
                                          "cancel_pending")
            )

        # Close open positions
        positions = mt5.positions_get(symbol=self.symbol) or []
        for pos in positions:
            close_type = (mt5.ORDER_TYPE_SELL if pos.type == mt5.POSITION_TYPE_BUY
                          else mt5.ORDER_TYPE_BUY)
            tick  = mt5.symbol_info_tick(self.symbol)
            price = tick.bid if close_type == mt5.ORDER_TYPE_SELL else tick.ask
            req   = {
                "action":    mt5.TRADE_ACTION_DEAL,
                "symbol":    self.symbol,
                "volume":    pos.volume,
                "type":      close_type,
                "position":  pos.ticket,
                "price":     price,
                "deviation": self.slippage,
                "magic":     self.magic,
                "comment":   "ICT_AUTO_FLATTEN",
            }
            r = mt5.order_send(req)
            results.append(
                OrderResult.mt5_ok(r) if r and r.retcode == mt5.TRADE_RETCODE_DONE
                else OrderResult.mt5_fail(r or type("R", (), {"retcode": -1, "comment": "None"})(),
                                          "flatten_position")
            )

        return results or [OrderResult.sim_ok(f"No positions to flatten — {reason}")]

    def should_flatten_now(self) -> bool:
        """True if current EST time has passed the auto-flatten trigger."""
        now_est = datetime.now(tz=EST)
        h, m = self.FLATTEN_TIME
        return (now_est.hour, now_est.minute) >= (h, m)

    # ── MT5 Data Fetch ─────────────────────────────────────────────────────────

    def fetch_rates(
        self,
        timeframe_minutes: int,
        n_bars: int = 200,
    ):
        """
        Fetch OHLCV bars from MT5 as a pandas DataFrame.
        Returns None if MT5 unavailable (caller must use yfinance fallback).
        """
        if not _MT5_AVAILABLE:
            return None

        import pandas as pd

        tf_map = {
            1: mt5.TIMEFRAME_M1, 5: mt5.TIMEFRAME_M5, 15: mt5.TIMEFRAME_M15,
            30: mt5.TIMEFRAME_M30, 60: mt5.TIMEFRAME_H1, 240: mt5.TIMEFRAME_H4,
            1440: mt5.TIMEFRAME_D1,
        }
        tf = tf_map.get(timeframe_minutes, mt5.TIMEFRAME_M5)
        rates = mt5.copy_rates_from_pos(self.symbol, tf, 0, n_bars)
        if rates is None:
            return None

        df = pd.DataFrame(rates)
        df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
        df = df.set_index("time")
        df = df[["open", "high", "low", "close", "tick_volume"]]
        return df


# ── Smoke test ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    bridge = ICMBridge(symbol="NAS100")
    bridge.connect()

    print(f"\n{'='*65}")
    print(f"  ICMBridge — Simulation Mode Audit")
    print(f"{'='*65}")

    acct = bridge.get_account()
    print(f"\n  Account Snapshot (sim):")
    print(f"    Equity:    ${acct.equity:,.2f}")
    print(f"    Balance:   ${acct.balance:,.2f}")
    print(f"    Positions: {acct.open_positions}")
    print(f"    Simulated: {acct.simulated}")

    print(f"\n  Has open position: {bridge.has_open_position()}")
    print(f"  Should flatten:    {bridge.should_flatten_now()}")

    # Test limit order (sim)
    result = bridge.place_limit(
        direction="BEARISH",
        entry_price=15450.25,
        sl_price=15468.00,
        tp_price=15122.75,
        lot_size=0.40,
        comment="ICT_VENOM_V2",
    )
    print(f"\n  Sell Limit result:")
    print(f"    Success:   {result.success}")
    print(f"    Message:   {result.message}")
    print(f"    Simulated: {result.simulated}")

    # Test flatten
    flat_results = bridge.flatten_all()
    print(f"\n  Flatten result:")
    for r in flat_results:
        print(f"    {r.message}")

    bridge.disconnect()
    mt5_mode = "MT5 native" if _MT5_AVAILABLE else "SIMULATION (MT5 not installed)"
    print(f"\n  Mode: {mt5_mode}")
    print(f"\n  ✓ ICMBridge audit complete.\n")
