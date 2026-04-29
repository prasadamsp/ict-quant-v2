"""
risk_manager.py — Anti-Blowout Risk Shield for the Universal ICT-IPDA Framework V2.0.

Account currency: EUR (IC Markets / IBKR EUR accounts).
All equity, risk_amount, and safety floor values are in EUROS.

Enforces three hard rules before any capital is committed:
  1. Safety Floor  : Equity < €2,000 → STATUS_TERMINATE. No exceptions.
  2. Daily Drawdown: Day loss > 3%   → Global lock. Session over.
  3. Lot Sizing    : Volume = (Equity × 1%) / (SL_pips × pip_value_eur) rounded DOWN to 0.01.

Scale-out protocol (VenomModel25 alignment):
  TP1 (−2.0 SD): close 50% of position.
  TP2 (−2.5 SD): close a further 25%, move Stop to Break-Even.
  Remainder (25%): ride to TP3 (−4.0 SD) with SL at BE.

Note: scale-out requires lot_size ≥ 0.04 to produce tradable partials.
The €2,000 safety floor ensures sufficient lot size for partial exits.

pip_value_per_lot is in EUR. For NAS100 (USD instrument, EUR account):
  pip_value_eur ≈ pip_value_usd / EURUSD_rate
  e.g. at EURUSD 1.075: $1/pt/lot → €0.93/pt/lot
Update config/params.json pip_value_per_lot_eur when EURUSD shifts >2 big figures.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date
from typing import Optional


# ── Status Codes ───────────────────────────────────────────────────────────────

STATUS_APPROVED   = "APPROVED"
STATUS_TERMINATE  = "STATUS_TERMINATE"
STATUS_LOCKED     = "LOCKED"
STATUS_MIN_SIZE   = "MIN_SIZE_WARNING"


# ── Data Structures ────────────────────────────────────────────────────────────

@dataclass
class ScaleOutStep:
    price: float
    close_pct: float
    close_lots: float
    action: str         # e.g. "PARTIAL_CLOSE_50", "PARTIAL_CLOSE_25_MOVE_BE"
    move_sl_to_be: bool = False


@dataclass
class RiskDecision:
    status: str                          # one of STATUS_* constants above
    lot_size: float                      # computed volume (0 if blocked)
    risk_amount: float                   # EUR risk at full stop (equity × 1%)
    reason: str
    scale_out_plan: dict[str, ScaleOutStep] = field(default_factory=dict)

    def is_approved(self) -> bool:
        return self.status == STATUS_APPROVED

    def to_dict(self) -> dict:
        return {
            "status":     self.status,
            "lot_size":   self.lot_size,
            "risk_amount": self.risk_amount,
            "reason":     self.reason,
            "scale_out":  {k: vars(v) for k, v in self.scale_out_plan.items()},
        }


# ── RiskManager ────────────────────────────────────────────────────────────────

class RiskManager:
    """
    Anti-blowout risk shield.

    Args:
        pip_value_per_lot : $ value per pip per standard lot. Varies by instrument
                            and account currency. Default 1.0 (NAS100/US100 on IC Markets
                            USD account: 1 lot = $1 per point).
        risk_pct          : Fraction of equity to risk per trade. Default 0.01 (1%).
        max_daily_dd      : Max daily drawdown fraction before session lock. Default 0.03.
        safety_floor      : Minimum equity to allow trading. Default 2000.0.
        min_lot           : Broker minimum lot increment. Default 0.01 (IC Markets).
    """

    def __init__(
        self,
        pip_value_per_lot: float = 0.93,   # EUR/pt/lot for NAS100 on EUR account @ EURUSD 1.075
        risk_pct: float           = 0.01,
        max_daily_dd: float       = 0.03,
        safety_floor: float       = 2_000.0,   # €2,000 — minimum to support partial exits
        min_lot: float            = 0.01,
    ) -> None:
        self.pip_value     = pip_value_per_lot
        self.risk_pct      = risk_pct
        self.max_daily_dd  = max_daily_dd
        self.safety_floor  = safety_floor
        self.min_lot       = min_lot

        self._day_start_equity: Optional[float] = None
        self._today: Optional[date] = None
        self._global_lock: bool = False

    # ── Session Tracking ───────────────────────────────────────────────────────

    def set_day_start(self, equity: float, today: Optional[date] = None) -> None:
        """Call once at the start of each trading session."""
        self._day_start_equity = equity
        self._today = today
        self._global_lock = False

    def register_pnl(self, current_equity: float) -> None:
        """
        Update intraday P&L and trigger global lock if 3% drawdown is breached.
        Call after every closed trade.
        """
        if self._day_start_equity is None:
            return
        day_loss_pct = (self._day_start_equity - current_equity) / self._day_start_equity
        if day_loss_pct >= self.max_daily_dd:
            self._global_lock = True

    @property
    def is_locked(self) -> bool:
        return self._global_lock

    # ── Lot Sizing ─────────────────────────────────────────────────────────────

    def _calc_lot(self, equity: float, sl_pips: float) -> float:
        """
        1% risk formula, rounded DOWN to nearest min_lot increment.
        Volume = (equity × risk_pct) / (sl_pips × pip_value_per_lot)
        """
        if sl_pips <= 0 or self.pip_value <= 0:
            return 0.0
        raw = (equity * self.risk_pct) / (sl_pips * self.pip_value)
        return round(math.floor(raw / self.min_lot) * self.min_lot, 2)

    # ── Scale-Out Plan ─────────────────────────────────────────────────────────

    def _build_scale_out(
        self,
        lot_size: float,
        tp1: Optional[float],
        tp2: Optional[float],
    ) -> dict[str, ScaleOutStep]:
        """
        Build a three-tier scale-out plan.
        Requires lot_size ≥ 4 × min_lot so each partial is a tradable size.
        """
        if tp1 is None or tp2 is None:
            return {}
        if lot_size < 4 * self.min_lot:
            return {}    # too small to split — caller should log this

        lot_tp1 = round(math.floor(lot_size * 0.50 / self.min_lot) * self.min_lot, 2)
        lot_tp2 = round(math.floor(lot_size * 0.25 / self.min_lot) * self.min_lot, 2)
        lot_rem = round(lot_size - lot_tp1 - lot_tp2, 2)

        return {
            "tp1": ScaleOutStep(
                price=tp1, close_pct=0.50, close_lots=lot_tp1,
                action="PARTIAL_CLOSE_50",
            ),
            "tp2": ScaleOutStep(
                price=tp2, close_pct=0.25, close_lots=lot_tp2,
                action="PARTIAL_CLOSE_25_MOVE_BE", move_sl_to_be=True,
            ),
            "runner": ScaleOutStep(
                price=0.0, close_pct=0.25, close_lots=lot_rem,
                action="RUNNER_TO_TP3_AT_BE",
            ),
        }

    # ── Primary Interface ──────────────────────────────────────────────────────

    def evaluate(
        self,
        equity: float,
        sl_pips: float,
        day_pnl: float       = 0.0,
        tp1: Optional[float] = None,
        tp2: Optional[float] = None,
    ) -> RiskDecision:
        """
        Evaluate whether a new trade is permissible and compute position parameters.

        Args:
            equity   : Current account equity (USD).
            sl_pips  : Stop-loss distance in pips/points.
            day_pnl  : Net P&L for the current session (negative = loss).
            tp1      : Take-Profit 1 price (−2.0 SD level from VenomModel25).
            tp2      : Take-Profit 2 price (−2.5 SD level from VenomModel25).

        Returns:
            RiskDecision with status, lot_size, risk_amount, and scale_out_plan.
        """
        # ── Hard Gate 1: Safety Floor ──────────────────────────────────────────
        if equity < self.safety_floor:
            return RiskDecision(
                status=STATUS_TERMINATE, lot_size=0.0, risk_amount=0.0,
                reason=(
                    f"Equity €{equity:,.2f} is below the €{self.safety_floor:,.0f} safety floor. "
                    "Insufficient capital for partial exits. System halted."
                ),
            )

        # ── Hard Gate 2: Global Lock (daily drawdown) ──────────────────────────
        if self._global_lock:
            return RiskDecision(
                status=STATUS_LOCKED, lot_size=0.0, risk_amount=0.0,
                reason="Daily drawdown limit reached. Global lock active. No new positions.",
            )

        # Inline drawdown check in case register_pnl was not called
        if self._day_start_equity and self._day_start_equity > 0:
            live_dd = (self._day_start_equity - equity) / self._day_start_equity
            if live_dd >= self.max_daily_dd:
                self._global_lock = True
                return RiskDecision(
                    status=STATUS_LOCKED, lot_size=0.0, risk_amount=0.0,
                    reason=(
                        f"Session drawdown {live_dd:.2%} exceeds {self.max_daily_dd:.0%} limit. "
                        "Global lock triggered."
                    ),
                )

        # ── Lot Sizing ─────────────────────────────────────────────────────────
        lot = self._calc_lot(equity, sl_pips)
        risk_amt = round(sl_pips * self.pip_value * lot, 2)

        if lot < self.min_lot:
            return RiskDecision(
                status=STATUS_MIN_SIZE, lot_size=self.min_lot, risk_amount=risk_amt,
                reason=(
                    f"Computed lot {lot:.4f} below minimum {self.min_lot}. "
                    "SL too wide or equity too low for this setup."
                ),
            )

        # ── Scale-Out Plan ─────────────────────────────────────────────────────
        scale_out = self._build_scale_out(lot, tp1, tp2)

        scale_note = (
            "Scale-out plan built (3 tiers)." if scale_out
            else f"Lot {lot:.2f} too small for partials — single exit only."
        )

        return RiskDecision(
            status=STATUS_APPROVED,
            lot_size=lot,
            risk_amount=risk_amt,
            reason=f"Risk validated. 1% = €{risk_amt:.2f} at {sl_pips} pips SL. {scale_note}",
            scale_out_plan=scale_out,
        )


# ── Smoke test ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    rm = RiskManager(pip_value_per_lot=0.93)   # NAS100 on IC Markets EUR account @ EURUSD 1.075

    scenarios = [
        ("Below floor",       1_500.0, 50, 0.0,    None,      None),
        ("Healthy account",   5_000.0, 50, 0.0,    17825.0,   17747.5),
        ("Large equity",     25_000.0, 40, 0.0,    17825.0,   17747.5),
        ("Day loss 4%",       5_000.0, 50, -200.0, None,      None),
        ("Wide SL 200pts",    5_000.0, 200, 0.0,   None,      None),
    ]

    # Simulate a day-loss scenario for row 3
    rm.set_day_start(5_000.0)

    print(f"\n{'='*70}")
    print(f"  RiskManager — Anti-Blowout Audit")
    print(f"{'='*70}")

    for label, equity, sl, day_pnl, tp1, tp2 in scenarios:
        if "Day loss" in label:
            rm.set_day_start(5_200.0)   # equity was higher at session open
        decision = rm.evaluate(equity, sl, day_pnl, tp1, tp2)
        print(f"\n  [{label}]")
        print(f"    Equity=€{equity:>8,.2f}  SL={sl:>4} pips  Day P&L=€{day_pnl:>+8.2f}")
        print(f"    Status:    {decision.status}")
        print(f"    Lot size:  {decision.lot_size:.2f}")
        print(f"    Risk €:    {decision.risk_amount:.2f}")
        print(f"    Reason:    {decision.reason}")
        if decision.scale_out_plan:
            so = decision.scale_out_plan
            print(f"    Scale-out: TP1 → close {so['tp1'].close_lots} lots @ {so['tp1'].price}")
            print(f"               TP2 → close {so['tp2'].close_lots} lots @ {so['tp2'].price} + move SL to BE")
            print(f"               Run → {so['runner'].close_lots} lots to TP3 at BE")

    print(f"\n  ✓ RiskManager audit complete.\n")
