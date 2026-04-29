"""
diagnostic_run.py — Detailed gate rejection breakdown for problematic backtest runs.

Runs the 4 failing combinations and prints full gate-by-gate rejection counts
so we can identify exactly which filter is too tight.

Usage:
    python backtest/diagnostic_run.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from backtest.runner      import ICTBacktest
from backtest.data_loader import load_m5, load_daily, load_correlated, align_bars

DATA = ROOT / "backtest" / "data"

RUNS = [
    # instrument, bias, m5_csv, d1_csv, corr_csv_or_None
    ("GBPUSD", "BULLISH", "GBPUSD_M5.csv", "GBPUSD_D1.csv", "EURUSD_M5.csv"),
    ("GBPUSD", "BEARISH", "GBPUSD_M5.csv", "GBPUSD_D1.csv", "EURUSD_M5.csv"),
    ("XAUUSD", "BULLISH", "XAUUSD_M5.csv", "XAUUSD_D1.csv", None),
    ("XAUUSD", "BEARISH", "XAUUSD_M5.csv", "XAUUSD_D1.csv", None),
    ("USDJPY", "BULLISH", "USDJPY_M5.csv", "USDJPY_D1.csv", None),
    ("USDJPY", "BEARISH", "USDJPY_M5.csv", "USDJPY_D1.csv", None),
    ("US30",   "BULLISH", "US30_M5.csv",   "US30_D1.csv",   None),
    ("US30",   "BEARISH", "US30_M5.csv",   "US30_D1.csv",   None),
]


def run_one(instrument, bias, m5_file, d1_file, corr_file):
    m5    = load_m5(csv_path=DATA / m5_file)
    daily = load_daily(yf_ticker="", csv_path=DATA / d1_file)
    corr  = load_correlated(yf_ticker="", csv_path=DATA / corr_file) if corr_file else None

    if corr is not None:
        m5, corr = align_bars(m5, corr)

    print(f"\n{'='*60}")
    print(f"  {instrument}  {bias}")
    print(f"  M5 bars: {len(m5):,}   Daily bars: {len(daily)}")
    print(f"{'='*60}")

    t0  = time.time()
    eng = ICTBacktest(instrument=instrument, bias=bias, start_equity=5_000.0, strict_smt=False)
    r   = eng.run(m5, daily, corr)
    elapsed = time.time() - t0

    r.print_summary()

    total_bars = len(m5) - 100  # bars evaluated (after LOOKBACK)
    total_rej  = sum(r.gate_rejections.values())
    passed     = total_bars - total_rej

    print(f"  Bars evaluated : {total_bars:,}")
    print(f"  Total rejected : {total_rej:,}  ({100*total_rej/total_bars:.1f}%)")
    print(f"  Passed all 10  : {passed:,}  ({100*passed/total_bars:.1f}%)")
    print(f"  Elapsed        : {elapsed:.0f}s")

    print(f"\n  Gate rejection breakdown:")
    for gate in range(1, 11):
        count = r.gate_rejections.get(gate, 0)
        if count:
            pct = 100 * count / total_bars
            bar = "#" * int(pct / 2)
            print(f"    G{gate:02d}: {count:6,} ({pct:5.1f}%)  {bar}")


if __name__ == "__main__":
    print("ICT Backtest Diagnostic — full gate rejection breakdown")
    print("="*60)

    for inst, bias, m5f, d1f, corrf in RUNS:
        try:
            run_one(inst, bias, m5f, d1f, corrf)
        except Exception as e:
            print(f"\nERROR {inst} {bias}: {e}")

    print("\n\nDone.")
