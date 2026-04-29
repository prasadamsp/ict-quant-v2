"""
run_full_backtest.py — Full 4-year ICT backtest across all instruments and biases.
Saves results to backtest/results/full_backtest_results.json and a trade log CSV.

Usage:
    python backtest/run_full_backtest.py
    python backtest/run_full_backtest.py --instruments XAUUSD US30 GBPUSD
    python backtest/run_full_backtest.py --equity 10000
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import pandas as pd

from backtest.runner import ICTBacktest
from backtest.data_loader import load_m5, load_daily, load_correlated, align_bars

DATA    = ROOT / "backtest" / "data"
OUT_DIR = ROOT / "backtest" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Run config ─────────────────────────────────────────────────────────────────
RUNS = [
    # (instrument, bias, m5_csv, d1_csv, corr_csv_or_None)
    ("XAUUSD", "BULLISH", "XAUUSD_M5.csv", "XAUUSD_D1.csv", None),
    ("XAUUSD", "BEARISH", "XAUUSD_M5.csv", "XAUUSD_D1.csv", None),
    ("US30",   "BULLISH", "US30_M5.csv",   "US30_D1.csv",   None),
    ("US30",   "BEARISH", "US30_M5.csv",   "US30_D1.csv",   None),
    ("GBPUSD", "BULLISH", "GBPUSD_M5.csv", "GBPUSD_D1.csv", "EURUSD_M5.csv"),
    ("GBPUSD", "BEARISH", "GBPUSD_M5.csv", "GBPUSD_D1.csv", "EURUSD_M5.csv"),
    ("EURUSD", "BULLISH", "EURUSD_M5.csv", "EURUSD_D1.csv", None),
    ("EURUSD", "BEARISH", "EURUSD_M5.csv", "EURUSD_D1.csv", None),
    ("USDJPY", "BULLISH", "USDJPY_M5.csv", "USDJPY_D1.csv", None),
    ("USDJPY", "BEARISH", "USDJPY_M5.csv", "USDJPY_D1.csv", None),
]

def run_one(inst, bias, m5f, d1f, corrf, equity=5_000.0, strict_smt=False):
    m5    = load_m5(csv_path=DATA / m5f)
    daily = load_daily(yf_ticker="", csv_path=DATA / d1f)
    corr  = load_correlated(yf_ticker="", csv_path=DATA / corrf) if corrf else None
    if corr is not None:
        m5, corr = align_bars(m5, corr)

    date_from = str(m5.index[0].date())
    date_to   = str(m5.index[-1].date())
    n_bars    = len(m5)

    print(f"\n  [{inst} {bias}]  {n_bars:,} bars  {date_from} → {date_to}")
    sys.stdout.flush()

    t0  = time.time()
    eng = ICTBacktest(instrument=inst, bias=bias, start_equity=equity,
                      strict_smt=strict_smt)
    r   = eng.run(m5, daily, corr)
    elapsed = time.time() - t0

    total_bars = n_bars - 100
    total_rej  = sum(r.gate_rejections.values())

    print(f"  → {r.total_trades} trades  WR={r.win_rate:.0%}  "
          f"P&L=€{r.total_pnl:+,.2f}  PF={r.profit_factor:.2f}  ({elapsed:.0f}s)")
    sys.stdout.flush()

    # Build serialisable result dict
    exits = dict(Counter(t.exit_reason for t in r.trades))
    result = {
        "instrument":    inst,
        "bias":          bias,
        "date_from":     date_from,
        "date_to":       date_to,
        "n_m5_bars":     n_bars,
        "start_equity":  r.start_equity,
        "end_equity":    round(r.end_equity, 2),
        "total_trades":  r.total_trades,
        "wins":          r.wins,
        "losses":        r.total_trades - r.wins,
        "win_rate":      round(r.win_rate, 4),
        "total_pnl":     round(r.total_pnl, 2),
        "max_drawdown":  round(r.max_drawdown, 4),
        "avg_win":       round(r.avg_win_eur, 2),
        "avg_loss":      round(r.avg_loss_eur, 2),
        "profit_factor": round(r.profit_factor, 4) if r.profit_factor != float("inf") else 999.0,
        "exit_breakdown": exits,
        "gate_rejections": {str(k): v for k, v in r.gate_rejections.items()},
        "elapsed_s":     round(elapsed, 1),
    }

    # Trade log
    trades = [
        {
            "instrument": inst, "bias": bias,
            "direction": t.direction, "entry": t.entry, "exit": t.exit,
            "sl": t.sl, "tp1": t.tp1, "exit_reason": t.exit_reason,
            "lot": t.lot, "pnl_eur": round(t.pnl_eur, 2),
            "bars_held": t.bars_held,
            "exit_dt": str(t.exit_dt) if t.exit_dt else "",
        }
        for t in r.trades
    ]
    return result, trades


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--instruments", nargs="+", default=None)
    parser.add_argument("--equity", type=float, default=5_000.0)
    parser.add_argument("--strict-smt", action="store_true")
    args = parser.parse_args()

    selected = [r for r in RUNS
                if args.instruments is None or r[0] in args.instruments]

    print(f"\nICT Full Backtest — {len(selected)} runs")
    print(f"Equity: €{args.equity:,.0f}  |  Strict SMT: {args.strict_smt}")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60)

    all_results = []
    all_trades  = []
    session_start = time.time()

    for inst, bias, m5f, d1f, corrf in selected:
        try:
            res, trades = run_one(inst, bias, m5f, d1f, corrf,
                                  equity=args.equity, strict_smt=args.strict_smt)
            all_results.append(res)
            all_trades.extend(trades)
        except Exception as e:
            print(f"  ERROR [{inst} {bias}]: {e}")
            traceback.print_exc()
            sys.stdout.flush()

    total_elapsed = time.time() - session_start

    # Save JSON summary
    summary = {
        "generated_at":   datetime.now().isoformat(),
        "total_elapsed_s": round(total_elapsed, 1),
        "runs": all_results,
    }
    json_path = OUT_DIR / "full_backtest_results.json"
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved JSON: {json_path}")

    # Save trade log CSV
    if all_trades:
        csv_path = OUT_DIR / "full_backtest_trades.csv"
        pd.DataFrame(all_trades).to_csv(csv_path, index=False)
        print(f"Saved CSV:  {csv_path}")

    # Print final summary table
    print(f"\n{'='*70}")
    print(f"  RESULTS SUMMARY  (Total time: {total_elapsed:.0f}s)")
    print(f"  {'Instrument':<10} {'Bias':<8} {'Trades':>7} {'WR':>6} {'P&L':>10} {'DD':>7} {'PF':>6}")
    print(f"  {'─'*60}")
    for r in all_results:
        if r["total_trades"] > 0:
            print(f"  {r['instrument']:<10} {r['bias']:<8} {r['total_trades']:>7} "
                  f"{r['win_rate']:>5.0%}  {r['total_pnl']:>+9,.2f}  "
                  f"{r['max_drawdown']:>6.1%}  {r['profit_factor']:>6.2f}")
        else:
            print(f"  {r['instrument']:<10} {r['bias']:<8} {'0':>7} "
                  f"{'—':>6} {'—':>10} {'—':>7} {'—':>6}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
