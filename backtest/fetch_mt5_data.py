"""
fetch_mt5_data.py — Run this on WINDOWS (not WSL) to export MT5 historical data.

Requirements (Windows):
    pip install MetaTrader5 pandas

Usage (from Windows cmd or PowerShell):
    python backtest\\fetch_mt5_data.py
    python backtest\\fetch_mt5_data.py --instruments GBPUSD XAUUSD NQ
    python backtest\\fetch_mt5_data.py --bars 50000

This script connects to your running MT5 terminal, pulls M5 + Daily bars
for each instrument, and saves them as CSV files in backtest\\data\\.

Output files:
    backtest\\data\\GBPUSD_M5.csv
    backtest\\data\\GBPUSD_D1.csv
    backtest\\data\\XAUUSD_M5.csv
    ... etc

Then run the backtest from WSL:
    python backtest/runner.py --instrument GBPUSD --bias BULLISH \\
        --csv backtest/data/GBPUSD_M5.csv --daily-csv backtest/data/GBPUSD_D1.csv
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

try:
    import MetaTrader5 as mt5
except ImportError:
    print("ERROR: MetaTrader5 not installed.")
    print("Run from Windows: pip install MetaTrader5 pandas")
    sys.exit(1)

try:
    import pandas as pd
except ImportError:
    print("ERROR: pandas not installed. Run: pip install pandas")
    sys.exit(1)


# ── Instrument map: our keys → MT5 symbol names on IC Markets ──────────────────

MT5_SYMBOLS = {
    "NQ":     "NAS100",    # IC Markets uses NAS100 not NQ
    "EURUSD": "EURUSD",
    "GBPUSD": "GBPUSD",
    "USDJPY": "USDJPY",
    "XAUUSD": "XAUUSD",
    "XAGUSD": "XAGUSD",   # Silver
    "US30":   "US30",
    "US500":  "US500",    # S&P 500 on IC Markets (also try "SP500" if not found)
    "XTIUSD": "XTIUSD",   # WTI Oil on IC Markets
}

TIMEFRAME_MAP = {
    "M1":  mt5.TIMEFRAME_M1  if hasattr(mt5, "TIMEFRAME_M1")  else 1,
    "M5":  mt5.TIMEFRAME_M5  if hasattr(mt5, "TIMEFRAME_M5")  else 5,
    "M15": mt5.TIMEFRAME_M15 if hasattr(mt5, "TIMEFRAME_M15") else 15,
    "H1":  mt5.TIMEFRAME_H1  if hasattr(mt5, "TIMEFRAME_H1")  else 16385,
    "D1":  mt5.TIMEFRAME_D1  if hasattr(mt5, "TIMEFRAME_D1")  else 16408,
}

DEFAULT_INSTRUMENTS = ["GBPUSD", "XAUUSD", "NQ", "USDJPY", "US30", "EURUSD", "XAGUSD", "US500"]
OUTPUT_DIR = Path(__file__).parent / "data"


def connect() -> bool:
    ok = mt5.initialize()
    if not ok:
        print(f"MT5 initialize failed: {mt5.last_error()}")
        print("Make sure MT5 terminal is running and logged in.")
        return False
    info = mt5.account_info()
    print(f"Connected: {info.server}  Login: {info.login}  "
          f"Balance: {info.currency} {info.balance:,.2f}")
    return True


def fetch_bars(symbol: str, timeframe_key: str, n_bars: int) -> pd.DataFrame | None:
    tf = TIMEFRAME_MAP.get(timeframe_key)
    if tf is None:
        print(f"  Unknown timeframe: {timeframe_key}")
        return None

    # Use date-range fetch — forces MT5 to load history from server.
    # copy_rates_from_pos fails when history isn't pre-loaded in terminal memory.
    years_back = max(2, n_bars // 50_000)  # ~50k bars ≈ 1 year of M5
    date_from  = datetime(datetime.now().year - years_back, 1, 1)
    date_to    = datetime.now()

    rates = mt5.copy_rates_range(symbol, tf, date_from, date_to)

    # Fallback: try copy_rates_from if range fails
    if rates is None or len(rates) == 0:
        rates = mt5.copy_rates_from(symbol, tf, date_to, n_bars)

    if rates is None or len(rates) == 0:
        err = mt5.last_error()
        print(f"  No data for {symbol} {timeframe_key}: {err}")
        return None

    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
    df = df.set_index("time")
    df = df.rename(columns={"tick_volume": "volume"})[
        ["open", "high", "low", "close", "volume"]
    ]
    print(f"  Fetched {len(df):,} bars  [{df.index[0].date()} → {df.index[-1].date()}]")
    return df


def save_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)
    print(f"  Saved {len(df):,} bars → {path.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch MT5 historical data to CSV")
    parser.add_argument("--instruments", nargs="+", default=DEFAULT_INSTRUMENTS,
                        choices=list(MT5_SYMBOLS.keys()),
                        help="Instruments to fetch")
    parser.add_argument("--bars", type=int, default=50_000,
                        help="Number of M5 bars to fetch per instrument (default 50000 ≈ 1 year)")
    parser.add_argument("--daily", type=int, default=500,
                        help="Number of daily bars to fetch (default 500 ≈ 2 years)")
    args = parser.parse_args()

    if not connect():
        sys.exit(1)

    print(f"\nFetching {args.bars:,} M5 bars + {args.daily} D1 bars per instrument")
    print(f"Output: {OUTPUT_DIR}\n")

    for key in args.instruments:
        symbol = MT5_SYMBOLS[key]
        print(f"[{key}] MT5 symbol: {symbol}")

        # Check symbol exists
        info = mt5.symbol_info(symbol)
        if info is None:
            print(f"  Symbol {symbol} not found — check MT5 Market Watch")
            continue
        if not info.visible:
            mt5.symbol_select(symbol, True)

        # M5 bars
        m5 = fetch_bars(symbol, "M5", args.bars)
        if m5 is not None:
            save_csv(m5, OUTPUT_DIR / f"{key}_M5.csv")

        # Daily bars (for IPDA engine)
        d1 = fetch_bars(symbol, "D1", args.daily)
        if d1 is not None:
            save_csv(d1, OUTPUT_DIR / f"{key}_D1.csv")

        print()

    mt5.shutdown()
    print("Done. Copy backtest/data/ to WSL and run:")
    print("  python backtest/runner.py --instrument GBPUSD --bias BULLISH \\")
    print("      --csv backtest/data/GBPUSD_M5.csv --daily-csv backtest/data/GBPUSD_D1.csv")


if __name__ == "__main__":
    main()
