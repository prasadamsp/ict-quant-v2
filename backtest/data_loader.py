"""
data_loader.py — MT5 CSV + yfinance data loader for the ICT backtest engine.

MT5 CSV format (exported from terminal: History → Save As):
  <DATE>,<TIME>,<OPEN>,<HIGH>,<LOW>,<CLOSE>,<TICKVOL>,<VOL>,<SPREAD>
  2024.01.02,00:00,2063.92,2063.92,2060.77,2062.16,1234,0,0

Pass the M5 CSV for intraday. Daily bars are derived by resampling M5 data,
so you only need one file per instrument.

Usage:
    from backtest.data_loader import load_m5, resample_daily, load_correlated
    m5    = load_m5("data/GBPUSD_M5.csv")                  # MT5 CSV
    m5    = load_m5(instrument="GBPUSD", days=60)           # yfinance fallback
    daily = resample_daily(m5)                              # OHLCV daily from M5
    corr  = load_correlated("EURUSD=X", days=60)            # correlated asset
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

try:
    import yfinance as yf
    _YF = True
except ImportError:
    _YF = False

try:
    from zoneinfo import ZoneInfo
    EST = ZoneInfo("America/New_York")
except ImportError:
    import pytz
    EST = pytz.timezone("America/New_York")  # type: ignore


# ── MT5 CSV loader ─────────────────────────────────────────────────────────────

def load_m5(
    csv_path: Optional[str | Path] = None,
    instrument: Optional[str]      = None,
    yf_ticker: Optional[str]       = None,
    days: int                      = 60,
) -> pd.DataFrame:
    """
    Load M5 OHLCV bars.

    Priority:
      1. csv_path  — MT5 exported CSV (preferred, M1 or M5 bars)
      2. yf_ticker — yfinance 5m download (fallback, last 60 days max)

    Returns DataFrame with DatetimeIndex (EST timezone), columns: open high low close volume
    Raises ValueError if neither source succeeds.
    """
    if csv_path is not None:
        return _load_mt5_csv(Path(csv_path))

    if yf_ticker or instrument:
        ticker = yf_ticker or _instrument_to_yf(instrument or "")
        return _load_yf_intraday(ticker, days)

    raise ValueError("Provide either csv_path or instrument/yf_ticker.")


def _load_mt5_csv(path: Path) -> pd.DataFrame:
    """
    Parse MT5 historical data CSV. Handles three formats:

    Format A (fetch_mt5_data.py output):
        time,open,high,low,close,volume
        2025-08-15 09:10:00+00:00,1.355,...

    Format B (MT5 terminal export, separate date+time):
        <DATE>,<TIME>,<OPEN>,<HIGH>,<LOW>,<CLOSE>,<TICKVOL>,<VOL>,<SPREAD>
        2024.01.02,00:00,2063.92,...

    Format C (MT5 terminal export, combined date):
        <DATE>,<OPEN>,<HIGH>,<LOW>,<CLOSE>,<TICKVOL>
        2024.01.02 00:00,2063.92,...
    """
    if not path.exists():
        raise FileNotFoundError(f"MT5 CSV not found: {path}")

    raw = pd.read_csv(path, header=0)
    raw.columns = [c.strip().lstrip("<").rstrip(">").lower() for c in raw.columns]

    # Format A: single "time" column that IS the full datetime (our fetch script output)
    # Use .values to strip the integer RangeIndex before assigning the DatetimeIndex.
    if "time" in raw.columns and "date" not in raw.columns:
        dt_index = pd.to_datetime(raw["time"], utc=True, errors="coerce")
        vol_vals  = raw["volume"].values if "volume" in raw.columns else [0] * len(raw)
        df = pd.DataFrame({
            "open":   pd.to_numeric(raw["open"].values,  errors="coerce"),
            "high":   pd.to_numeric(raw["high"].values,  errors="coerce"),
            "low":    pd.to_numeric(raw["low"].values,   errors="coerce"),
            "close":  pd.to_numeric(raw["close"].values, errors="coerce"),
            "volume": pd.to_numeric(vol_vals,            errors="coerce"),
        }, index=dt_index)
        df["volume"] = df["volume"].fillna(0)

    # Format B/C: separate "date" column (MT5 terminal export)
    else:
        if "time" in raw.columns:
            dt_str = raw["date"].astype(str) + " " + raw["time"].astype(str)
        else:
            dt_str = raw["date"].astype(str)
        dt_str = dt_str.str.replace(".", "-", regex=False)

        vol_col = raw.get("tickvol", raw.get("volume", pd.Series([0]*len(raw))))
        df = pd.DataFrame({
            "open":   pd.to_numeric(raw["open"],  errors="coerce"),
            "high":   pd.to_numeric(raw["high"],  errors="coerce"),
            "low":    pd.to_numeric(raw["low"],   errors="coerce"),
            "close":  pd.to_numeric(raw["close"], errors="coerce"),
            "volume": pd.to_numeric(vol_col,      errors="coerce").fillna(0),
        }, index=pd.to_datetime(dt_str, errors="coerce"))

    df = df.dropna(subset=["open", "high", "low", "close"])
    df = df[~df.index.isna()].sort_index()

    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC").tz_convert(EST)
    else:
        df.index = df.index.tz_convert(EST)

    return df


def load_daily(
    yf_ticker: str,
    n_days: int = 120,
    csv_path: Optional[str | Path] = None,
) -> pd.DataFrame:
    """
    Load daily OHLCV bars for the IPDA engine.
    Separate from load_m5 because yfinance 5m data is capped at 60d,
    which only yields ~30 daily bars — not enough for IPDA's 60d range.
    """
    if csv_path:
        df = _load_mt5_csv(Path(csv_path))
        return df.resample("D").agg(
            {"open": "first", "high": "max", "low": "min",
             "close": "last", "volume": "sum"}
        ).dropna(subset=["open"])

    if not _YF:
        raise ImportError("yfinance not installed. Run: pip install yfinance")

    df = yf.download(yf_ticker, period=f"{n_days + 10}d", interval="1d",
                     progress=False, auto_adjust=True)
    if df.empty:
        raise ValueError(f"yfinance returned no daily data for {yf_ticker}")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0].lower() for c in df.columns]
    else:
        df.columns = [c.lower() for c in df.columns]

    df = df[["open", "high", "low", "close", "volume"]].dropna()
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    return df.tail(n_days)


def _load_yf_intraday(ticker: str, days: int) -> pd.DataFrame:
    if not _YF:
        raise ImportError("yfinance not installed. Run: pip install yfinance")

    period = f"{min(days, 60)}d"   # yfinance hard caps 5m at 60d
    df = yf.download(ticker, period=period, interval="5m",
                     progress=False, auto_adjust=True)
    if df.empty:
        raise ValueError(f"yfinance returned no data for {ticker}")

    # yfinance may return MultiIndex columns when given a single ticker
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0].lower() for c in df.columns]
    else:
        df.columns = [c.lower() for c in df.columns]
    df = df[["open", "high", "low", "close", "volume"]].dropna()

    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC").tz_convert(EST)
    else:
        df.index = df.index.tz_convert(EST)

    return df


# ── Daily resampler ────────────────────────────────────────────────────────────

def resample_daily(m5: pd.DataFrame) -> pd.DataFrame:
    """
    Resample M5 bars to daily OHLCV (EST calendar day).
    Excludes partial days (< 60 M5 bars = < 5 hours of data).
    """
    daily = m5.resample("D").agg({
        "open":   "first",
        "high":   "max",
        "low":    "min",
        "close":  "last",
        "volume": "sum",
    }).dropna(subset=["open"])

    bar_counts = m5.resample("D").size()
    daily = daily[bar_counts >= 60]   # at least 5 hours of M5 bars

    return daily


# ── Correlated asset loader ────────────────────────────────────────────────────

def load_correlated(
    yf_ticker: str,
    days: int = 60,
    csv_path: Optional[str | Path] = None,
) -> Optional[pd.DataFrame]:
    """
    Load M5 bars for the SMT correlated asset.
    Returns None gracefully if data unavailable (SMT gate will auto-skip).
    """
    try:
        if csv_path:
            return _load_mt5_csv(Path(csv_path))
        return _load_yf_intraday(yf_ticker, days)
    except Exception:
        return None


# ── Alignment helper ───────────────────────────────────────────────────────────

def align_bars(
    primary: pd.DataFrame,
    correlated: pd.DataFrame,
    tolerance: str = "5min",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Align primary and correlated M5 bars to a shared timestamp index.
    Forward-fills up to `tolerance` gaps (exchange halts, data gaps).
    """
    combined = primary.index.union(correlated.index)
    p = primary.reindex(combined, method="ffill", limit=1)
    c = correlated.reindex(combined, method="ffill", limit=1)
    shared = p.dropna().index.intersection(c.dropna().index)
    return p.loc[shared], c.loc[shared]


# ── Instrument → yfinance ticker map ──────────────────────────────────────────

_YF_MAP = {
    "NQ":     "^NDX",
    "NAS100": "^NDX",
    "EURUSD": "EURUSD=X",
    "GBPUSD": "GBPUSD=X",
    "USDJPY": "JPY=X",
    "XAUUSD": "GC=F",
    "GOLD":   "GC=F",
    "XAGUSD": "SI=F",
    "SILVER": "SI=F",
    "US30":   "YM=F",
    "US500":  "ES=F",
    "SP500":  "ES=F",
    "XTIUSD": "CL=F",
    "OIL":    "CL=F",
    "US10":   "ZN=F",
}

def _instrument_to_yf(instrument: str) -> str:
    key = instrument.upper()
    if key not in _YF_MAP:
        raise ValueError(f"Unknown instrument '{instrument}'. Use yf_ticker= directly.")
    return _YF_MAP[key]
