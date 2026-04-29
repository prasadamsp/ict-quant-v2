# ICT Quant v2 — Institutional Trading Framework

A modular, instrument-agnostic algorithmic trading system built in Python. Every decision flows through a **10-gate Boolean sequence** — all 10 must pass simultaneously before a single order is placed.

Built on ICT (Inner Circle Trader) institutional concepts: IPDA dealing ranges, Power of Three, Market Structure Shifts, Smart Money Technique, and the Venom 2025 execution model. Backtested on **4+ years of M5 bar data (2022-01-02 → 2026-04-21)** across 5 instruments.

---

## Table of Contents

1. [Strategy Overview](#strategy-overview)
2. [Directory Structure](#directory-structure)
3. [Architecture Overview](#architecture-overview)
4. [Phase 1 — The Institutional Clock](#phase-1--the-institutional-clock)
5. [Phase 2 — The Institutional Filter](#phase-2--the-institutional-filter)
6. [Phase 3 — The Matrix & Narrative Flow](#phase-3--the-matrix--narrative-flow)
7. [Phase 4 — The Signature & Venom Execution](#phase-4--the-signature--venom-execution)
8. [Phase 5 — Command & Control](#phase-5--command--control)
9. [The 10-Gate Decision System](#the-10-gate-decision-system)
10. [Backtest Results (2022–2026)](#backtest-results-20222026)
11. [Running the Backtest](#running-the-backtest)
12. [Running Live](#running-live)
13. [Key ICT Concepts Reference](#key-ict-concepts-reference)
14. [Known Constraints & Design Decisions](#known-constraints--design-decisions)

---

## Strategy Overview

### ICT Concepts Implemented

This system implements the following ICT methodology concepts in code:

| Concept | Description | Gate |
|---------|-------------|------|
| **Kill Zones** | London (02:00–05:00), NY AM (08:30–11:00), NY PM (13:30–16:00) EST — only trade during these windows | Gate 01 |
| **Macro Pulse Windows** | Algorithmic order-release windows every ~60 min (e.g. 08:50–09:10, 09:50–10:10 EST) | Gate 01 |
| **Power of Three (AMD)** | Accumulation → Manipulation → Distribution; Midnight Open is the daily Premium/Discount divider | Gate 03 |
| **IPDA Dealing Ranges** | 20/40/60-day lookback windows define Premium vs Discount zones for the institutional algorithm | Gate 04 |
| **ERL / IRL Pendulum** | Price alternates: sweep External Range Liquidity (old highs/lows) → fill Internal Range Liquidity (FVGs/BPRs) | Gate 05 |
| **SMT Divergence** | Smart Money Technique — correlated assets (e.g. GBPUSD + EURUSD) diverge at institutional traps | Gate 06 |
| **MSS + Displacement** | Market Structure Shift with body ≥ 1.5× ATR(14) proves institutional force, not retail drift | Gate 07 |
| **PD Arrays** | BPR, FVG, Order Block, Breaker Block, Propulsion Block, Volume Imbalance, Rejection Block — entry zones | Gate 08 |
| **Reward-to-Risk** | Minimum 2:1 RRR vs TP1 (−2.0 SD Standard Deviation projection from the manipulation leg) | Gate 09 |
| **Venom 2025 Model** | IBR (08:00–09:30) → Judas Swing sweep → BPR/iFVG/OB entry → SD-based TP projections | Execution |
| **Turtle Soup** | Price sweeps range extreme (stop hunt) then reverses — IPDA engine detects this as a liquidity void | IPDA |
| **iFVG Inversion** | FVG that flips polarity when price closes through it — becomes support/resistance from opposite side | Gate 08 |
| **Scale-Out** | 3-tier exit: 50% at TP1 (−2.0 SD), 25% at TP2 (−2.5 SD), 25% runner to TP3 (−4.0 SD) | Risk |

### What "10-Gate" Means

Every 5-minute bar must pass all ten gates in sequence. The first failure exits the cycle:

```
Gate 01  Kill Zone / Macro window active
Gate 02  Session bias set (BULLISH / BEARISH)
Gate 03  Price on correct side of Midnight Open (PO3)
Gate 04  IPDA 60d primary state matches bias (DISCOUNT for longs, PREMIUM for shorts)
Gate 05  External Range Liquidity swept (stop hunt occurred)
Gate 06  SMT divergence confirmed on correlated asset
Gate 07  MSS with displacement ≥ 1.5× ATR
Gate 08  Price inside an active BPR / FVG / iFVG / OB
Gate 09  TP1 delivers ≥ 2:1 RRR from the entry vs SL
Gate 10  Risk checks pass → Limit order placed
```

---

## Directory Structure

```
ict_quant_v2/
│
├── main.py                          ← Live orchestrator (10-gate async loop)
│
├── config/
│   └── params.json                  ← Per-instrument configuration
│
├── connectors/
│   └── icm_bridge.py               ← IC Markets / MT5 execution bridge
│
├── src/
│   └── modules/
│       ├── time_engine.py           ← Phase 1: Institutional clock
│       ├── ipda_engine.py           ← Phase 2: 20/40/60-day dealing ranges
│       ├── benchmarks.py            ← Phase 2: Midnight open, NWOG/NDOG, gaps
│       ├── pd_array_matrix.py       ← Phase 3: PD array scanner (BPR, FVG, OB...)
│       ├── narrative_flow.py        ← Phase 3: Draw on Liquidity pendulum
│       ├── market_structure.py      ← Phase 4: MSS + displacement gate
│       ├── confluence_engine.py     ← Phase 4: SMT divergence (dual-ticker)
│       ├── venom_model_25.py        ← Phase 4: Venom 2025 execution model
│       ├── risk_manager.py          ← Phase 5: Anti-blowup risk shield
│       └── logger.py                ← Phase 5: Narrative audit logger
│
├── backtest/
│   ├── runner.py                    ← Bar-by-bar backtest engine (M5)
│   ├── run_full_backtest.py         ← Batch runner: all instruments × biases
│   ├── data_loader.py               ← MT5 CSV + yfinance loader
│   ├── data/                        ← MT5 CSV exports (gitignored — too large)
│   │   ├── XAUUSD_M5.csv           ← ~304,938 bars (2022–2026)
│   │   ├── XAUUSD_D1.csv
│   │   ├── US30_M5.csv             ← ~304,131 bars
│   │   ├── GBPUSD_M5.csv           ← ~321,081 bars
│   │   ├── EURUSD_M5.csv
│   │   └── USDJPY_M5.csv
│   └── results/
│       ├── full_backtest_results.json   ← Canonical JSON results
│       └── full_backtest_trades.csv     ← Trade-by-trade log
│
├── connectors/
│   └── fetch_mt5_data.py            ← Pulls fresh M5/D1 data from MT5 terminal
│
└── logs/
    └── trade_narrative.log          ← Live session audit trail
```

---

## Architecture Overview

```
DATA FEEDS (MT5 CSV / yfinance)
         │
         ▼
┌─────────────────────┐
│   TimeEngine        │  Phase 1 — Is it worth looking right now?
│   (Killzone / Macro)│
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│   IPDAEngine        │  Phase 2 — What is the institutional range context?
│   BenchmarkEngine   │
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│   PDArrayScanner    │  Phase 3 — Where are the magnets and barriers?
│   NarrativeEngine   │
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│   StructureEngine   │  Phase 4 — Did Smart Money actually move price?
│   ConfluenceEngine  │
│   VenomModel25      │
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│   RiskManager       │  Phase 5 — Are we safe to deploy capital?
│   ICMBridge         │
│   NarrativeLogger   │
└─────────────────────┘
         │
         ▼
   LIMIT ORDER ON MT5
```

---

## Phase 1 — The Institutional Clock

**File:** `src/modules/time_engine.py`

Every ICT concept is anchored to specific time windows. Price means nothing without knowing *when* it occurred.

### Kill Zones (High-Probability Windows)

| Zone | EST Time | Purpose |
|------|----------|---------|
| London | 02:00 – 05:00 | European session open — major liquidity sweep |
| NY AM | 08:30 – 11:10 | US session open — highest volume, Judas Swing |
| Lunch Macro | 11:50 – 12:10 | Midday macro pulse |
| NY PM | 13:30 – 16:10 | Afternoon expansion, delivery to daily targets |

### Silver Bullet Windows

| Window | EST Time |
|--------|----------|
| London Silver Bullet | 03:00 – 04:00 |
| NY AM Silver Bullet | 10:00 – 11:00 |
| NY PM Silver Bullet | 14:00 – 15:00 |

### Macro Pulse Windows

| Macro | EST Time |
|-------|----------|
| London Macro 1 | 02:33 – 03:00 |
| London Macro 2 | 04:03 – 04:30 |
| NY AM Macro 1 | 08:50 – 09:10 |
| NY AM Macro 2 | 09:50 – 10:10 |
| NY AM Macro 3 | 10:50 – 11:10 |
| Lunch Macro 1 | 11:50 – 12:10 |
| PM Macro 1 | 13:50 – 14:10 |
| PM Macro 2 | 15:50 – 16:10 |

### 90-Minute Cycle Quarters (anchored at 08:00 EST)

| Quarter | EST Time | Label | Purpose |
|---------|----------|-------|---------|
| Q1 | 08:00 – 09:29 | Accumulation | Smart Money positions quietly |
| Q2 | 09:30 – 10:59 | Manipulation | NYSE open — the Judas Swing trap |
| Q3 | 11:00 – 12:29 | Distribution | Price delivers toward the real target |
| Q4 | 12:30 – 13:59 | Reversal/Reset | PM session setup begins |

---

## Phase 2 — The Institutional Filter

**Files:** `src/modules/ipda_engine.py`, `src/modules/benchmarks.py`

Answers: "Is price in a zone where institutions would be buying or selling?"

### IPDA Engine

**Class:** `IPDAEngine`

#### Three Dealing Ranges

| Period | Scope | Weight |
|--------|-------|--------|
| 20-day | Short-term / swing | Tactical |
| 40-day | Intermediate | Positional |
| 60-day | Institutional | Highest timeframe bias |

Each range defines a **Premium** (above EQ), **Discount** (below EQ), or **Equilibrium** zone. The 60-day state is the Gate 04 check — if the 60d state disagrees with the session bias, no trade is taken.

#### Lookahead Protection

`get_ipda_context(price, as_of=timestamp)` filters to only bars strictly **before** the `as_of` date. No data leakage in backtesting.

#### Turtle Soup Detection

If price trades outside the 20-day range, `turtle_soup_side` is set to `"ABOVE"` or `"BELOW"` — the classic stop-hunt zone where retail stops cluster.

### Benchmark Engine

**Class:** `BenchmarkEngine`

| Reference | Definition | Use |
|-----------|-----------|-----|
| Midnight Open (00:00 EST) | Daily Premium/Discount divider | Gate 03 (PO3) |
| NDOG CE | New Day Opening Gap 50% midpoint | Intraday draw target |
| NWOG CE | New Week Opening Gap 50% midpoint | Weekly draw target |

---

## Phase 3 — The Matrix & Narrative Flow

**Files:** `src/modules/pd_array_matrix.py`, `src/modules/narrative_flow.py`

### PD Array Hierarchy

| Priority | Array | Description |
|----------|-------|-------------|
| 1 | **BPR** | Balanced Price Range — overlap of Bull FVG + Bear FVG |
| 2 | **FVG** | Fair Value Gap — 3-candle imbalance |
| 3 | **Breaker Block** | Failed Order Block, now opposite-side support/resistance |
| 4 | **Order Block** | Last opposing candle before an impulsive FVG move |
| 5 | **Propulsion Block** | OB that retested then re-expanded with new FVG |
| 6 | **Volume Imbalance** | Body-to-body gap between two candles |
| 7 | **Rejection Block** | Long wick at extreme (wick > 2× body at swing) |

An OB is only valid if followed by an FVG. Arrays are mitigated (deactivated) at the 50% (CE/MT) level.

### Draw on Liquidity Pendulum

```
Price swept ERL (stop hunt) → DOL shifts to nearest unmitigated IRL
Price filled IRL (FVG filled) → DOL shifts back to nearest ERL
```

This pendulum determines the next directional target at all times.

### iFVG (Inversion FVG)

When price closes **through** a Fair Value Gap, it flips polarity:
- Bearish FVG closed above → `iFVG_BULL` (now support)
- Bullish FVG closed below → `iFVG_BEAR` (now resistance)

iFVGs are the secondary entry anchor in the Venom execution model.

---

## Phase 4 — The Signature & Venom Execution

**Files:** `src/modules/market_structure.py`, `src/modules/confluence_engine.py`, `src/modules/venom_model_25.py`

### Market Structure Shift + Displacement (Gate 07)

A Market Structure Shift is only valid when the breaking candle's body ≥ 1.5× ATR(14):

```
displacement_score = abs(close - open) / ATR(14)
is_valid = displacement_score >= 1.5
```

A "lazy break" (slow grind through a swing) carries no institutional force and is ignored.

### SMT Divergence (Gate 06)

| Divergence | Asset A | Asset B | Meaning |
|-----------|---------|---------|---------|
| Bearish SMT | Higher High | Lower High (fails) | A swept highs but B didn't confirm — high is a trap |
| Bullish SMT | Lower Low | Higher Low (holds) | A swept lows but B didn't confirm — low is a trap |

Only valid when occurring at an active PD Array or during a Liquidity Sweep. Stale after 5 bars.

**Pairs used in this backtest:**
- GBPUSD ↔ EURUSD (correlated SMT pair, FX)
- XAUUSD — no correlated pair (Gate 06 auto-skipped)
- US30, EURUSD, USDJPY — no correlated pair (Gate 06 auto-skipped)

### Venom 2025 Model

**Class:** `VenomModel25`

**Sequence:**
1. **IBR** (08:00–09:30 EST) — define Initial Balance Range
2. **Judas Swing** — after NYSE open, wick sweeps IBR high or low
3. **Entry** — price returns to BPR / iFVG / OB from the reversal leg
4. **TP Projections** — Standard Deviation levels from the manipulation leg:

```
TP1 = 2.0 SD   (50% of position closed)
TP2 = 2.5 SD   (25% closed, SL → Break-Even)
TP3 = 4.0 SD   (25% runner)
```

---

## Phase 5 — Command & Control

**Files:** `src/modules/risk_manager.py`, `connectors/icm_bridge.py`

### Risk Manager

| Gate | Rule |
|------|------|
| Safety Floor | If equity < €2,000 → terminate. Below this, lot sizes are too small for scale-out partials |
| Daily DD Lock | If daily drawdown ≥ 3% → no new positions until next session |
| Lot Sizing | `floor((equity × 1%) / (SL_pips × pip_value_EUR) / 0.01) × 0.01` |

### Scale-Out Plan

| Tier | Trigger | Action |
|------|---------|--------|
| TP1 | 2.0 SD hit | Close 50% of position |
| TP2 | 2.5 SD hit | Close 25%, move SL to Break-Even |
| Runner | 4.0 SD target | Remaining 25% rides with SL at BE |

### IC Markets Bridge

- **Limit Orders Only** — never market orders. Entry is placed at exact PD Array midpoint.
- **1-Position Rule** — second signal while a trade is open is silently discarded.
- **Auto-Flatten at 15:50 EST** — prevents overnight gap risk on index CFDs.
- **Simulation Mode** — on Linux/WSL (no MT5 COM library), all functions log intended actions.

---

## The 10-Gate Decision System

Located in `main.py` (live) and `backtest/runner.py` (backtest). **All 10 must pass.** First failure exits the cycle.

```
Gate 01 — TIME CHECK
         Kill Zone (London/NY AM/NY PM) or Macro window active?
         Enforced by: TimeEngine.get_market_state()
         Backtest: vectorized numpy mask over M5 bar timestamps

Gate 02 — BIAS CHECK
         Session bias set to BULLISH or BEARISH?
         Current: manual parameter (--bias)
         Future: wire to CFTC COT data feed

Gate 03 — BENCHMARK CHECK (Power of Three)
         Price below midnight open for longs; above for shorts?
         Enforced by: BenchmarkEngine.is_long/short_allowed()

Gate 04 — IPDA CONTEXT
         60-day primary state (PREMIUM/DISCOUNT) matches bias?
         Enforced by: IPDAEngine.get_ipda_context()
         Backtest: pre-computed 60d EQ thresholds per day (O(1) lookup)

Gate 05 — NARRATIVE (ERL Swept)
         Old High/Low, PDH/PDL, or session extreme swept?
         Without a liquidity sweep, no institutional trigger.
         Enforced by: NarrativeEngine.get_matrix_status()

Gate 06 — SMT DIVERGENCE
         Correlated asset fails to confirm the extreme?
         Requires: at_pd_array OR at_sweep.
         Enforced by: ConfluenceEngine.check_smt()
         (Auto-skipped for instruments without a configured pair)

Gate 07 — DISPLACEMENT
         MSS candle body ≥ 1.5× ATR(14)?
         No displacement = retail break = ignore.
         Enforced by: StructureEngine.get_structure()

Gate 08 — PD ARRAY
         Price inside an active BPR, FVG, iFVG, or OB zone?
         Enforced by: PDArrayScanner + PDArray.contains(price)

Gate 09 — REWARD-TO-RISK
         TP1 (−2.0 SD) delivers ≥ 2:1 RRR from entry vs SL?
         Calculated per-setup from Venom SD projections.

Gate 10 — EXECUTION
         Safety floor, drawdown lock, lot sizing, 1-position guard.
         Places Limit order via ICMBridge.
         Enforced by: RiskManager + ICMBridge
```

---

## Backtest Results (2022–2026)

### Test Parameters

| Parameter | Value |
|-----------|-------|
| **Period** | 2022-01-02 → 2026-04-21 (4 years 3 months) |
| **Data Source** | MT5 terminal CSV exports (M5 + D1 bars) |
| **Bar Count** | ~300,000–321,000 M5 bars per instrument |
| **Starting Equity** | €5,000 |
| **Risk per Trade** | 1% of equity |
| **Session Bias** | Fixed BULLISH or BEARISH (not adaptive) |
| **Instruments** | XAUUSD, US30, GBPUSD, EURUSD, USDJPY |
| **Correlated Pair** | GBPUSD ↔ EURUSD (SMT Gate 06); others: no pair |
| **TP1 Level** | −2.0 SD Standard Deviation projection |
| **Flatten Time** | 15:50 EST |
| **Backtest Engine** | `backtest/runner.py` — strict bar-by-bar, no lookahead |

### Results Summary

| Instrument | Bias | Trades | Win Rate | P&L (€) | Max DD | Profit Factor |
|-----------|------|--------|----------|----------|--------|---------------|
| XAUUSD | BULLISH | 3 | 0% | −148.40 | 3.0% | 0.00 |
| XAUUSD | BEARISH | 39 | 10% | −1,170.93 | 23.5% | 0.17 |
| US30 | BULLISH | 6 | 17% | −156.12 | 3.1% | 0.36 |
| US30 | BEARISH | 29 | 7% | −781.72 | 21.0% | 0.40 |
| GBPUSD | BULLISH | 14 | 36% | −595.43 | 15.7% | 0.35 |
| GBPUSD | BEARISH | 15 | 27% | +9.79 | 8.6% | 1.02 |
| EURUSD | BULLISH | 10 | 0% | −446.12 | 8.9% | 0.00 |
| EURUSD | BEARISH | 14 | 7% | −590.82 | 11.8% | 0.04 |
| USDJPY | BULLISH | 9 | 22% | −127.48 | 5.2% | 0.64 |
| USDJPY | BEARISH | 30 | 27% | **+476.30** | 8.3% | **1.41** |

**Total trades: 169 across 10 runs. Only 2 of 10 configurations profitable (GBPUSD BEARISH, USDJPY BEARISH).**

Run date: 2026-04-28. Total compute time: ~26 min (local) / ~58 min (Hetzner CX23).

### Exit Reason Breakdown

The backtest engine records the reason each trade closed. Key exit categories:

| Exit Reason | Meaning |
|-------------|---------|
| `SL` | Stop loss hit |
| `TP1` | First take-profit (2.0 SD) hit |
| `TP2` | Second take-profit (2.5 SD) hit |
| `FLATTEN` | Closed at 15:50 EST session end |
| `EOD` | End-of-data close |

The dominant exit in current results is `SL` across all configurations, with `TP1` hit rate near zero — indicating the 2.0 SD target is too far for the entry proximity achieved by the current PD array and MSS combination.

### Gate Rejection Analysis

The 10-gate system rejects the vast majority of bars. For a typical 300k-bar run:

| Gate | Approximate Rejection Rate | Reason |
|------|---------------------------|--------|
| Gate 01 | ~75% of bars | Outside all Kill Zones / Macros |
| Gate 03 | ~40% of remaining | Price on wrong side of Midnight Open |
| Gate 04 | ~30% of remaining | IPDA 60d state disagrees with bias |
| Gate 05 | ~60% of remaining | No ERL sweep detected |
| Gate 06 | ~50% of remaining | No SMT divergence (or no corr pair) |
| Gate 07 | ~70% of remaining | Displacement < 1.5× ATR |
| Gate 08 | ~60% of remaining | Price outside all active PD Arrays |

The combination produces ~3–39 actual trades over 4 years — a very selective filter.

### Performance Analysis

**What's working:**
- USDJPY BEARISH (PF 1.41) and GBPUSD BEARISH (PF 1.02) are profitable in isolation
- The gate cascade successfully filters down to high-conviction setups (few trades, low overtrading)
- No complete blowup events — max drawdown contained by 1% risk rule

**What needs improvement:**
- **TP calibration**: Zero or near-zero trades hit TP1 across most configurations. The 2.0 SD target is too distant from the PD array entry. Testing 1.0× or 1.5× SD as TP1 is the priority fix.
- **Gate 06 (SMT)**: Most instruments have no configured correlated pair, so Gate 06 auto-passes. This reduces the selectivity that SMT was designed to add.
- **XAUUSD performance**: Only 3 BULLISH trades in 4 years with 0% win rate suggests the kill zone timing or IPDA thresholds are poorly calibrated for gold's volatility profile.
- **Fixed-bias limitation**: The backtest uses a single fixed bias (BULLISH or BEARISH) for the entire 4-year period. Real deployment uses daily bias decisions. Results would differ substantially with adaptive bias.

### Recommended Next Steps

1. **TP calibration pass** — re-run with TP1 at 1.0 SD and 1.5 SD to find the sweet spot
2. **Walk-forward validation** — train on 2022–2024, test on 2025–2026
3. **Gate 08 minimum size filter** — reject FVGs smaller than 0.25× ATR (removes noise imbalances)
4. **Add XAGUSD and US500** — more instruments improve the sample size for statistical significance
5. **Adaptive bias** — wire Gate 02 to a COT-based or trend-following bias signal

---

## Running the Backtest

### Requirements

```bash
pip install pandas numpy yfinance
```

### Data Setup

MT5 CSV files are gitignored (too large). Fetch them via the IC Markets MT5 terminal:

```bash
python3 connectors/fetch_mt5_data.py --symbol XAUUSD --timeframe M5 --years 4
python3 connectors/fetch_mt5_data.py --symbol XAUUSD --timeframe D1 --years 4
# repeat for each instrument
```

Place CSVs in `backtest/data/`:
- `XAUUSD_M5.csv`, `XAUUSD_D1.csv`
- `US30_M5.csv`, `US30_D1.csv`
- `GBPUSD_M5.csv`, `GBPUSD_D1.csv`
- `EURUSD_M5.csv`, `EURUSD_D1.csv`
- `USDJPY_M5.csv`, `USDJPY_D1.csv`

### Run Commands

```bash
# Full 10-run backtest (all instruments × biases)
python3 backtest/run_full_backtest.py

# Specific instruments only
python3 backtest/run_full_backtest.py --instruments GBPUSD USDJPY

# Custom starting equity
python3 backtest/run_full_backtest.py --equity 10000

# Enable strict SMT (requires corr pair divergence — no auto-skip)
python3 backtest/run_full_backtest.py --strict-smt
```

### Output Files

| File | Description |
|------|-------------|
| `backtest/results/full_backtest_results.json` | JSON summary with all metrics per run |
| `backtest/results/full_backtest_trades.csv` | Trade-by-trade log (entry, exit, SL, TP, PnL, bars held) |

### Performance Notes

The backtest engine has been optimized for speed:

- **Vectorized kill-zone mask** — numpy array pre-computed once; O(1) lookup per bar instead of Python datetime arithmetic × 300k
- **Deferred bar fetch** — `m5.iloc[i]` is skipped for kill-zone rejects (saves ~200k unnecessary pandas Series creations)
- **Pre-computed IPDA thresholds** — 60d EQ computed once per day instead of per-bar DataFrame filter (eliminates O(n²) growth)
- **Progress reporting** — prints every 5% with ETA

Typical run times on M5 data (304,000 bars):
- **Local (WSL, 8-core):** ~3–5 min per run, ~26 min total
- **Hetzner CX23 (shared vCPU):** ~8–10 min per run, ~58 min total

---

## Running Live

### Requirements

```bash
pip install pandas numpy yfinance MetaTrader5   # Windows only for MT5
```

### Commands

```bash
# Simulation mode (no MT5 — uses yfinance, logs orders)
python3 main.py --sim --symbol NAS100 --bias BEARISH

# Live mode (requires MT5 terminal running on Windows)
python3 main.py --symbol NAS100 --bias BEARISH

# EURUSD bearish session
python3 main.py --sim --symbol EURUSD --bias BEARISH
```

### Smoke-Testing Individual Modules

```bash
cd ict_quant_v2/src/modules

python3 time_engine.py          # verify killzones, macros, quarters
python3 ipda_engine.py          # verify 20/40/60d ranges
python3 benchmarks.py           # verify midnight open + NDOG/NWOG
python3 pd_array_matrix.py      # verify FVG/OB/BPR detection
python3 narrative_flow.py       # verify DOL pendulum + iFVG
python3 market_structure.py     # verify MSS + displacement
python3 confluence_engine.py    # verify SMT divergence
python3 venom_model_25.py       # verify full Venom pipeline
python3 risk_manager.py         # verify lot sizing + safety gates
```

---

## Key ICT Concepts Reference

| Concept | What It Is | Where Used |
|---------|-----------|-----------|
| IPDA | Interbank Price Delivery Algorithm — 20/40/60d institutional ranges | `ipda_engine.py` |
| Power of Three (AMD) | Accumulation → Manipulation → Distribution daily cycle | `benchmarks.py`, `venom_model_25.py` |
| Midnight Open | 00:00 EST price = daily Premium/Discount dividing line | `benchmarks.py` |
| Kill Zone | Institutional trading windows with highest probability | `time_engine.py` |
| Silver Bullet | Innermost entry windows within kill zones | `time_engine.py` |
| Macro Pulse | Algorithmic order release windows (every ~60 min) | `time_engine.py` |
| 90-Min Cycle | Q1 Accum / Q2 Manip / Q3 Distrib / Q4 Reset | `time_engine.py` |
| FVG | 3-candle imbalance gap — institutional entry zone | `pd_array_matrix.py` |
| BPR | Overlapping bull + bear FVG — highest confluence | `pd_array_matrix.py` |
| Order Block | Last opposing candle before an impulsive FVG move | `pd_array_matrix.py` |
| Breaker Block | Failed OB — now acts as resistance/support from opposite side | `pd_array_matrix.py` |
| iFVG | FVG that flipped polarity when price closed through it | `narrative_flow.py` |
| CE | Consequent Encroachment — 50% of any gap or long wick | `pd_array_matrix.py`, `benchmarks.py` |
| MT | Mean Threshold — 50% of any Order Block or Breaker | `pd_array_matrix.py` |
| ERL | External Range Liquidity — old highs/lows, PDH/PDL | `narrative_flow.py` |
| IRL | Internal Range Liquidity — unmitigated FVGs/BPRs | `narrative_flow.py` |
| DOL | Draw on Liquidity — where price is being delivered next | `narrative_flow.py` |
| MSS | Market Structure Shift — body closes beyond a swing point | `market_structure.py` |
| Displacement | MSS body > 1.5× ATR — proves institutional force | `market_structure.py` |
| SMT | Smart Money Technique — correlated asset divergence | `confluence_engine.py` |
| Turtle Soup | Price sweeps a range extreme (stop hunt) then reverses | `ipda_engine.py`, `narrative_flow.py` |
| Judas Swing | False breakout after NYSE open — the IBR sweep | `venom_model_25.py` |
| IBR | Initial Balance Range (08:00–09:30) — pre-open accumulation range | `venom_model_25.py` |
| SD Levels | Standard Deviation projections from the manipulation leg for TP | `venom_model_25.py` |
| Scale-Out | Closing position in tiers (50% TP1, 25% TP2, 25% runner) | `risk_manager.py` |

---

## Known Constraints & Design Decisions

### Timezone — `America/New_York` not `US/Eastern`

`US/Eastern` is a deprecated alias that fails on Linux with `ZoneInfoNotFoundError`. All timezone references use the IANA standard `America/New_York`.

### MT5 on Linux/WSL

MetaTrader5 uses COM automation — Windows only. On Linux/WSL, `ICMBridge` automatically enters simulation mode. All order functions log their intended action and return `OrderResult(simulated=True)`.

### Fixed Bias in Backtest

The batch backtest runs each instrument/bias combination independently with a **fixed bias for the entire 4-year period**. This is the worst-case scenario — a real deployment uses daily bias decisions informed by COT data, seasonality, and higher-timeframe context. Live performance would differ substantially.

### Scale-Out Minimum Lot

Scale-out requires `lot_size >= 0.04` to produce partials of at least 0.01 lot. Below that, a single exit is used. The €2,000 safety floor is calibrated to ensure most setups produce sufficient lot size for partials.

### COT/Seasonality Bias (Gate 02)

Gate 02 currently uses a manual `--bias` parameter. The integration point for a live CFTC COT data feed is marked in `main.py`. Until wired, set the bias from external analysis before each session.

### TP1 Hit Rate

Current backtest shows near-zero TP1 hits. The 2.0 SD target is proportional to the manipulation leg — for instruments like XAUUSD with large ATR swings, the 2.0 SD level can be hundreds of pips away from the entry. Tuning TP1 to 1.0–1.5 SD is the primary optimization lever.

### 1-Position Rule

The system enforces one active position per symbol at all times. A second signal while a position is open is silently discarded. This prevents pyramiding and overtrading.

---

## Disclaimer

This project is for **research and educational purposes**. Backtested results do not guarantee future performance. Trading financial instruments involves substantial risk of loss. The strategies implemented here are based on retail interpretations of institutional concepts and have not been validated on live capital.
