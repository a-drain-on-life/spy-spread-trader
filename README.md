# spy-spread-trader

> A full-stack, production-grade automated options trading system — covering everything from raw market data ingestion through ML-based regime detection, synthetic option pricing, realistic backtesting, live order execution, and a web monitoring dashboard.

Built as a personal research project to explore quantitative finance, applied ML, and systematic trading system design on the Alpaca brokerage API.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Technical Highlights](#technical-highlights)
- [System Architecture](#system-architecture)
- [Strategy Overview](#strategy-overview)
- [ML Risk Regime Model](#ml-risk-regime-model)
- [Backtesting Engine](#backtesting-engine)
- [Live Trading Bot](#live-trading-bot)
- [Tech Stack](#tech-stack)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [Backtest Results](#backtest-results)
- [Known Limitations](#known-limitations)
- [Project Status](#project-status)
- [License](#license)

---

## Project Overview

This system automates a **defined-risk options premium selling** strategy on SPY, targeting 30-45 DTE put credit spreads and iron condors. The full pipeline covers:

1. **Data layer** — Alpaca API wrapper with caching, retry logic, and intraday/daily bar management
2. **Feature engineering** — 20+ market regime features (returns, realized vol, ATR, momentum, intraday vol, vol-of-vol, drawdowns)
3. **ML training** — Walk-forward LightGBM/XGBoost classifier trained to predict volatility expansion events
4. **Backtest engine** — Daily simulation with synthetic Black-Scholes option pricing, fill simulation, slippage, commissions, early assignment, and expiration settlement
5. **Strategy logic** — Regime-gated entry, delta-targeted strike selection, multi-exit rule management
6. **Live trading bot** — Scheduled order execution, continuous position monitoring, kill switches, and state persistence in SQLite
7. **Monitoring** — Flask web dashboard with REST API and structured JSON logging

---

## Technical Highlights

These are the design decisions and implementation details that reflect how the system was built:

**Options Pricing**
- Synthetic Black-Scholes pricer with a modeled IV surface (put skew, term structure, realized vol proxy)
- Option chain generation at every simulated bar for realistic delta tracking and exit trigger evaluation
- Early assignment simulation for ITM American-style options near expiry

**ML Pipeline**
- Binary classifier predicts probability of an adverse event (≥2.5% drawdown or vol spike) over the next 5 trading days
- Walk-forward cross-validation: 3-year train window, 6-month validation, rolling forward — avoids look-ahead bias
- Probability calibration via `CalibratedClassifierCV` for reliable threshold-based trading signals
- Supports LightGBM, XGBoost, and scikit-learn GradientBoosting with automatic backend selection

**Risk Management**
- Portfolio-level risk caps (max 25% open risk, max 15% per underlying, max 20 concurrent positions)
- ML-gated position sizing: risk scalar of 0.0 / 0.5 / 1.0 maps to no-trade / half-size / full-size
- Kill switch: auto-pauses trading on 12% portfolio drawdown (20-day cooldown) or 4% single-day loss (5-day cooldown)
- API error circuit breaker: disables on >10 errors in 10 minutes

**Backtest Realism**
- Conservative fill model: fills at 10% worse than mid-market, with bid-ask spread validity check
- Transaction costs: $0.50/contract commission + $0.05 regulatory fee
- Margin modeled as max-loss-per-spread (defined-risk), no leverage
- Position P&L tracked daily using repriced synthetic chains — not simplified payoff approximations

**System Design**
- All configuration in a single `config.yaml` — no magic numbers in code
- SQLAlchemy ORM schema for trades, positions, runs, events, and option chain snapshots
- Structured JSON logging via `python-json-logger` with per-component log levels
- Pydantic config validation on startup
- Market calendar integration via `pandas-market-calendars` for accurate trading day scheduling

---

## System Architecture

```
spy-spread-trader/
├── config.yaml                 # All parameters — single source of truth
├── requirements.txt
│
├── src/
│   ├── common/
│   │   ├── config.py           # Pydantic config validation
│   │   ├── time_utils.py       # Market calendar & timezone handling
│   │   ├── logging_utils.py    # Structured JSON logging
│   │   └── db.py               # SQLAlchemy schema: runs, trades, positions, events
│   │
│   ├── data/
│   │   ├── alpaca_client.py    # Alpaca API wrapper with retries + exponential backoff
│   │   ├── market_data.py      # Daily/intraday bar fetching with disk cache
│   │   └── options_data.py     # Synthetic BS pricer + IV surface model
│   │
│   ├── ml/
│   │   ├── features.py         # 20+ feature engineering functions
│   │   ├── train.py            # Walk-forward training with calibration
│   │   └── infer.py            # Live inference with cached model
│   │
│   ├── strategy/
│   │   ├── regime.py           # ML risk multiplier + structure selection logic
│   │   ├── construct.py        # Spread/condor construction, delta-targeted strike selection
│   │   ├── risk.py             # Position sizing, portfolio caps, kill switch
│   │   └── manage.py           # Exit rule evaluation (profit target, stop, DTE, delta breach)
│   │
│   ├── execution/
│   │   ├── orders.py           # Multi-leg order submission with limit repricing
│   │   └── fills.py            # Fill simulation with slippage + bid-ask spread checks
│   │
│   ├── backtest/
│   │   ├── pricing.py          # Assignment simulation + expiration settlement
│   │   ├── engine.py           # Main simulation loop
│   │   └── metrics.py          # Sharpe, Sortino, Calmar, win rate, profit factor, monthly returns
│   │
│   ├── monitoring/
│   │   ├── dashboard.py        # Flask web dashboard with REST API endpoints
│   │   └── alerts.py           # Multi-channel alert manager (console, file, email)
│   │
│   ├── main_backtest.py        # CLI entry: run backtest
│   ├── main_train_ml.py        # CLI entry: train ML model
│   └── main_trade_bot.py       # CLI entry: live/paper trading bot
│
├── data/
│   ├── cache/                  # Pickled market data (git-ignored)
│   ├── option_chains/          # Chain snapshots in parquet format (git-ignored)
│   └── trading.db              # SQLite database (git-ignored)
│
├── artifacts/
│   ├── backtests/              # Timestamped backtest reports (git-ignored)
│   ├── ml/                     # Trained models + feature manifests (git-ignored)
│   └── live_snapshots/         # Daily portfolio snapshots (git-ignored)
│
└── logs/                       # Structured JSON logs (git-ignored)
```

---

## Strategy Overview

### What It Trades

**Primary structure**: SPY 30-45 DTE put credit spreads
- Sell 0.20 delta put, buy put $5 lower
- Defined max risk per spread

**Secondary structure**: Iron condors (conditionally)
- Added when ML risk multiplier = 1.0, realized vol < 18%, and price is in neutral trend zone (between 20d and 80d SMA)
- Sell 0.20 delta put + sell 0.15 delta call, each with a $5-wide protective wing

### Entry Rules

| Parameter | Value |
|-----------|-------|
| Entry days | Monday and Thursday at 10:00 AM ET |
| DTE target | 30–45 days to expiration |
| Short put delta | 0.20 (range: 0.18–0.22) |
| Spread width | $5.00 (SPY) |
| Minimum credit | 15% of spread width ($0.75) |
| Base risk per trade | 2.5% of equity × ML risk multiplier |
| Max concurrent positions | 20 |

### Exit Rules

Positions are monitored continuously; closed on **first** trigger:

| Exit Rule | Threshold |
|-----------|-----------|
| Profit target | Mark-to-market profit ≥ 60% of initial credit |
| Stop loss | Mark-to-market loss ≥ 200% of initial credit |
| Time exit | Days to expiration ≤ 21 |
| Delta breach (put) | Short put delta > 0.35 |
| Delta breach (call) | Short call delta > 0.30 (iron condors) |

### Kill Switch

| Trigger | Action |
|---------|--------|
| Portfolio drawdown ≥ 12% from peak | Pause trading for 20 days |
| Single-day loss ≥ 4% of equity | Pause trading for 5 days |
| >10 API errors in 10 minutes | Disable until manual reset |

---

## ML Risk Regime Model

The ML model is the core risk gate for the strategy. Rather than trading with fixed size, every entry is scaled by a risk multiplier determined by the model's output.

### Prediction Target

**Y = 1** if either condition is true over the next 5 trading days:
- Maximum drawdown ≤ -2.5% from current close
- Realized volatility exceeds the trailing 60th percentile (rolling 1-year window)

### Feature Set (20+ features)

| Category | Features |
|----------|----------|
| Returns | 1d, 2d, 5d, 10d log returns |
| Realized volatility | 10d, 20d, 60d annualized realized vol |
| ATR | 14-day ATR as % of price |
| Trend | Distance from 20d and 80d SMA (%) |
| Momentum | Linear regression slope of log-price over 20d and 60d windows (annualized) |
| Intraday volatility | 15-min bar realized vol, averaged over 10d and 20d windows |
| Vol-of-vol | 60-day rolling std of 10d realized vol |
| Drawdowns | Rolling max drawdown over 20d and 60d windows |

### Training Methodology

- **Walk-forward validation**: 3-year train window, 6-month validation, rolling forward by 6 months
- **Model**: LightGBM (primary), XGBoost (fallback), sklearn GBM (final fallback)
- **Calibration**: `CalibratedClassifierCV` (isotonic regression) applied post-training for reliable probability output
- **Metrics tracked per fold**: AUC, accuracy, precision, recall, F1, confusion matrix

### Risk Multiplier Mapping

| Model Output | Risk Level | Position Size |
|---|---|---|
| Probability ≥ 65% | High | 0× (no new trades) |
| Probability 45–64% | Medium | 0.5× (half size) |
| Probability < 45% | Low | 1.0× (full size) |

---

## Backtesting Engine

The backtest simulation runs day-by-day through the historical period with a realistic, event-driven structure.

### Option Pricing

The synthetic pricer generates a full option chain each trading day using Black-Scholes with a modeled IV surface:
- **Base IV**: 30-day realized vol × 1.1 multiplier (IV premium)
- **Put skew**: +2% IV per 10% OTM for puts
- **Term structure**: +1% IV per 30 additional DTE
- Strikes generated in $1 increments across a wide range

### Fill Simulation

- Credit fills at 10% worse than mid-market (conservative slippage)
- Rejects fills if bid-ask spread exceeds 20% of mid (illiquid options)
- $0.50/contract commission + $0.05 regulatory fee applied to all legs

### Assignment Simulation

For short legs with DTE ≤ 3 that are sufficiently ITM with minimal extrinsic value:
- Assigns long stock at strike price
- Simulates liquidation at next open with 0.1% slippage
- Long protective leg settled at intrinsic value

### Expiration Settlement

At expiration, each leg is settled at intrinsic value (European-style settlement for simplicity). Positions not closed by exit rules are force-closed at backtest end.

### Performance Metrics

Sharpe ratio, Sortino ratio, Calmar ratio, max drawdown, win rate, profit factor, average win/loss, largest win/loss, average DTE at entry, average days held, and monthly return breakdown.

---

## Live Trading Bot

The trading bot connects to Alpaca's paper or live trading API and runs on a daily schedule.

### Daily Schedule (ET)

| Time | Action |
|------|--------|
| 09:25 | Pre-market prep: sync positions, check kill switch |
| 09:40 | ML inference: compute today's risk multiplier |
| 10:00 | Entry check (Mon/Thu only): scan for spread opportunities |
| Every 60s | Exit monitoring: reprice all open positions |
| 15:55 | EOD check: handle expiring positions |
| 16:05 | Daily snapshot: save portfolio state to disk |

### Order Execution

- Limit orders for each leg at mid-market, with automatic repricing (up to 3 attempts, 2-tick improvement per retry)
- 120-second timeout before cancel and retry
- All fills and events written to SQLite database
- Positions reconciled against Alpaca's reported state at each cycle

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3.11+ |
| ML | LightGBM, XGBoost, scikit-learn |
| Data | pandas, NumPy, SciPy |
| Brokerage API | alpaca-py |
| Database | SQLite via SQLAlchemy 2.0 |
| Config validation | Pydantic v2 |
| Web dashboard | Flask 3.0 |
| Market calendar | pandas-market-calendars |
| Logging | python-json-logger (structured JSON) |
| Scheduling | schedule |

---

## Installation

### Prerequisites

- Python 3.11+
- Alpaca account (paper trading is free; [sign up here](https://alpaca.markets/))
- 8 GB+ RAM recommended for full backtesting

### Setup

```bash
# 1. Clone the repo
git clone https://github.com/a-drain-on-life/spy-spread-trader.git
cd spy-spread-trader

# 2. Create and activate virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set up credentials
cp .env.example .env
# Edit .env and add your Alpaca API key and secret

# 5. Initialize the database
python -c "from src.common.db import Database; db = Database('./data/trading.db'); db.init_db()"
```

---

## Configuration

All parameters live in `config.yaml`. Nothing is hard-coded. Key sections:

```yaml
trading:
  mode: "paper"               # "paper" or "live"
  initial_capital: 30000.0

strategy:
  entry_days: ["Monday", "Thursday"]
  dte_range: [30, 45]
  put_spread:
    short_delta_target: 0.20
    width_spy: 5.0
  exits:
    profit_target_pct: 0.60
    stop_loss_multiplier: 2.00
    time_exit_dte: 21

risk:
  base_risk_per_trade_pct: 0.025
  max_total_open_risk_pct: 0.25
  kill_switch:
    max_drawdown_pct: 0.12
    max_daily_loss_pct: 0.04

ml:
  enabled: true
  risk_thresholds:
    high_risk_prob: 0.65
    medium_risk_prob: 0.45
```

---

## Usage

### 1. Train the ML Model

```bash
python src/main_train_ml.py \
    --config config.yaml \
    --underlying SPY \
    --lookback-years 5
```

Fetches 5 years of daily + intraday SPY data, runs walk-forward training, saves model and feature manifest to `./artifacts/ml/latest/`.

### 2. Run a Backtest

```bash
python src/main_backtest.py \
    --config config.yaml \
    --start-date 2019-01-01 \
    --end-date 2024-12-31 \
    --underlying SPY
```

Generates timestamped results in `./artifacts/backtests/` including:
- `report.md` — full performance report
- `equity_curve.csv` — daily equity and position count
- `trades.csv` — every trade with entry/exit details
- `monthly_returns.csv` — monthly P&L breakdown

### 3. Paper Trade

```bash
python src/main_trade_bot.py \
    --config config.yaml \
    --mode paper
```

Runs indefinitely on market days. Stop with `Ctrl+C`.

### 4. View the Dashboard

```bash
python -c "
from src.monitoring.dashboard import TradingDashboard
from src.common.db import Database
db = Database('./data/trading.db')
TradingDashboard(db).run()
"
```

Open `http://127.0.0.1:5000` in a browser.

### 5. Go Live

```bash
# Requires confirmation prompt — uses real capital
python src/main_trade_bot.py --mode live
```

### Advanced Usage

```bash
# Backtest a specific stress period (COVID crash)
python src/main_backtest.py \
    --start-date 2020-01-01 \
    --end-date 2020-06-30

# Backtest without ML (baseline comparison)
# Set ml.enabled: false in config.yaml first
python src/main_backtest.py

# Export all trades to CSV
python -c "
from src.common.db import Database
import pandas as pd
db = Database('./data/trading.db')
pd.DataFrame([vars(t) for t in db.get_trades()]).to_csv('trades_export.csv', index=False)
"

# Retrain with more history
python src/main_train_ml.py --lookback-years 7
```

---

## Backtest Results

All backtests run against SPY with a $30,000 starting account using synthetic Black-Scholes pricing.

> **Note on synthetic pricing**: Because Alpaca does not provide historical option chain data, all option prices in the backtest are generated from a calibrated Black-Scholes model with an IV surface (put skew + term structure). Real historical fills would differ. The results below reflect the mechanics of the system under this pricing model, not a guarantee of live performance.

### Latest Run (2019–2024)

| Metric | Value |
|--------|-------|
| Initial Capital | $30,000 |
| Final Equity | $26,266 |
| Total Return | -12.45% |
| Max Drawdown | -14.71% |
| Sharpe Ratio | -2.37 |
| Sortino Ratio | -0.62 |
| Total Trades | 199 |
| Win Rate | 67.3% |
| Avg Win | $43.60 |
| Avg Loss | $-147.33 |
| Profit Factor | 0.30 |
| Avg DTE at Entry | 37.8 days |
| Avg Days Held | 11.1 days |

The strategy shows a characteristic problem: high win rate but poor reward-to-risk — the average loss is 3.4× the average win. This is the core tension in premium selling strategies, and the current parameter set does not overcome it. The win/loss asymmetry is partly a function of the stop-loss multiplier (2.0× credit vs. a 60% profit target), and partly a consequence of synthetic IV assumptions inflating option prices relative to actual fills. This is an active area of iteration.

---

## Known Limitations

### Option Chain Data
Alpaca does not provide historical option chain data. All backtest prices are synthetic (Black-Scholes). Real fills in live trading will differ — potentially significantly in high-volatility periods where model IV assumptions break down.

### Intraday Exit Resolution
Backtest exits are checked once per day at EOD. In live trading, exits run every 60 seconds. A stop-loss trigger that would have fired at 11am may not be reflected until EOD in the backtest, skewing stop-loss P&L results.

### Multi-Leg Execution
Alpaca may not support atomic multi-leg option orders. The current implementation submits each leg individually, which introduces leg execution risk (partial fills, price slippage between legs). Production use would need a proper combo order solution.

### Assignment Model
Assignment is modeled deterministically: triggered if DTE ≤ 3, ITM, and extrinsic < $0.05. Real assignment is probabilistic and depends on dividends, borrowing costs, and counterparty behavior.

### No Liquidity or Market Impact Modeling
Assumes unlimited liquidity at quoted prices. Suitable for SPY (highly liquid) but would need adjustment for less liquid underlyings.

---

## Project Status

This is an actively developed personal research project. It is fully functional end-to-end:

- [x] Data pipeline (daily + intraday, with caching)
- [x] Feature engineering (20+ features, intraday vol fallback)
- [x] ML training with walk-forward validation and calibration
- [x] Synthetic option pricing with IV surface model
- [x] Full backtest engine with realistic fills, costs, and assignment
- [x] Live/paper trading bot with scheduling and order management
- [x] SQLite persistence with SQLAlchemy ORM
- [x] Flask monitoring dashboard
- [x] Structured logging and alerting

**In progress / planned**:
- [ ] Improve stop-loss calibration to address win/loss asymmetry
- [ ] Add real option chain data source (CBOE or ORATS) for higher-fidelity backtests
- [ ] Intraday exit simulation in backtest
- [ ] Expand to QQQ and IWM
- [ ] Email/Discord alert integration

---

## License

MIT License — use at your own risk.

---

## Disclaimer

**Trading involves substantial risk of loss.** This software is provided as-is without warranty. Past backtest performance does not predict future results. Options trading is not suitable for all investors. Never risk capital you cannot afford to lose. Paper trade extensively before going live.
