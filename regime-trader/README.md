# regime-trader

HMM-based volatility-regime trading bot for US equities via Alpaca.

## Architecture

```
market data → feature engineering → HMM engine (regime)
                                          ↓
                              regime strategies (allocation targets)
                                          ↓
                              risk manager (position limits, circuit breakers)
                                          ↓
                              signal generator → order executor → Alpaca
```

## Quick start

```bash
# 1. Create virtual environment
python -m venv .venv && source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure credentials
cp .env.example .env          # fill in ALPACA_API_KEY / ALPACA_SECRET_KEY
cp config/credentials.yaml.example config/credentials.yaml  # optional alternate

# 4. Review settings
vi config/settings.yaml       # paper_trading: true by default

# 5. Run (paper trading)
python main.py
```

## Backtesting

```python
from backtest.backtester import Backtester, BacktestConfig
# see backtest/ for full usage
```

## Testing

```bash
pytest tests/
```

## Project structure

| Path | Purpose |
|------|---------|
| `core/hmm_engine.py` | GaussianHMM fitting, BIC model selection, regime labelling |
| `core/regime_strategies.py` | Allocation fractions per regime |
| `core/risk_manager.py` | Position limits, leverage, drawdown circuit breakers |
| `core/signal_generator.py` | Orchestrates the full pipeline per bar |
| `broker/alpaca_client.py` | Alpaca REST/WebSocket wrapper |
| `broker/order_executor.py` | Order placement and cancellation |
| `broker/position_tracker.py` | Live position and NAV tracking |
| `data/market_data.py` | Historical and live OHLCV fetching |
| `data/feature_engineering.py` | Returns, vol, ATR, volume z-score |
| `backtest/backtester.py` | Walk-forward backtester |
| `backtest/performance.py` | Sharpe, drawdown, regime breakdown metrics |
| `backtest/stress_test.py` | Crash injection, gap simulation |
| `monitoring/` | Logger, Rich dashboard, rate-limited alerts |
