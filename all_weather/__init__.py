"""桥水全天候（四象限风险平价）回测：美股 ETF 与 A 股 ETF。"""
from .backtest import Config, Result, run
from .data import load_cash_rate, load_prices
from .universe import CN, MARKETS, US
from .weights import AllWeather, EqualWeight, FixedWeights, RiskParity, risk_budget, risk_contributions

__all__ = [
    "AllWeather", "CN", "Config", "EqualWeight", "FixedWeights", "MARKETS", "Result", "RiskParity", "US",
    "load_cash_rate", "load_prices", "risk_budget", "risk_contributions", "run",
]
