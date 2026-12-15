"""中国四资产风险平价（V1）回测：A股 / 长期国债 / 商品 / 黄金，等风险贡献 + 目标波动。"""
from .data import daily_excess_returns, load_prices, load_weekly, weekly_returns
from .engine import ASSETS, BacktestResult, Params, erc_weights, risk_contributions, run_backtest, target_weights
from .report import attribution, calendar_returns, compare_nav, load_nav_csv, perf_stats, yearly_table

__all__ = [
    "ASSETS", "BacktestResult", "Params", "attribution", "calendar_returns", "compare_nav",
    "daily_excess_returns", "erc_weights", "load_nav_csv", "load_prices", "load_weekly", "perf_stats",
    "risk_contributions", "run_backtest", "target_weights", "weekly_returns", "yearly_table",
]
