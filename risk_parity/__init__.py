"""风险平价回测。

- V1：中国四资产（A股 / 长期国债 / 商品 / 黄金）等风险贡献 + 目标波动
- V2：全球九资产风险平价 + 多周期趋势跟踪
"""
from .data import daily_excess_returns, load_prices, load_weekly, weekly_returns
from .engine import (ASSETS, V1_ASSETS, V2_ASSETS, BacktestResult, Params, class_budgets, erc_weights,
                     risk_contributions, run_backtest, target_positions, target_weights, trend_signal)
from .report import (attribution, calendar_returns, compare_nav, grouped_attribution, load_nav_csv, perf_stats,
                     yearly_table)

__all__ = [
    "ASSETS", "V1_ASSETS", "V2_ASSETS", "BacktestResult", "Params", "attribution", "calendar_returns",
    "class_budgets", "compare_nav", "daily_excess_returns", "erc_weights", "grouped_attribution", "load_nav_csv",
    "load_prices", "load_weekly", "perf_stats", "risk_contributions", "run_backtest", "target_positions",
    "target_weights", "trend_signal", "weekly_returns", "yearly_table",
]
