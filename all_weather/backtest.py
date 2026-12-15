"""日频回测引擎。

- 调仓日收盘时，用截至当天（含）过去 lookback 个交易日的日收益估计协方差，算出目标权重；
  从下一个交易日开始按新权重持有，不使用未来数据。
- 两次调仓之间权重随价格漂移（不每天再平衡）。
- 交易成本 = 单边换手 Σ|目标权重 − 当前权重| × cost_bps，在调仓日从净值中扣除。
- 现金部分（1 − Σ权重）按前一天的现金利率计息；为负时即借钱加杠杆，利率为现金利率 + 融资利差。
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .weights import AllWeather, Strategy

TRADING_DAYS = 252


@dataclass(frozen=True)
class Config:
    lookback: int = 252            # 估计协方差用的交易日数
    rebalance: str = "M"           # M 月末 / Q 季末 / W 周末
    cost_bps: float = 5.0          # 单边交易成本（基点）
    financing_spread: float = 0.005  # 杠杆部分在现金利率之上多付的年化利差
    start: str | None = None
    end: str | None = None


@dataclass
class Result:
    name: str
    nav: pd.Series
    returns: pd.Series
    cash_returns: pd.Series
    leverage: pd.Series            # 每日总敞口 Σ|权重|
    weights: pd.DataFrame          # 每个调仓日的目标权重
    turnover: pd.Series            # 每个调仓日的单边换手
    quadrant_risk: pd.DataFrame = field(default_factory=pd.DataFrame)  # 全天候：各象限风险贡献


def rebalance_dates(index: pd.DatetimeIndex, freq: str = "M") -> pd.DatetimeIndex:
    """每个周期（月/季/周）的最后一个交易日。"""
    period = {"M": "M", "Q": "Q", "W": "W"}[freq.upper()]
    s = pd.Series(index, index=index)
    return pd.DatetimeIndex(s.groupby(index.to_period(period)).max().values)


def available_assets(prices: pd.DataFrame, pos: int, lookback: int) -> list:
    """第 pos 行时，已经有至少 lookback 个日收益的资产。"""
    first = prices.notna().to_numpy().argmax(axis=0)
    has_data = prices.notna().to_numpy().any(axis=0)
    return [c for c, f, h in zip(prices.columns, first, has_data) if h and pos - f >= lookback]


def run(prices: pd.DataFrame, cash_rate: pd.Series, strategies: list, cfg: Config = Config()) -> dict:
    """在同一区间、同一调仓日上回测多个策略，返回 {策略名: Result}。

    回测从第一个“所有策略都能建仓”的调仓日开始（不早于 cfg.start）。
    """
    prices = prices.loc[: cfg.end] if cfg.end else prices
    prices = prices.dropna(how="all")
    rets = prices.pct_change(fill_method=None)
    cash_rate = cash_rate.reindex(prices.index).ffill().bfill()

    dates = prices.index
    # 数据的最后一天不调仓：之后没有持有期，而且它不一定是真正的月末（数据截断时会被误当成月末）
    rebal = [d for d in rebalance_dates(dates, cfg.rebalance)
             if d != dates[-1] and (not cfg.start or d >= pd.Timestamp(cfg.start))]
    pos_of = {d: i for i, d in enumerate(dates)}

    covs, start = {}, None
    for d in rebal:
        pos = pos_of[d]
        avail = available_assets(prices, pos, cfg.lookback)
        if start is None:
            if not all(s.ready(avail) for s in strategies):
                continue
            start = d
        window = rets.iloc[pos - cfg.lookback + 1: pos + 1][avail]
        covs[d] = window.cov() * TRADING_DAYS
    if start is None:
        raise ValueError("没有一个调仓日能让所有策略建仓：数据太短，或 lookback 太长")

    dt_days = pd.Series(dates, index=dates).diff().dt.days.fillna(0).to_numpy()
    cash_ret = cash_rate.shift(1).bfill().to_numpy() * dt_days / 365
    borrow_ret = cash_ret + cfg.financing_spread * dt_days / 365
    return {s.name: _run_one(s, rets, cash_ret, borrow_ret, covs, pos_of[start], cfg) for s in strategies}


def _run_one(strategy: Strategy, rets, cash_ret, borrow_ret, covs, start_pos, cfg) -> Result:
    dates, cols = rets.index, list(rets.columns)
    r = rets.fillna(0.0).to_numpy()
    n_days = len(dates)
    nav = np.empty(n_days - start_pos)
    port = np.zeros(n_days - start_pos)
    lev = np.zeros(n_days - start_pos)
    w = np.zeros(len(cols))
    cash = 1.0
    value = 1.0
    weights, turnover, quad = {}, {}, {}
    for k, i in enumerate(range(start_pos, n_days)):
        if k > 0:
            c_ret = cash_ret[i] if cash >= 0 else borrow_ret[i]
            pr = w @ r[i] + cash * c_ret
            value *= 1 + pr
            port[k] = pr
            w = w * (1 + r[i]) / (1 + pr)
            cash = cash * (1 + c_ret) / (1 + pr)
        d = dates[i]
        if d in covs:
            target = strategy.weights(covs[d]).reindex(cols).fillna(0.0).to_numpy()
            to = np.abs(target - w).sum()
            cost = to * cfg.cost_bps / 1e4
            value *= 1 - cost
            port[k] = (1 + port[k]) * (1 - cost) - 1
            w, cash = target, 1.0 - target.sum()
            weights[d], turnover[d] = target, to
            if isinstance(strategy, AllWeather):
                quad[d] = strategy.last_quadrant_risk
        nav[k] = value
        lev[k] = np.abs(w).sum()
    idx = dates[start_pos:]
    return Result(
        name=strategy.name,
        nav=pd.Series(nav, index=idx, name=strategy.name),
        returns=pd.Series(port, index=idx, name=strategy.name),
        cash_returns=pd.Series(cash_ret[start_pos:], index=idx),
        leverage=pd.Series(lev, index=idx),
        weights=pd.DataFrame(weights, index=cols).T.loc[:, lambda x: (x != 0).any()],
        turnover=pd.Series(turnover),
        quadrant_risk=pd.DataFrame(quad).T,
    )
