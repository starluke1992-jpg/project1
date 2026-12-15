"""回测引擎：每周用过去 N 周的协方差做等风险贡献（ERC），再整体缩放到目标波动。

时间约定：第 t 周持有的仓位，只用第 t 周之前（截至上周五收盘）的数据计算，
第 t 周的收益 = 仓位 · 第 t 周各资产超额收益 − 调仓成本 + 现金收益。
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

ASSETS = ("CN_EQ", "BOND", "CN_COMM", "GOLD")
LABELS = {"CN_EQ": "A股(沪深300)", "BOND": "国债期货", "CN_COMM": "商品篮子", "GOLD": "黄金"}
BOND_COLUMNS = {"30y": "CN_30Y", "10y": "CN_10Y"}
WEEKS = 52


@dataclass
class Params:
    target_vol: float = 0.16        # 年化目标波动（事前）；原文给了 16% 和 8% 两档
    cov_window: int = 52            # 协方差回看周数
    max_leverage: float = 6.0       # 总杠杆（各资产名义仓位绝对值之和）上限
    cost_bps: float = 5.0           # 每单位换手的交易成本（基点）
    weighting: str = "erc"          # "erc" 等风险贡献；"invvol" 简单反波动率（忽略相关性）
    budgets: tuple = (0.25, 0.25, 0.25, 0.25)  # 风险预算，顺序同 ASSETS
    cash_rate: float = 0.016        # 年化现金利率
    bond: str = "30y"               # "30y" 30年国债期货；"10y" 10年国债期货


def erc_weights(cov, budgets=None, max_iter: int = 1000, tol: float = 1e-12) -> np.ndarray:
    """风险预算权重：每个资产的风险贡献 w_i (Σw)_i / w'Σw 等于预算 b_i。

    用循环坐标下降求解 min ½y'Σy − Σ b_i ln y_i（凸问题，每一步都有正的闭式解），
    再把 y 归一化成权重（和为 1）。
    """
    cov = np.asarray(cov, dtype=float)
    n = cov.shape[0]
    b = np.full(n, 1.0 / n) if budgets is None else np.asarray(budgets, dtype=float) / np.sum(budgets)
    y = 1.0 / np.sqrt(np.diag(cov))
    for _ in range(max_iter):
        y_old = y.copy()
        for k in range(n):
            c = cov[k] @ y - cov[k, k] * y[k]
            y[k] = (-c + np.sqrt(c * c + 4.0 * cov[k, k] * b[k])) / (2.0 * cov[k, k])
        if np.max(np.abs(y - y_old)) <= tol * np.max(np.abs(y)):
            break
    return y / y.sum()


def risk_contributions(w, cov) -> np.ndarray:
    """各资产的风险贡献占比（和为 1）。"""
    w = np.asarray(w, dtype=float)
    m = np.asarray(cov, dtype=float) @ w
    return w * m / (w @ m)


def target_weights(hist: pd.DataFrame, p: Params) -> np.ndarray:
    """hist：过去 cov_window 周的周度超额收益（列顺序同 ASSETS）。返回占净值的名义仓位。"""
    S = hist.cov().values * WEEKS
    if p.weighting == "erc":
        w = erc_weights(S, p.budgets)
    elif p.weighting == "invvol":
        w = np.asarray(p.budgets, dtype=float) / np.sqrt(np.diag(S))
    else:
        raise ValueError(f"未知的 weighting：{p.weighting}")
    w = w * p.target_vol / np.sqrt(w @ S @ w)
    gross = np.abs(w).sum()
    if gross > p.max_leverage:
        w = w * p.max_leverage / gross
    return w


@dataclass
class BacktestResult:
    nav: pd.Series            # 净值，第一个点是建仓日（=1）
    returns: pd.Series        # 周度总收益（含现金收益，扣成本）
    excess: pd.Series         # 周度超额收益（相对现金，扣成本）
    weights: pd.DataFrame     # 每周持有的名义仓位（占净值，倍）
    contrib: pd.DataFrame     # 各资产每周的收益贡献（仓位 × 超额收益）
    turnover: pd.Series       # 每周换手（名义仓位变化的绝对值之和）
    cost: pd.Series           # 每周成本
    next_weights: pd.Series   # 用截至最后一周的数据算出的下一周目标仓位
    params: Params


def asset_returns(weekly: pd.DataFrame, bond: str = "30y") -> pd.DataFrame:
    col = BOND_COLUMNS[bond]
    return weekly[["CN_EQ", col, "CN_COMM", "GOLD"]].rename(columns={col: "BOND"}).dropna()


def run_backtest(weekly: pd.DataFrame, p: Params = None, start=None, end=None) -> BacktestResult:
    """weekly：周度超额收益面板（列 CN_EQ、CN_30Y/CN_10Y、CN_COMM、GOLD）。

    start：建仓日，第一周收益从它之后的那一周开始（默认：数据允许的最早一周）。
    end：最后一周（含）。
    """
    p = p or Params()
    R = asset_returns(weekly, p.bond)
    if end is not None:
        R = R[R.index <= pd.Timestamp(end)]
    L = p.cov_window
    if len(R) <= L:
        raise ValueError(f"数据只有 {len(R)} 周，不够 {L} 周的协方差窗口")
    first = L if start is None else max(L, int(np.searchsorted(R.index, pd.Timestamp(start), side="right")))
    if first >= len(R):
        raise ValueError("建仓日之后没有数据")

    n = len(ASSETS)
    W, C, turn, cost = [], [], [], []
    w_prev = np.zeros(n)  # 第一周从空仓建仓，建仓也计成本
    for i in range(first, len(R)):
        w = target_weights(R.iloc[i - L:i], p)
        t = np.abs(w - w_prev).sum()
        W.append(w)
        C.append(w * R.iloc[i].values)
        turn.append(t)
        cost.append(p.cost_bps * 1e-4 * t)
        w_prev = w

    dates = R.index[first:]
    weights = pd.DataFrame(W, index=dates, columns=ASSETS)
    contrib = pd.DataFrame(C, index=dates, columns=ASSETS)
    turnover = pd.Series(turn, index=dates, name="turnover")
    cost = pd.Series(cost, index=dates, name="cost")
    excess = (contrib.sum(axis=1) - cost).rename("excess")
    returns = (excess + p.cash_rate / WEEKS).rename("return")
    nav = pd.concat([pd.Series([1.0], index=[R.index[first - 1]]), (1 + returns).cumprod()]).rename("nav")
    next_w = pd.Series(target_weights(R.iloc[len(R) - L:], p), index=ASSETS, name="next_weights")
    return BacktestResult(nav, returns, excess, weights, contrib, turnover, cost, next_w, p)
