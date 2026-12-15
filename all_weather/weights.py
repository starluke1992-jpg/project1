"""组合权重：风险预算求解器 + 各策略。

所有策略都只接收调仓日当天可用资产的协方差矩阵（年化），返回占净值比例的权重。
权重之和为 1 表示满仓不加杠杆；大于 1 的部分按现金利率 + 融资利差借入。
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .universe import QUADRANTS


def risk_budget(cov: np.ndarray, budget=None, tol: float = 1e-12, max_iter: int = 10_000) -> np.ndarray:
    """风险预算组合：各资产的风险贡献占比等于 budget（默认等风险贡献，ERC）。

    用循环坐标下降（Griveau-Billion, Richard & Roncalli 2013）求解凸问题
        min 0.5·y'Σy − Σ b_i·ln(y_i)，   w = y / Σy
    一阶条件 y_i·(Σy)_i = b_i，即风险贡献与 b_i 成比例。只做多，不需要 scipy。
    """
    cov = np.asarray(cov, dtype=float)
    n = cov.shape[0]
    b = np.full(n, 1.0 / n) if budget is None else np.asarray(budget, dtype=float) / np.sum(budget)
    var = np.diag(cov)
    if np.any(var <= 0):
        raise ValueError("协方差矩阵对角线必须为正")
    y = np.sqrt(b) / np.sqrt(var)
    for _ in range(max_iter):
        prev = y.copy()
        for i in range(n):
            c = cov[i] @ y - var[i] * y[i]
            y[i] = (-c + np.sqrt(c * c + 4 * var[i] * b[i])) / (2 * var[i])
        if np.max(np.abs(y - prev)) <= tol * np.max(y):
            break
    return y / y.sum()


def risk_contributions(w, cov) -> np.ndarray:
    """各资产对组合方差的贡献占比，合计为 1。"""
    w, cov = np.asarray(w, dtype=float), np.asarray(cov, dtype=float)
    return w * (cov @ w) / (w @ cov @ w)


def portfolio_vol(w, cov) -> float:
    w = np.asarray(w, dtype=float)
    return float(np.sqrt(w @ np.asarray(cov, dtype=float) @ w))


class Strategy:
    """子类需要有 name、universe 属性。"""

    def ready(self, available) -> bool:
        """调仓日可用资产（有足够历史数据）是否足以构建组合。"""
        return any(t in available for t in self.universe)

    def weights(self, cov: pd.DataFrame) -> pd.Series:
        raise NotImplementedError


@dataclass
class FixedWeights(Strategy):
    name: str
    target: dict

    @property
    def universe(self):
        return tuple(self.target)

    def ready(self, available):
        return all(t in available for t in self.target)

    def weights(self, cov):
        return pd.Series(self.target, dtype=float)


@dataclass
class EqualWeight(Strategy):
    name: str
    universe: tuple

    def weights(self, cov):
        assets = [t for t in self.universe if t in cov.index]
        return pd.Series(1.0 / len(assets), index=assets)


def _scale_to_vol(w: pd.Series, cov: pd.DataFrame, target_vol, max_leverage) -> pd.Series:
    if not target_vol:
        return w
    vol = portfolio_vol(w.values, cov.loc[w.index, w.index].values)
    return w * min(target_vol / vol, max_leverage / w.sum())


@dataclass
class RiskParity(Strategy):
    """普通风险平价：资产之间等风险贡献。"""
    name: str
    universe: tuple
    target_vol: float | None = None
    max_leverage: float = 3.0

    def weights(self, cov):
        assets = [t for t in self.universe if t in cov.index]
        sub = cov.loc[assets, assets]
        w = pd.Series(risk_budget(sub.values), index=assets)
        return _scale_to_vol(w, sub, self.target_vol, self.max_leverage)


@dataclass
class AllWeather(Strategy):
    """四象限全天候。

    1. 每个象限内，对属于它的资产做等风险贡献，得到一个子组合，并缩放到单位波动率；
    2. 把四个子组合看成四个“资产”，再做一次等风险贡献，使每个象限对组合风险的贡献各占 1/4；
    3. 子组合权重相加得到资产权重（满仓，合计 100%）；
    4. 给了 target_vol 时，整体加杠杆到目标波动率（不超过 max_leverage 倍）。
    """
    name: str
    quadrant_map: dict
    target_vol: float | None = None
    max_leverage: float = 3.0
    last_quadrant_risk: dict = field(default_factory=dict, repr=False)

    @property
    def universe(self):
        out = []
        for tickers in self.quadrant_map.values():
            out += [t for t in tickers if t not in out]
        return tuple(out)

    def ready(self, available):
        return all(any(t in available for t in ts) for ts in self.quadrant_map.values())

    def weights(self, cov):
        assets = [t for t in self.universe if t in cov.index]
        sub = cov.loc[assets, assets].values
        cols, names = [], []
        for q in QUADRANTS:
            idx = [assets.index(t) for t in self.quadrant_map.get(q, []) if t in assets]
            if not idx:
                continue
            v = risk_budget(sub[np.ix_(idx, idx)])
            col = np.zeros(len(assets))
            col[idx] = v / portfolio_vol(v, sub[np.ix_(idx, idx)])
            cols.append(col)
            names.append(q)
        basis = np.column_stack(cols)                 # 资产 × 象限：每列是一个单位波动率的子组合
        quad_cov = basis.T @ sub @ basis
        u = risk_budget(quad_cov)
        w = basis @ u
        u, w = u / w.sum(), w / w.sum()
        self.last_quadrant_risk = dict(zip(names, risk_contributions(u, quad_cov)))
        return _scale_to_vol(pd.Series(w, index=assets), cov.loc[assets, assets],
                             self.target_vol, self.max_leverage)
