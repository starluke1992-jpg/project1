"""回测引擎：每周用过去的周收益估计协方差（默认指数加权），做等风险贡献（ERC），再整体缩放到目标波动。

两个策略：
- V1：中国四资产（A股 / 国债期货 / 商品 / 黄金）风险平价
- V2：全球九资产风险平价 + 趋势跟踪。风险平价部分按资产类别分配风险预算（股票、债券、商品、黄金各 25%，
  类别内再等分）；趋势部分按多个回看期的涨跌方向投票，可多可空。两部分按 trend_weight 混合后再缩放到目标波动

时间约定：第 t 周持有的仓位，只用第 t 周之前（截至上周五收盘）的数据计算，
第 t 周的收益 = 仓位 · 第 t 周各资产超额收益 − 调仓成本 + 现金收益。
"""
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

V1_ASSETS = ("CN_EQ", "BOND", "CN_COMM", "GOLD")
V2_ASSETS = ("CN_EQ", "US_EQ", "JP_EQ", "IN_EQ", "BOND", "US_BOND", "CN_COMM", "GL_COMM", "GOLD")
ASSETS = V1_ASSETS
STRATEGIES = {"v1": V1_ASSETS, "v2": V2_ASSETS}
CLASSES = {"CN_EQ": "股票", "US_EQ": "股票", "JP_EQ": "股票", "IN_EQ": "股票", "BOND": "债券", "US_BOND": "债券",
           "CN_COMM": "商品", "GL_COMM": "商品", "GOLD": "黄金"}
CLASS_ORDER = ("股票", "债券", "商品", "黄金")
LABELS = {"CN_EQ": "A股(沪深300)", "BOND": "国债期货", "CN_COMM": "商品篮子", "GOLD": "黄金"}
LABELS_V2 = {"CN_EQ": "A股", "US_EQ": "美股", "JP_EQ": "日股", "IN_EQ": "印度股", "BOND": "中国国债",
             "US_BOND": "美国国债", "CN_COMM": "中国商品", "GL_COMM": "全球商品", "GOLD": "黄金"}
BOND_COLUMNS = {"30y": "CN_30Y", "10y": "CN_10Y"}
US_BOND_COLUMNS = {"30y": "US_30Y", "10y": "US_10Y"}
WEEKS = 52
# V2 趋势部分的默认权重。对照实盘净值，在 0 / 0.25 / 0.5 / 0.75 / 1 里跟踪效果最好的一档（见 README）
V2_TREND_WEIGHT = 0.25
EWMA_HALFLIVES = 8  # 指数加权时最多回看 8 个半衰期（更早的数据权重合计不到 0.4%）


def labels_for(strategy: str) -> dict:
    return LABELS if strategy == "v1" else LABELS_V2


def class_budgets(assets) -> np.ndarray:
    """默认风险预算：各资产类别等分，类别内再等分。V1 每个资产自成一类，就是各 25%。"""
    cls = [CLASSES[a] for a in assets]
    n_cls = len(set(cls))
    return np.array([1.0 / n_cls / cls.count(c) for c in cls])


@dataclass
class Params:
    target_vol: float = 0.16        # 年化目标波动（事前）；原文给了 16% 和 8% 两档
    cov_method: str = "ewma"        # "ewma" 指数加权；"window" 等权滚动窗口
    halflife: float = 18.0          # 指数加权的半衰期（周）。18 周与 52 周等权窗口的平均数据年龄相同（约 25.5 周）
    cov_window: int = 52            # 等权窗口的长度（周）；指数加权时是开始交易前至少需要的周数
    max_leverage: float = 6.0       # 总杠杆（各资产名义仓位绝对值之和）上限
    cost_bps: float = 5.0           # 每单位换手的交易成本（基点）
    weighting: str = "erc"          # "erc" 等风险贡献；"invvol" 简单反波动率（忽略相关性）
    budgets: tuple = None           # 风险预算，顺序同资产列表；默认按资产类别等分（见 class_budgets）
    cash_rate: float = 0.016        # 年化现金利率
    bond: str = "30y"               # "30y" 30年国债期货（V2 的美债用 TLT）；"10y" 10年国债期货（V2 的美债用 IEF）
    strategy: str = "v1"            # "v1" 中国四资产；"v2" 全球九资产 + 趋势跟踪
    trend_weight: float = None      # 趋势部分的权重（0 ~ 1）；默认 V1 为 0，V2 为 0.25（V2_TREND_WEIGHT）
    trend_lookbacks: tuple = (4, 13, 26, 52)  # 趋势信号的回看期（周）

    def __post_init__(self):
        if self.strategy not in STRATEGIES:
            raise ValueError(f"未知的 strategy：{self.strategy}")
        if self.trend_weight is None:
            self.trend_weight = V2_TREND_WEIGHT if self.strategy == "v2" else 0.0
        if not 0.0 <= self.trend_weight <= 1.0:
            raise ValueError("trend_weight 应在 0 ~ 1 之间")
        if self.budgets is not None and len(self.budgets) != len(self.assets):
            raise ValueError(f"budgets 应有 {len(self.assets)} 个数，顺序同 {self.assets}")

    @property
    def assets(self) -> tuple:
        return STRATEGIES[self.strategy]

    def risk_budgets(self) -> np.ndarray:
        if self.budgets is None:
            return class_budgets(self.assets)
        b = np.asarray(self.budgets, dtype=float)
        return b / b.sum()

    def min_history(self) -> int:
        """开始交易前至少需要的周数。"""
        return max(self.cov_window, max(self.trend_lookbacks) if self.trend_weight > 0 else 0)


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


def ewma_cov(X, halflife: float) -> np.ndarray:
    """指数加权协方差（按行从旧到新排列，最新一行权重最大）。

    权重 ∝ λ^k，k 是距最新一行的周数，λ = 0.5^(1/半衰期)；先减去加权均值，
    再除以 1 − Σw²（w 为归一化权重）做无偏修正。所有权重相同时就是普通的样本协方差，
    结果与 pandas 的 ewm(halflife=..., adjust=True).cov(bias=False) 一致。
    """
    X = np.asarray(X, dtype=float)
    lam = 0.5 ** (1.0 / halflife)
    w = lam ** np.arange(len(X) - 1, -1, -1)
    w /= w.sum()
    Xc = X - w @ X
    return (Xc * w[:, None]).T @ Xc / (1.0 - w @ w)


def lookback_weeks(p: Params) -> int:
    """估计协方差（和趋势信号）时最多用多少周的数据。"""
    if p.cov_method == "window":
        return p.min_history()
    if p.cov_method == "ewma":
        return max(p.min_history(), math.ceil(EWMA_HALFLIVES * p.halflife))
    raise ValueError(f"未知的 cov_method：{p.cov_method}")


def estimate_cov(hist: pd.DataFrame, p: Params) -> np.ndarray:
    """年化协方差。hist：估计用的周度超额收益，按时间从旧到新。"""
    if p.cov_method == "window":
        return hist.iloc[-p.cov_window:].cov().values * WEEKS
    if p.cov_method == "ewma":
        return ewma_cov(hist.values, p.halflife) * WEEKS
    raise ValueError(f"未知的 cov_method：{p.cov_method}")


def trend_signal(hist, lookbacks=(4, 13, 26, 52)) -> np.ndarray:
    """趋势信号：每个回看期按过去 L 周的累计超额收益方向投一票（涨 +1、跌 −1），取平均，在 −1 ~ +1 之间。"""
    X = np.asarray(hist, dtype=float)
    if len(X) < max(lookbacks):
        raise ValueError(f"数据只有 {len(X)} 周，不够最长 {max(lookbacks)} 周的回看期")
    votes = [np.sign(np.prod(1.0 + X[-L:], axis=0) - 1.0) for L in lookbacks]
    return np.mean(votes, axis=0)


def target_positions(hist: pd.DataFrame, p: Params):
    """hist：建仓前的周度超额收益（列顺序同 p.assets）。返回 (总仓位, 其中趋势部分)，都是占净值的名义仓位。

    1. 风险平价部分：按风险预算 b 做等风险贡献（或反波动率），缩放到事前波动 = 1
    2. 趋势部分：仓位 = 信号 × √b / 波动。信号都满格、资产之间不相关时，事前波动也是 1，各资产的风险占比等于 b
    3. 混合：(1 − θ) × 风险平价 + θ × 趋势，θ = trend_weight；再整体缩放到目标波动，总杠杆超过上限时等比例缩小
    """
    S = estimate_cov(hist, p)
    b = p.risk_budgets()
    vol = np.sqrt(np.diag(S))
    if p.weighting == "erc":
        core = erc_weights(S, b)
    elif p.weighting == "invvol":
        core = b / vol
    else:
        raise ValueError(f"未知的 weighting：{p.weighting}")
    core = core / np.sqrt(core @ S @ core)
    theta = p.trend_weight
    trend = theta * trend_signal(hist, p.trend_lookbacks) * np.sqrt(b) / vol if theta > 0 else np.zeros_like(core)
    w = (1.0 - theta) * core + trend
    var = w @ S @ w
    if var <= 0:  # 只做趋势、而所有信号都是 0：空仓
        return np.zeros_like(w), np.zeros_like(w)
    k = p.target_vol / np.sqrt(var)
    gross = k * np.abs(w).sum()
    if gross > p.max_leverage:
        k *= p.max_leverage / gross
    return k * w, k * trend


def target_weights(hist: pd.DataFrame, p: Params) -> np.ndarray:
    """hist：建仓前的周度超额收益（列顺序同 p.assets）。返回占净值的名义仓位。"""
    return target_positions(hist, p)[0]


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
    asset_returns: pd.DataFrame = None  # 回测各周各资产的超额收益（未加杠杆）
    trend_weights: pd.DataFrame = None  # weights 里属于趋势部分的仓位（其余是风险平价部分）

    @property
    def assets(self) -> tuple:
        return tuple(self.weights.columns)

    @property
    def labels(self) -> dict:
        return labels_for(self.params.strategy)


def asset_returns(weekly: pd.DataFrame, bond: str = "30y", strategy: str = "v1") -> pd.DataFrame:
    """从周度面板里取出策略用到的资产，列名换成资产代码（V1_ASSETS / V2_ASSETS），去掉有缺失的周。"""
    cols = {"CN_EQ": "CN_EQ", "BOND": BOND_COLUMNS[bond], "CN_COMM": "CN_COMM", "GOLD": "GOLD",
            "US_EQ": "US_EQ", "JP_EQ": "JP_EQ", "IN_EQ": "IN_EQ", "US_BOND": US_BOND_COLUMNS[bond],
            "GL_COMM": "GL_COMM"}
    assets = STRATEGIES[strategy]
    missing = [cols[a] for a in assets if cols[a] not in weekly]
    if missing:
        raise KeyError(f"周度面板里缺少 {missing}（V2 要先用 load_weekly(strategy='v2') 下载海外数据）")
    return pd.DataFrame({a: weekly[cols[a]] for a in assets}).dropna()


def run_backtest(weekly: pd.DataFrame, p: Params = None, start=None, end=None) -> BacktestResult:
    """weekly：周度超额收益面板（V1 要 CN_EQ、CN_30Y/CN_10Y、CN_COMM、GOLD；V2 另要海外各列）。

    start：建仓日，第一周收益从它之后的那一周开始（默认：数据允许的最早一周）。
    end：最后一周（含）。
    """
    p = p or Params()
    assets = p.assets
    R = asset_returns(weekly, p.bond, p.strategy)
    if end is not None:
        R = R[R.index <= pd.Timestamp(end)]
    L = p.min_history()       # 开始交易前至少需要的周数
    lb = lookback_weeks(p)    # 估计协方差和趋势信号最多回看的周数
    if len(R) <= L:
        raise ValueError(f"数据只有 {len(R)} 周，不够开始交易前需要的 {L} 周")
    first = L if start is None else max(L, int(np.searchsorted(R.index, pd.Timestamp(start), side="right")))
    if first >= len(R):
        raise ValueError("建仓日之后没有数据")

    W, TW, C, turn, cost = [], [], [], [], []
    w_prev = np.zeros(len(assets))  # 第一周从空仓建仓，建仓也计成本
    for i in range(first, len(R)):
        w, tw = target_positions(R.iloc[max(0, i - lb):i], p)
        t = np.abs(w - w_prev).sum()
        W.append(w)
        TW.append(tw)
        C.append(w * R.iloc[i].values)
        turn.append(t)
        cost.append(p.cost_bps * 1e-4 * t)
        w_prev = w

    dates = R.index[first:]
    weights = pd.DataFrame(W, index=dates, columns=assets)
    trend_weights = pd.DataFrame(TW, index=dates, columns=assets)
    contrib = pd.DataFrame(C, index=dates, columns=assets)
    turnover = pd.Series(turn, index=dates, name="turnover")
    cost = pd.Series(cost, index=dates, name="cost")
    excess = (contrib.sum(axis=1) - cost).rename("excess")
    returns = (excess + p.cash_rate / WEEKS).rename("return")
    nav = pd.concat([pd.Series([1.0], index=[R.index[first - 1]]), (1 + returns).cumprod()]).rename("nav")
    next_w = pd.Series(target_weights(R.iloc[max(0, len(R) - lb):], p), index=assets, name="next_weights")
    return BacktestResult(nav, returns, excess, weights, contrib, turnover, cost, next_w, p,
                          R.iloc[first:].copy(), trend_weights)
