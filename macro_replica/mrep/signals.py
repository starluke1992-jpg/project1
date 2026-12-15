"""通用信号与风险工具。"""
import numpy as np
import pandas as pd


def ewm_vol(returns: pd.DataFrame, halflife: int, ann: int, floor: float) -> pd.DataFrame:
    """年化 EWMA 波动率（均值设为 0）。"""
    var = (returns ** 2).ewm(halflife=halflife, min_periods=20).mean()
    return np.sqrt(var * ann).clip(lower=floor)


def tradable_mask(active: pd.DataFrame, min_history: int) -> pd.DataFrame:
    return (active.cumsum() >= min_history) & active.rolling(10, min_periods=1).max().astype(bool)


def tsmom(prices: pd.DataFrame, vol_ann: pd.DataFrame, lookbacks, ann: int) -> pd.DataFrame:
    """多周期时间序列动量：各周期风险调整收益截断到 ±2 后取均值，映射到 [-1, 1]。"""
    logp = np.log(prices)
    vol_d = vol_ann / np.sqrt(ann)
    parts = []
    for L in lookbacks:
        z = (logp - logp.shift(L)) / (vol_d * np.sqrt(L))
        parts.append(z.clip(-2, 2) / 2)
    return sum(parts) / len(parts)


def carry_signal(carry: pd.DataFrame, vol_ann: pd.DataFrame, universe: pd.DataFrame,
                 smooth: int) -> pd.DataFrame:
    """期限结构 carry 信号：同类资产≥3个时用截面排名，否则用 carry/波动 的时间序列信号。"""
    c = carry.rolling(smooth, min_periods=max(5, smooth // 3)).mean()
    out = pd.DataFrame(np.nan, index=c.index, columns=c.columns)
    for _, syms in universe.groupby("asset_class").groups.items():
        syms = [s for s in syms if s in c.columns]
        sub = c[syms]
        n = sub.notna().sum(axis=1)
        rank = sub.rank(axis=1, pct=True)
        cs = 2 * (rank - 0.5 / n.replace(0, np.nan).values[:, None]) - 1         # 映射到约 [-1, 1]
        ts = (sub / vol_ann[syms]).clip(-1, 1)
        mask = np.repeat((n.values >= 3)[:, None], len(syms), axis=1)
        out[syms] = cs.where(mask, ts)
    return out


def _rank_signal(x: pd.DataFrame, universe: pd.DataFrame, min_names: int = 3) -> pd.DataFrame:
    """在每个资产大类内部做截面排名，映射到约 [-1, 1]；同类品种不足 min_names 个时为 NaN。"""
    out = pd.DataFrame(np.nan, index=x.index, columns=x.columns)
    for _, syms in universe.groupby("asset_class").groups.items():
        syms = [s for s in syms if s in x.columns]
        sub = x[syms]
        n = sub.notna().sum(axis=1)
        rank = sub.rank(axis=1, pct=True)
        cs = 2 * (rank - 0.5 / n.replace(0, np.nan).values[:, None]) - 1
        out[syms] = cs.where(np.repeat((n.values >= min_names)[:, None], len(syms), axis=1))
    return out


def xsmom(prices: pd.DataFrame, vol_ann: pd.DataFrame, universe: pd.DataFrame, ann: int,
          lookback: int = 252, skip: int = 21) -> pd.DataFrame:
    """截面（相对强弱）动量：类内按风险调整后的 12-1 月收益排名（Asness-Moskowitz-Pedersen 2013）。"""
    logp = np.log(prices)
    L = lookback - skip
    z = (logp.shift(skip) - logp.shift(lookback)) / (vol_ann / np.sqrt(ann) * np.sqrt(L))
    return _rank_signal(z, universe)


def risk_budget_weights(signal: pd.DataFrame, vol_ann: pd.DataFrame, universe: pd.DataFrame,
                        tradable: pd.DataFrame, unit_risk: float = 0.10) -> pd.DataFrame:
    """先在资产大类之间平分风险，再在类内平分：weight = signal * budget * unit_risk / vol。"""
    sig = signal.where(tradable).fillna(0.0)
    has = (tradable & signal.notna())
    cls = universe["asset_class"].reindex(sig.columns)
    n_in_class = has.T.groupby(cls).transform("sum").T.replace(0, np.nan)
    n_classes = has.T.groupby(cls).any().T.sum(axis=1).replace(0, np.nan)
    budget = (1.0 / n_in_class).div(n_classes, axis=0)
    w = sig * budget * unit_risk / vol_ann
    return w.fillna(0.0)


class CovCache:
    """逐日 EWMA 协方差（只用截至当日的数据），float32 缓存。

    overlap=k>1 时用 k 日重叠收益估计（再除以 k）。中国、日本等市场比美欧早十几个小时收盘，
    同一天的消息要到次日才反映在亚洲收盘价里，日收益算出来的跨市场相关性会被系统性低估，
    组合事前波动也随之偏低。k 日重叠收益把这部分滞后协方差（近似 Bartlett 权重的
    Newey-West 修正）补回来；同步收盘的市场两种估计在期望上相同。
    """

    def __init__(self, returns: pd.DataFrame, halflife: int, ann: int, overlap: int = 1):
        self.index = returns.index
        self.cols = list(returns.columns)
        self.ann = ann
        self.overlap = max(int(overlap), 1)
        lam = 0.5 ** (1.0 / halflife)
        R = returns.values.astype(np.float64)
        k = self.overlap
        if k > 1:
            C = np.vstack([np.zeros((1, R.shape[1])), np.cumsum(R, axis=0)])
            idx = np.arange(1, len(R) + 1)
            R = C[idx] - C[np.maximum(idx - k, 0)]          # 截至当日的 k 日累计收益
        T, N = R.shape
        self.covs = np.zeros((T, N, N), dtype=np.float32)
        S = np.zeros((N, N))
        w = 0.0
        for t in range(T):
            r = R[t]
            S = lam * S + (1 - lam) * np.outer(r, r)
            w = lam * w + (1 - lam)
            self.covs[t] = (S / max(w, 1e-12) * ann / k).astype(np.float32)

    def port_vol(self, W: np.ndarray) -> np.ndarray:
        """W: T x N 权重，返回逐日事前年化波动。"""
        W32 = W.astype(np.float32)
        v = np.einsum("ti,tij,tj->t", W32, self.covs, W32, optimize=True).astype(np.float64)
        return np.sqrt(np.maximum(v, 0.0))

    def risk_contrib(self, W: np.ndarray) -> np.ndarray:
        """各品种风险贡献 w_i (Σw)_i，T x N。"""
        SW = np.einsum("tij,tj->ti", self.covs, W.astype(np.float32), optimize=True).astype(np.float64)
        return W * SW


def scale_to_vol(W: pd.DataFrame, cov: CovCache, target: float,
                 max_gross: float = None, max_scale: float = 50.0) -> pd.DataFrame:
    vol = cov.port_vol(W.values)
    k = np.where(vol > 1e-8, target / np.maximum(vol, 1e-8), 0.0)
    k = np.minimum(k, max_scale)
    out = W.mul(k, axis=0)
    if max_gross:
        gross = out.abs().sum(axis=1)
        cap = (max_gross / gross).clip(upper=1.0).fillna(1.0)
        out = out.mul(cap, axis=0)
    return out


def erc_weights(cov: np.ndarray, budget: np.ndarray = None, iters: int = 1000,
                tol: float = 1e-12) -> np.ndarray:
    """风险预算 / 等风险贡献（只做多）：使 w_i (Σw)_i / w'Σw = budget_i（默认均等），权重合计 1。

    循环坐标下降（Griveau-Billion, Richard & Roncalli 2013）求解
    min ½w'Σw − Σ b_i ln w_i，对任何正定协方差都收敛（含负相关）；原版的乘法迭代在负相关时可能塌缩到 0。
    """
    n = cov.shape[0]
    b = np.full(n, 1.0 / n) if budget is None else np.asarray(budget, float) / np.sum(budget)
    d = np.maximum(np.diag(cov), 1e-18)
    w = 1.0 / np.sqrt(d)
    w /= w.sum()
    for _ in range(iters):
        prev = w.copy()
        for i in range(n):
            c = cov[i] @ w - cov[i, i] * w[i]
            w[i] = (-c + np.sqrt(c * c + 4 * cov[i, i] * b[i])) / (2 * cov[i, i])
        if np.abs(w / w.sum() - prev / prev.sum()).max() < tol:
            break
    return w / w.sum()


def erc_weights_legacy(cov: np.ndarray, iters: int = 500, tol: float = 1e-10) -> np.ndarray:
    """原版的乘法迭代（仅用于复现原版结果）。

    缺陷：股债强负相关时，某个资产的风险贡献变负，迭代会把另一个资产的权重压到 0 后无法恢复，
    结果不是等风险（例：股、商品各占 51% 风险，黄金 0%）。新代码请用 erc_weights。
    """
    n = cov.shape[0]
    w = 1.0 / np.sqrt(np.maximum(np.diag(cov), 1e-12))
    w /= w.sum()
    for _ in range(iters):
        rc = w * (cov @ w)
        if rc.sum() <= 0:
            break
        new = w * np.sqrt(rc.mean() / np.maximum(rc, 1e-18))
        new /= new.sum()
        if np.abs(new - w).max() < tol:
            w = new
            break
        w = new
    return w


def combine_sleeves(sleeves, vol_ann: pd.DataFrame, universe: pd.DataFrame,
                    tradable: pd.DataFrame, cov: "CovCache", sleeve_vol: float,
                    smooth: int = 0) -> pd.DataFrame:
    """每个子信号（sleeve）先各自转成风险预算仓位、各自缩放到相同波动，再按权重合成。

    对应原文"各时间周期子模块独立完成波动率标准化与风险控制后再行合成"：
    这样短周期、长周期、carry 各自贡献的风险由权重决定，而不是由信号本身的幅度决定。
    sleeves: [(signal DataFrame, weight), ...]；signal 为 None 或权重为 0 的跳过。
    """
    total = None
    for sig, w in sleeves:
        if sig is None or w == 0 or sig.notna().values.sum() == 0:
            continue
        if smooth and smooth > 1:
            sig = sig.ewm(span=smooth, min_periods=1).mean()
        sig = sig.reindex(columns=vol_ann.columns)
        W = risk_budget_weights(sig, vol_ann, universe, tradable)
        W = scale_to_vol(W, cov, sleeve_vol) * w
        total = W if total is None else total + W
    if total is None:
        return pd.DataFrame(0.0, index=vol_ann.index, columns=vol_ann.columns)
    return total
