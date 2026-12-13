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
    """逐日 EWMA 协方差（只用截至当日的数据），float32 缓存。"""

    def __init__(self, returns: pd.DataFrame, halflife: int, ann: int):
        self.index = returns.index
        self.cols = list(returns.columns)
        lam = 0.5 ** (1.0 / halflife)
        R = returns.values.astype(np.float64)
        T, N = R.shape
        self.covs = np.zeros((T, N, N), dtype=np.float32)
        S = np.zeros((N, N))
        w = 0.0
        for t in range(T):
            r = R[t]
            S = lam * S + (1 - lam) * np.outer(r, r)
            w = lam * w + (1 - lam)
            self.covs[t] = (S / max(w, 1e-12) * ann).astype(np.float32)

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


def erc_weights(cov: np.ndarray, iters: int = 500, tol: float = 1e-10) -> np.ndarray:
    """等风险贡献（只做多）。"""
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
