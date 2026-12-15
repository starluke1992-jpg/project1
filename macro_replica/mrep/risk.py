"""中央风险模块：宏观因子方差分解、风险模型偏差检验。

原文（下篇 6.2）称组合方差有 45.3% 来自"非方向性特质/跨市场结构残差"。这里按持仓做同样的分解，
并可额外加入中国在岸因子（股指、国债、商品）：如果加入后残差大幅下降，说明那部分"残差"其实是
在岸市场的方向性敞口，而不是非方向性的结构阿尔法。
"""
from typing import Dict, List

import numpy as np
import pandas as pd

from .signals import CovCache

GLOBAL_FACTORS = ["美债利率", "美元", "全球股票", "大宗商品", "黄金"]
CN_FACTORS = ["中国股指", "中国国债", "中国商品"]


def factor_map(universe: pd.DataFrame, include_cn: bool) -> pd.DataFrame:
    """因子代理 = 品种收益的等权组合。返回 品种 × 因子 的权重矩阵 M（因子收益 = R @ M）。"""
    u = universe
    tag = u["tag"].str.lower()
    ac = u["asset_class"]
    cn = u["region"].str.upper() == "CN"
    us = u["region"].str.upper() == "US"

    def first(*masks):
        for m in masks:
            if m.any():
                return m
        return None

    defs = {
        "美债利率": first(tag == "ust10y", (ac == "bond") & us, (ac == "bond") & ~cn),
        "美元": None,
        "全球股票": first((ac == "equity") & ~cn),
        "大宗商品": first((ac == "commodity") & ~cn, ac == "commodity"),
        "黄金": first(tag == "gold", ac == "gold"),
    }
    cols = {}
    for name, m in defs.items():
        if m is not None:
            cols[name] = m.astype(float) / m.sum()
    usd = tag == "usd"
    if usd.any():
        cols["美元"] = usd.astype(float) / usd.sum()
    elif (ac == "fx").any():                       # 外汇期货多为"外币/美元"报价，取负号得到美元方向
        fx = ac == "fx"
        cols["美元"] = -fx.astype(float) / fx.sum()
    if include_cn:
        for name, m in (("中国股指", (ac == "equity") & cn), ("中国国债", (ac == "bond") & cn),
                        ("中国商品", (ac == "commodity") & cn)):
            if m.any():
                cols[name] = m.astype(float) / m.sum()
    order = [c for c in GLOBAL_FACTORS + CN_FACTORS if c in cols]
    return pd.DataFrame(cols, index=u.index)[order]


def factor_decomposition(positions: pd.DataFrame, cov: CovCache, M: pd.DataFrame,
                         every: int = 5) -> pd.DataFrame:
    """按持仓做因子方差分解（Euler 分解），每 every 天算一次。

    设因子收益 f = R M，持仓 w。因子暴露 e = (M'ΣM)^(-1) M'Σw（持仓收益对因子的回归系数），
    第 k 个因子的方差占比 = e_k (M'ΣM e)_k / w'Σw，残差 = 1 - 因子合计（回归残差方差占比，≥0）。
    单个因子的占比可以为负（与其他因子对冲）。
    """
    names = list(M.columns) + ["残差"]
    M = M.reindex(index=positions.columns).fillna(0.0).values
    W = positions.values
    rows, dates = [], []
    for t in range(0, len(W), every):
        w = W[t]
        if not np.any(w):
            continue
        S = cov.covs[t].astype(np.float64)
        tot = float(w @ S @ w)
        if tot <= 0:
            continue
        Cff = M.T @ S @ M
        Cfw = M.T @ S @ w
        e = np.linalg.lstsq(Cff, Cfw, rcond=None)[0]
        share = e * (Cff @ e) / tot
        rows.append(np.append(share, 1 - share.sum()))
        dates.append(positions.index[t])
    return pd.DataFrame(rows, index=pd.DatetimeIndex(dates), columns=names)


def factor_table(positions: pd.DataFrame, cov: CovCache, universe: pd.DataFrame,
                 every: int = 5) -> Dict[str, pd.DataFrame]:
    """返回 {口径: 时间序列}，两种口径：原文的全球 5 因子；再加中国在岸 3 因子。列为因子名和"残差"。"""
    out = {}
    for label, inc in (("全球5因子（原文口径）", False), ("全球5因子+中国在岸3因子", True)):
        M = factor_map(universe, inc)
        if M.shape[1] == 0:
            continue
        out[label] = factor_decomposition(positions, cov, M, every)
    return out


def bias_stats(positions: pd.DataFrame, returns: pd.DataFrame, covs: Dict[str, CovCache],
               horizons: List[int] = (1, 5, 21), start: int = 260) -> pd.DataFrame:
    """风险模型偏差统计：持仓固定 h 天的实际收益 / 事前预测波动，标准差理想值为 1。

    >1 说明事前低估风险（实际波动会超过目标），<1 说明高估。h 越长，越能反映
    收盘不同步、收益自相关等日度协方差看不到的风险。
    """
    W = positions.values
    R = returns.values
    T = len(R)
    rows = {}
    for name, cov in covs.items():
        sig = cov.port_vol(W)
        row = {}
        for h in horizons:
            z = []
            for t in range(start, T - h, h):
                if sig[t] <= 1e-8:
                    continue
                fwd = float((W[t] * R[t + 1:t + 1 + h]).sum())
                z.append(fwd / (sig[t] * np.sqrt(h / cov.ann)))
            row[f"{h}日"] = float(np.std(z)) if len(z) > 10 else np.nan
        rows[name] = row
    return pd.DataFrame(rows).T
