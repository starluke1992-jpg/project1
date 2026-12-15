"""尾部保护的期权腿：用 Black-Scholes 给虚值看跌期权逐日估值。

原文的尾部保护是"非对称尾部凸性工具"，大概率是股指看跌期权。多数人拿不到历史期权报价，
这里用近似：隐含波动 = 近期实现波动（快速 EWMA）× put_iv_ratio + put_iv_skew。
倍数 > 1 代表波动率风险溢价，也就是买保护的长期成本；急跌时实现波动上升，期权同时获得
Delta 和 Vega 收益，这正是期货对冲拿不到的凸性。

做法：
  - 每个被对冲的股指单独持有一档看跌期权：行权价 = 现价 × (1 - put_otm)，期限 put_tenor_days；
  - 持有 put_roll_days 后换成新的平值附近合约（避免临近到期 Gamma 失真）；
  - 需要保护的名义金额变化超过 rebalance_band（相对值）才调整数量；不再需要保护时全部平掉；
  - 成本 = 交易的权利金 × put_cost。
有真实期权数据时应直接替换这里的定价。
"""
import numpy as np
import pandas as pd
from scipy.special import ndtr


def bs_put(S, K, tau, sigma):
    """无风险利率与股息率取 0（期货期权口径）的欧式看跌期权价格，支持数组。"""
    S, K, tau, sigma = map(np.asarray, (S, K, tau, sigma))
    intrinsic = np.maximum(K - S, 0.0)
    live = (tau > 0) & (sigma > 0) & (S > 0) & (K > 0)
    st = np.where(live, sigma * np.sqrt(np.where(live, tau, 1.0)), 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(np.where(live, S / np.where(K > 0, K, 1.0), 1.0)) + 0.5 * st ** 2) / st
    d2 = d1 - st
    price = K * ndtr(-d2) - S * ndtr(-d1)
    return np.where(live, price, intrinsic)


def simulate_puts(notional: pd.DataFrame, prices: pd.DataFrame, iv: pd.DataFrame, cfg,
                  rebalance_band: float = 0.25):
    """notional: 执行时点对齐的目标保护名义金额（占净值比例，≥0），dates × symbols。

    返回 (每日损益占净值比例, 每日成本占净值比例)，均为 Series。
    """
    syms = [c for c in notional.columns if (notional[c] > 0).any()]
    idx = notional.index
    pnl = np.zeros(len(idx))
    cost = np.zeros(len(idx))
    if not syms:
        return pd.Series(pnl, index=idx), pd.Series(cost, index=idx)
    N = notional[syms].values
    S = prices[syms].reindex(idx).values
    V = iv[syms].reindex(idx).values
    ann = cfg.ann_factor
    n = len(syms)
    K = np.zeros(n)
    expiry = np.zeros(n, dtype=int)
    opened = np.zeros(n, dtype=int)
    live = np.zeros(n, dtype=bool)
    q = np.zeros(n)          # 持有份数（名义金额 / 买入时标的价格）
    p_prev = np.zeros(n)
    c = cfg.put_cost
    for t in range(len(idx)):
        s, v = S[t], V[t]
        tau = np.maximum(expiry - t, 0) / ann
        p_now = np.where(live, bs_put(s, K, tau, v), 0.0)
        pnl[t] = np.sum(q * (p_now - p_prev))                  # 昨日持仓今日的估值变化
        want = N[t]
        # 换月：持有到期限后平旧开新
        roll = live & (t - opened >= cfg.put_roll_days) & (want > 0)
        close = live & (want <= 0)
        cost[t] += np.sum(q[roll | close] * p_now[roll | close]) * c
        q = np.where(roll | close, 0.0, q)
        live = live & ~(roll | close)
        new = (~live) & (want > 0) & np.isfinite(s) & (s > 0)
        if new.any():
            K = np.where(new, s * (1 - cfg.put_otm), K)
            expiry = np.where(new, t + cfg.put_tenor_days, expiry)
            opened = np.where(new, t, opened)
            live = live | new
            p_new = bs_put(s, K, cfg.put_tenor_days / ann, v)
            p_now = np.where(new, p_new, p_now)
        # 数量：新开或名义金额偏离超过 band 时调整
        tgt_q = np.where(live, want / np.where(s > 0, s, np.nan), 0.0)
        tgt_q = np.nan_to_num(tgt_q)
        cur_notional = q * np.nan_to_num(s)
        adj = live & (new | (np.abs(cur_notional - want) > rebalance_band * np.maximum(want, 1e-12)))
        dq = np.where(adj, tgt_q - q, 0.0)
        cost[t] += np.sum(np.abs(dq) * p_now) * c
        q = q + dq
        p_prev = p_now
    return pd.Series(pnl, index=idx), pd.Series(cost, index=idx)
