"""四个近似引擎。每个函数返回"收盘时目标仓位"（名义敞口 / 净值），已缩放到 cfg.engine_target_vol。

注意：这是按原文架构描述 + 公开文献搭的"同类近似版"，不是作者的原始策略。
  A、C：文献成熟，还原度较高
  B、D：原文几乎没有披露，以下实现是合理猜测
"""
import warnings

import numpy as np
import pandas as pd

from .config import Config
from .data import MarketData
from .signals import (CovCache, carry_signal, combine_sleeves, erc_weights, erc_weights_legacy,
                      risk_budget_weights, scale_to_vol, tsmom, xsmom)


class Context:
    """各引擎共用的预计算量。"""

    def __init__(self, md: MarketData, cfg: Config):
        from .signals import ewm_vol, tradable_mask
        self.vol = ewm_vol(md.returns, cfg.vol_halflife, cfg.ann_factor, cfg.vol_floor)
        self.tradable = tradable_mask(md.active, cfg.min_history)
        self.cov = CovCache(md.returns, cfg.cov_halflife, cfg.ann_factor, cfg.cov_overlap)


def _cols(md: MarketData, classes=None, region=None):
    u = md.universe
    m = pd.Series(True, index=u.index)
    if classes is not None:
        m &= u["asset_class"].isin(classes)
    if region is not None:
        m &= u["region"].str.upper() == region.upper()
    return list(u.index[m])


def _blend(parts):
    """加权合成信号；某一部分缺失时，用其余部分重新归一化。"""
    num, den = 0, 0
    for sig, w in parts:
        if sig is None or w == 0:
            continue
        num = num + sig.fillna(0.0) * w
        den = den + sig.notna().astype(float) * w
    return num / den.replace(0, np.nan)


def _finalize(signal, md, ctx, cfg, cols):
    if cfg.signal_smooth and cfg.signal_smooth > 1:
        signal = signal.ewm(span=cfg.signal_smooth, min_periods=1).mean()
    sig = signal.reindex(columns=md.returns.columns)
    others = [c for c in sig.columns if c not in set(cols)]
    if others:
        sig[others] = np.nan
    W = risk_budget_weights(sig, ctx.vol, md.universe, ctx.tradable)
    return scale_to_vol(W, ctx.cov, cfg.engine_target_vol)


def _finalize_sleeves(sleeves, md, ctx, cfg, cols):
    """独立子模块：每个 sleeve 各自做风险预算并缩放到引擎目标波动，加权合成后再整体缩放。"""
    keep = []
    for sig, w in sleeves:
        if sig is None:
            continue
        sig = sig.reindex(columns=md.returns.columns)
        others = [c for c in sig.columns if c not in set(cols)]
        if others:
            sig[others] = np.nan
        keep.append((sig, w))
    W = combine_sleeves(keep, ctx.vol, md.universe, ctx.tradable, ctx.cov,
                        cfg.engine_target_vol, cfg.signal_smooth)
    return scale_to_vol(W, ctx.cov, cfg.engine_target_vol)


# ------------------------------------------------------------------ A
def engine_a(md: MarketData, ctx: Context, cfg: Config) -> pd.DataFrame:
    """跨资产时间序列动量（Moskowitz-Ooi-Pedersen 2012）+ 截面动量（Asness et al. 2013）
    + 期限结构 carry（Koijen et al. 2018）。"""
    cols = _cols(md, classes=cfg.a_asset_classes)
    P, V, uni = md.prices[cols], ctx.vol[cols], md.universe.loc[cols]
    carry = carry_signal(md.carry[cols], V, uni, cfg.a_carry_smooth)
    if not cfg.independent_sleeves:      # 原版：多周期信号先平均，再与 carry 按信号幅度合成
        trend = tsmom(P, V, cfg.a_lookbacks, cfg.ann_factor)
        xs = xsmom(P, V, uni, cfg.ann_factor) if cfg.a_xs_weight > 0 else None
        sig = _blend([(trend, cfg.a_trend_weight), (xs, cfg.a_xs_weight), (carry, cfg.a_carry_weight)])
        return _finalize(sig, md, ctx, cfg, cols)
    n = len(cfg.a_lookbacks)
    sleeves = [(tsmom(P, V, (L,), cfg.ann_factor), cfg.a_trend_weight / n) for L in cfg.a_lookbacks]
    if cfg.a_xs_weight > 0:
        sleeves.append((xsmom(P, V, uni, cfg.ann_factor), cfg.a_xs_weight))
    sleeves.append((carry, cfg.a_carry_weight))
    return _finalize_sleeves(sleeves, md, ctx, cfg, cols)


# ------------------------------------------------------------------ B
def _macro_growth_score(md: MarketData, cfg: Config):
    if md.macro is None:
        return None
    cols = [c for c in cfg.b_macro_cols if c in md.macro.columns]
    if not cols:
        return None
    m = md.macro[cols].shift(cfg.b_macro_pub_lag)                # 发布滞后，防未来函数
    chg = m - m.shift(21 * cfg.b_macro_change_months)
    z = (chg - chg.expanding(252).mean()) / chg.expanding(252).std()
    return np.tanh(z.mean(axis=1) / 1.5)


def engine_b(md: MarketData, ctx: Context, cfg: Config) -> pd.DataFrame:
    """区域（默认中国在岸）宏观：趋势 + carry + 宏观增长状态倾斜 + 防逼空/踩踏约束。"""
    cols = _cols(md, region=cfg.b_region)
    if not cols:
        warnings.warn(f"引擎 B：universe 中没有 region={cfg.b_region} 的品种，B 将为空仓")
        return pd.DataFrame(0.0, index=md.returns.index, columns=md.returns.columns)
    uni = md.universe.loc[cols]
    trend = tsmom(md.prices[cols], ctx.vol[cols], cfg.b_lookbacks, cfg.ann_factor)
    carry = carry_signal(md.carry[cols], ctx.vol[cols], uni, cfg.a_carry_smooth)

    g = _macro_growth_score(md, cfg)
    macro = None
    if g is not None:
        tilt = uni["asset_class"].map({"equity": 1.0, "commodity": 1.0, "bond": -1.0,
                                       "gold": 0.0, "fx": 0.0})
        macro = pd.DataFrame(np.outer(g.fillna(np.nan), tilt.values), index=g.index, columns=cols)
        macro = macro.where(g.notna(), np.nan)

    vol_d = ctx.vol[cols] / np.sqrt(cfg.ann_factor)
    r5 = np.log(md.prices[cols]).diff(5) / (vol_d * np.sqrt(5))

    def squeeze(x):   # 防逆势：近 5 日价格朝持仓反方向剧烈运动（逼空/踩踏）时减仓
        x5 = r5.reindex(columns=x.columns)
        hit = ((x < 0) & (x5 > cfg.b_squeeze_sigma)) | ((x > 0) & (x5 < -cfg.b_squeeze_sigma))
        return x.where(~hit, x * cfg.b_squeeze_cut)

    if not cfg.independent_sleeves:
        sig = _blend([(trend, cfg.b_trend_weight), (carry, cfg.b_carry_weight),
                      (macro, cfg.b_macro_weight)])
        return _finalize(squeeze(sig), md, ctx, cfg, cols)
    W = _finalize_sleeves([(trend, cfg.b_trend_weight), (carry, cfg.b_carry_weight),
                           (macro, cfg.b_macro_weight)], md, ctx, cfg, cols)
    return scale_to_vol(squeeze(W), ctx.cov, cfg.engine_target_vol)


# ------------------------------------------------------------------ C
def engine_c(md: MarketData, ctx: Context, cfg: Config) -> pd.DataFrame:
    """跨区风险平价：类内逆波动加权，类间等风险贡献（Maillard-Roncalli-Teïletche 2010），月度再平衡。"""
    cols = _cols(md, classes=cfg.c_asset_classes)
    R = md.returns[cols]
    idx = R.index
    reb = pd.Series(idx, index=idx).groupby(idx.to_period(cfg.c_rebalance)).last().values
    W = pd.DataFrame(np.nan, index=idx, columns=cols)
    cls = md.universe.loc[cols, "asset_class"]
    for d in reb:
        t = idx.get_loc(d)
        if t < cfg.c_cov_window:
            continue
        ok = ctx.tradable.loc[d, cols]
        if ok.sum() < 2:
            continue
        inv = (1.0 / ctx.vol.loc[d, cols]).where(ok, 0.0)
        classes = [c for c in cfg.c_asset_classes if inv[cls == c].sum() > 0]
        if not classes:
            continue
        within = {c: inv[cls == c] / inv[cls == c].sum() for c in classes}
        hist = R.iloc[t - cfg.c_cov_window + 1:t + 1]
        sub = pd.DataFrame({c: hist[within[c].index] @ within[c] for c in classes})
        solver = erc_weights_legacy if cfg.c_erc_solver == "legacy" else erc_weights
        cw = solver(sub.cov().values * cfg.ann_factor) if len(classes) > 1 else np.array([1.0])
        row = pd.Series(0.0, index=cols)
        for c, x in zip(classes, cw):
            row[within[c].index] = x * within[c]
        W.loc[d] = row
    W = W.ffill().fillna(0.0).where(ctx.tradable[cols], 0.0)
    W = W.reindex(columns=md.returns.columns, fill_value=0.0)
    return scale_to_vol(W, ctx.cov, cfg.engine_target_vol)


# ------------------------------------------------------------------ D（宏观传导部分）
def _z_trend(series: pd.Series, L: int, ann: int, halflife: int) -> pd.Series:
    lr = np.log(series).diff()
    vol_d = np.sqrt((lr ** 2).ewm(halflife=halflife, min_periods=20).mean())
    return (np.log(series) - np.log(series).shift(L)) / (vol_d * np.sqrt(L))


def engine_d_leadlag(md: MarketData, ctx: Context, cfg: Config) -> pd.DataFrame:
    """跨资产领先-滞后：铜/金比（增长预期）与美元趋势 → 股、债、商品、黄金方向。"""
    u = md.universe
    P = md.prices
    L = cfg.d_lookback

    def pick(tag, fallback):
        s = list(u.index[u["tag"].str.lower() == tag])
        return P[s].mean(axis=1) if s else fallback()

    def metals():
        s = list(u.index[(u["asset_class"] == "commodity") & (u["sector"].str.lower() == "metal")])
        return (P[s] / P[s].shift(1) - 1).fillna(0).mean(axis=1).add(1).cumprod() if s else None

    def gold():
        s = list(u.index[u["asset_class"] == "gold"])
        return (P[s] / P[s].shift(1) - 1).fillna(0).mean(axis=1).add(1).cumprod() if s else None

    cu = pick("copper", metals)
    au = pick("gold", gold)
    growth = None
    if cu is not None and au is not None:
        growth = np.tanh(_z_trend(cu / au, L, cfg.ann_factor, cfg.vol_halflife) / 1.5)

    usd_syms = list(u.index[u["tag"].str.lower() == "usd"])
    if usd_syms:
        usd = np.tanh(_z_trend(P[usd_syms].mean(axis=1), L, cfg.ann_factor, cfg.vol_halflife) / 1.5)
    else:  # 默认 fx 期货报价为"外币/美元"（如 6E、6J），美元走强 = 外汇期货下跌
        fx = list(u.index[u["asset_class"] == "fx"])
        usd = None
        if fx:
            idx_fx = (P[fx] / P[fx].shift(1) - 1).fillna(0).mean(axis=1).add(1).cumprod()
            usd = -np.tanh(_z_trend(idx_fx, L, cfg.ann_factor, cfg.vol_halflife) / 1.5)

    g = growth if growth is not None else pd.Series(np.nan, index=P.index)
    d = usd if usd is not None else pd.Series(np.nan, index=P.index)
    risk_on = _blend([(g, 0.5), (-d, 0.5)])
    sig = pd.DataFrame(np.nan, index=P.index, columns=P.columns)
    for s in P.columns:
        ac, tag = u.at[s, "asset_class"], u.at[s, "tag"].lower()
        if ac in ("equity", "commodity"):
            sig[s] = risk_on
        elif ac == "bond":
            sig[s] = -g
        elif ac == "gold":
            sig[s] = -0.7 * d
        elif ac == "fx":
            sig[s] = d if tag == "usd" else -d
    cols = list(P.columns)
    return _finalize(sig, md, ctx, cfg, cols)


def tail_overlay(combined: pd.DataFrame, md: MarketData, ctx: Context, cfg: Config):
    """状态依存尾部保护：组合权益风险占比越高，越多地对冲净多头权益敞口。

    返回 (期货叠加仓位, 看跌期权名义金额)：
      - 股指端：d_hedge_instrument="futures" 时为空股指期货（原版）；="put" 时改为买入虚值看跌期权，
        期货叠加里不再有这一腿，期权名义金额由 options.py 定价、计入收益。
      - 避险资产端：多国债 + 多黄金（期货），按与股指端相同的风险量分配。
    原文的"非对称尾部凸性工具"大概率是期权；futures 模式拿不到凸性，只是条件式降低权益 beta。
    """
    u = md.universe
    eq = (u["asset_class"] == "equity").reindex(combined.columns).values
    bd = (u["asset_class"] == "bond").reindex(combined.columns).values
    au = (u["asset_class"] == "gold").reindex(combined.columns).values
    W = combined.values
    rc = ctx.cov.risk_contrib(W)
    tot = rc.sum(axis=1)
    share = np.where(tot > 0, rc[:, eq].sum(axis=1) / np.where(tot > 0, tot, 1), 0.0)
    state = np.clip((share - cfg.d_equity_risk_lo) / (cfg.d_equity_risk_hi - cfg.d_equity_risk_lo), 0, 1)
    net_eq = W[:, eq].sum(axis=1)
    H = cfg.d_hedge_ratio * state * np.maximum(net_eq, 0.0)       # 需要对冲的权益名义敞口
    vol = ctx.vol.values
    trd = ctx.tradable.values
    out = np.zeros_like(W)
    puts = np.zeros_like(W)
    use_put = cfg.d_hedge_instrument == "put"
    m_eq, m_bd, m_au = cfg.d_hedge_mix
    for t in np.nonzero(H > 0)[0]:
        longs = np.where(eq & (W[t] > 0), W[t], 0.0)
        if longs.sum() <= 0:
            continue
        leg = m_eq * H[t] * longs / longs.sum()
        if use_put:
            puts[t] += leg
        else:
            out[t] -= leg
        eq_vol = (longs * vol[t]).sum() / longs.sum()
        risk = H[t] * eq_vol
        for mask, frac in ((bd, m_bd), (au, m_au)):
            ok = mask & trd[t]
            if frac > 0 and ok.any():
                out[t, ok] += frac * risk / ok.sum() / vol[t, ok]
    idx, cols = combined.index, combined.columns
    return pd.DataFrame(out, index=idx, columns=cols), pd.DataFrame(puts, index=idx, columns=cols)
