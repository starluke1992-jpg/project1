"""组合层：模块缓冲 → 引擎间风险分配 → 尾部保护叠加 → 16% 目标波动 → 组合缓冲 → 次日执行 → 成本与费用。"""
from dataclasses import dataclass, field
from typing import Dict

import numpy as np
import pandas as pd

from .config import Config
from .data import MarketData
from .engines import Context, engine_a, engine_b, engine_c, engine_d_leadlag, tail_overlay
from .options import simulate_puts
from .signals import erc_weights, ewm_vol


@dataclass
class Result:
    nav: pd.Series                     # 组合净值
    ret: pd.Series                     # 组合日收益（扣成本、费用）
    gross_ret: pd.Series               # 扣成本前（含期权损益）
    cost: pd.Series                    # 交易+展期+期权成本（正数）
    fee: pd.Series                     # 管理费+业绩报酬（正数）
    positions: pd.DataFrame            # 实际持仓（执行后，占净值的名义敞口）
    engine_ret: pd.DataFrame           # 各引擎独立运行的日收益（各自 10% 波动，扣成本）
    engine_contrib: pd.DataFrame       # 各引擎对组合的收益贡献（扣成本前）
    class_contrib: pd.DataFrame        # 各资产大类对组合的收益贡献（扣成本前）
    overlay_ret: pd.Series             # 尾部保护叠加层的贡献（期货腿 + 期权）
    scale: pd.Series                   # 组合缩放系数
    cfg: Config
    engine_w: pd.DataFrame = None      # 引擎间分配权重（合计 1）
    turnover: pd.Series = None         # 每日实际交易名义金额 / 净值
    netting: Dict[str, float] = field(default_factory=dict)   # 跨模块轧差节省
    option_ret: pd.Series = None       # 期权腿损益（未扣成本）
    option_cost: pd.Series = None
    engine_target: Dict[str, pd.DataFrame] = None   # 各引擎（及保护层）缩放后的目标仓位，轧差、缓冲之前


def _cost_rates(md: MarketData, cfg: Config):
    u = md.universe
    bps = u["asset_class"].map(cfg.cost_bps).astype(float)
    bps = u["cost_bps"].fillna(bps)
    bps = bps + np.where(u["region"].str.upper() == "CN", cfg.cn_extra_bps, 0.0)
    rolls = u["asset_class"].map(cfg.rolls_per_year).astype(float)
    return (bps / 1e4).reindex(md.returns.columns), rolls.reindex(md.returns.columns)


def band_path(target: pd.DataFrame, vol: pd.DataFrame, band: float, to_edge: bool,
              force_open: bool) -> pd.DataFrame:
    """不考虑价格漂移的缓冲路径（模块层用）：目标变化的风险 < band 时保持原仓位。"""
    if band <= 0:
        return target
    T = target.values
    V = np.nan_to_num(vol.reindex_like(target).values, nan=1.0)
    out = np.zeros_like(T)
    cur = np.zeros(T.shape[1])
    for t in range(len(T)):
        cur = _band_step(cur, T[t], V[t], band, to_edge, force_open, None)
        out[t] = cur
    return pd.DataFrame(out, index=target.index, columns=target.columns)


def _band_step(cur, tgt, vol, band, to_edge, force_open, force):
    diff = tgt - cur
    risk = np.abs(diff) * vol
    forced = ((tgt == 0) & (cur != 0)) | (np.sign(tgt) * np.sign(cur) < 0)
    if force_open:
        forced |= (cur == 0) & (tgt != 0)
    if force is not None:
        forced |= force
    out_band = risk >= band
    if to_edge:
        edge = tgt - np.sign(diff) * band / np.where(vol > 0, vol, 1.0)
        new = np.where(forced, tgt, np.where(out_band, edge, cur))
    else:
        new = np.where(forced | out_band, tgt, cur)
    return new


def _execute(target: pd.DataFrame, md: MarketData, ctx: Context, cfg: Config, buffer: bool,
             force: pd.DataFrame = None):
    """在执行时间轴上模拟：目标在 t 日收盘决定，t+exec_lag 日收盘成交。

    weight_drift=True 时，持仓按 w_i(1+r_i)/(1+R_p) 随价格与净值漂移，缓冲判断和成本都基于漂移后的
    实际权重；否则与原版一致（权重保持不变，相当于每天免费再平衡）。
    返回 (执行后持仓, 每品种毛收益, 每日成本, 每日换手)。
    """
    lag = cfg.exec_lag
    tgt = target.shift(lag).fillna(0.0).values
    vol = np.nan_to_num(ctx.vol.shift(lag).values, nan=1.0)
    frc = force.shift(lag).fillna(False).values.astype(bool) if force is not None else None
    R = md.returns.values
    T, N = tgt.shape
    held = np.zeros((T, N))
    gross = np.zeros((T, N))
    traded = np.zeros((T, N))
    cur = np.zeros(N)
    for t in range(T):
        if t > 0:
            g = cur * R[t]
            gross[t] = g
            if cfg.weight_drift:
                cur = cur * (1 + R[t]) / (1 + g.sum())
        if buffer:
            new = _band_step(cur, tgt[t], vol[t], cfg.buffer_risk, cfg.buffer_to_edge,
                             cfg.priority_trades, frc[t] if frc is not None else None)
        else:
            new = tgt[t].copy()
        traded[t] = np.abs(new - cur)
        cur = new
        held[t] = cur
    idx, cols = target.index, target.columns
    pos = pd.DataFrame(held, index=idx, columns=cols)
    rate, rolls = _cost_rates(md, cfg)
    trade_cost = pd.DataFrame(traded, index=idx, columns=cols) * rate
    roll_cost = pos.abs() * (rate * 2 * rolls / cfg.ann_factor)
    cost = (trade_cost + roll_cost).sum(axis=1)
    return pos, pd.DataFrame(gross, index=idx, columns=cols), cost, pd.Series(traded.sum(axis=1), index=idx)


def _fees(gross_after_cost: pd.Series, cfg: Config):
    if cfg.mgmt_fee == 0 and cfg.perf_fee == 0:
        return gross_after_cost, pd.Series(0.0, index=gross_after_cost.index)
    r = gross_after_cost.values
    out = np.zeros_like(r)
    fee = np.zeros_like(r)
    nav, hwm = 1.0, 1.0
    years = gross_after_cost.index.year
    for t in range(len(r)):
        mf = cfg.mgmt_fee / cfg.ann_factor
        nav_new = nav * (1 + r[t] - mf)
        f = mf
        last_of_year = (t == len(r) - 1) or (years[t + 1] != years[t])
        if last_of_year and cfg.perf_fee > 0 and nav_new > hwm:
            pf = cfg.perf_fee * (nav_new - hwm)
            nav_new -= pf
            f += pf / nav
            hwm = nav_new
        out[t] = nav_new / nav - 1
        fee[t] = f
        nav = nav_new
    return pd.Series(out, index=gross_after_cost.index), pd.Series(fee, index=gross_after_cost.index)


def engine_allocation(eng: Dict[str, pd.DataFrame], md: MarketData, cfg: Config) -> pd.DataFrame:
    """引擎间权重（每行合计 1）。

    fixed：按 engine_weights 固定。
    erc  ：每 engine_realloc_days 天，用过去 engine_cov_window 天各引擎的收益（只用引擎在场的日子）
           估计相关性和波动，按 engine_weights 做风险预算。引擎已各自缩放到 10% 事前波动，
           这一步主要纠正"事前波动估计偏差"和"引擎之间相关性不均"两件事。
    """
    keys = list(eng)
    budget = np.array([cfg.engine_weights.get(k, 0.0) for k in keys], float)
    budget = budget / budget.sum()
    idx = md.returns.index
    fixed = pd.DataFrame(np.tile(budget, (len(idx), 1)), index=idx, columns=keys)
    if cfg.engine_alloc == "fixed" or len(keys) < 2:
        return fixed
    lag = cfg.exec_lag + 1
    rets = {}
    for k in keys:
        p = eng[k].shift(lag)
        r = (p * md.returns).sum(axis=1)
        rets[k] = r.where(p.abs().sum(axis=1) > 0)          # 引擎未在场的日子记为缺失，而不是 0
    R = pd.DataFrame(rets)
    W = pd.DataFrame(np.nan, index=idx, columns=keys)
    win, min_obs = cfg.engine_cov_window, 63
    for t in range(win // 2, len(idx), cfg.engine_realloc_days):
        hist = R.iloc[max(0, t - win + 1):t + 1]
        ok = hist.notna().sum() >= min_obs
        if ok.sum() < 2:
            continue
        vol = hist.std() * np.sqrt(cfg.ann_factor)
        vol = vol.where(ok & (vol > 0), cfg.engine_target_vol)
        corr = hist.corr(min_periods=min_obs).fillna(0.0).to_numpy(copy=True)
        np.fill_diagonal(corr, 1.0)
        cov = corr * np.outer(vol.values, vol.values)
        W.iloc[t] = erc_weights(cov, budget)
    return W.ffill().fillna(fixed)


def vol_feedback_factor(realized: pd.Series, pred_vol: pd.Series, cfg: Config) -> pd.Series:
    """事后波动校准系数：事前预测波动 / 实际持仓的实现波动，截断在 vol_feedback_clip 内。

    协方差模型的系统性偏差（收盘不同步、收益自相关、估计误差）、调仓缓冲让持仓落后于目标、
    权重漂移，都会让组合长期偏离 16%。原文提到对"总波动率偏离"设上限，这里用因果做法：
      realized：未校准时（第一遍执行）实际持仓的日收益；
      实现波动用 h 日重叠收益估计（计入多日自相关），窗口 vol_feedback_window；
      系数只用截至当日的数据，无未来函数。
    """
    lag = cfg.exec_lag + 1
    live = realized.ne(0)
    h, win = cfg.vol_feedback_horizon, cfg.vol_feedback_window
    r = realized.where(live)
    rv = r.rolling(h).sum().rolling(win, min_periods=win // 2).std() / np.sqrt(h) * np.sqrt(cfg.ann_factor)
    pv = pred_vol.shift(lag).where(live).rolling(win, min_periods=win // 2).mean()
    lo, hi = cfg.vol_feedback_clip
    return (pv / rv).clip(lo, hi).fillna(1.0)


def _scale(combined: pd.DataFrame, k: np.ndarray, cfg: Config) -> pd.Series:
    gross_lev = combined.abs().sum(axis=1).values * k
    with np.errstate(divide="ignore", invalid="ignore"):
        cap = np.where(gross_lev > cfg.max_gross_leverage, cfg.max_gross_leverage / gross_lev, 1.0)
    return pd.Series(k * cap, index=combined.index)


def run(md: MarketData, cfg: Config, ctx: Context = None, standalone: bool = True) -> Result:
    ctx = ctx or Context(md, cfg)
    raw: Dict[str, pd.DataFrame] = {
        "A": engine_a(md, ctx, cfg),
        "B": engine_b(md, ctx, cfg),
        "C": engine_c(md, ctx, cfg),
        "D": engine_d_leadlag(md, ctx, cfg),
    }
    # 模块层缓冲：各引擎内部先过滤噪音调仓
    eng = {k: band_path(v, ctx.vol, cfg.module_buffer_risk, cfg.buffer_to_edge, cfg.priority_trades)
           for k, v in raw.items()}
    live = {k: v for k, v in eng.items() if v.abs().values.sum() > 0 and cfg.engine_weights.get(k, 0) > 0}
    ew = engine_allocation({k: eng[k] for k in live}, md, cfg)

    abc = sum(eng[k].mul(ew[k], axis=0) for k in live if k != "D")
    if cfg.d_overlay_on and "D" in live and not isinstance(abc, int):
        ov_fut, ov_put = tail_overlay(abc, md, ctx, cfg)
    else:
        ov_fut = pd.DataFrame(0.0, index=md.returns.index, columns=md.returns.columns)
        ov_put = ov_fut.copy()
    combined = sum(eng[k].mul(ew[k], axis=0) for k in live) + ov_fut    # 同一品种多空自动轧差

    # 组合目标波动：统一缩放系数 k，期权名义金额同比例缩放
    pvol = ctx.cov.port_vol(combined.values)
    k = np.where(pvol > 1e-8, cfg.port_target_vol / np.maximum(pvol, 1e-8), 0.0)
    k = np.minimum(k, 50.0)
    scale = _scale(combined, k, cfg)
    force = None
    if cfg.priority_trades:      # 尾部保护调整优先执行
        force = (ov_fut.mul(scale, axis=0).diff().abs() * ctx.vol) >= cfg.buffer_risk
    if cfg.vol_feedback:         # 第一遍：未校准执行，测量实际持仓的实现波动
        _, g1, _, _ = _execute(combined.mul(scale, axis=0), md, ctx, cfg, buffer=True, force=force)
        f = vol_feedback_factor(g1.sum(axis=1), pd.Series(pvol * k, index=combined.index), cfg)
        scale = _scale(combined, k * f.values, cfg)
        if force is not None:
            force = (ov_fut.mul(scale, axis=0).diff().abs() * ctx.vol) >= cfg.buffer_risk
    target = combined.mul(scale, axis=0)
    put_target = ov_put.mul(scale, axis=0)
    pos, gross, cost, turnover = _execute(target, md, ctx, cfg, buffer=True, force=force)

    iv = None
    opt_ret = opt_cost = pd.Series(0.0, index=md.returns.index)
    if (ov_put.values > 0).any():
        rv = ewm_vol(md.returns, cfg.put_iv_halflife, cfg.ann_factor, 0.05)
        iv = rv * cfg.put_iv_ratio + cfg.put_iv_skew
        opt_ret, opt_cost = simulate_puts(put_target.shift(cfg.exec_lag).fillna(0.0), md.prices, iv, cfg)

    gross_ret = gross.sum(axis=1) + opt_ret
    cost = cost + opt_cost
    net_before_fee = gross_ret - cost
    ret, fee = _fees(net_before_fee, cfg)
    nav = (1 + ret).cumprod()

    # 贡献分解：按"理论目标仓位"拆分，差额（缓冲、漂移带来的偏离）计入"执行偏差"
    lag = cfg.exec_lag + 1
    R = md.returns
    contrib = {}
    for key in live:
        p = eng[key].mul(ew[key] * scale, axis=0).shift(lag).fillna(0.0)
        contrib[key] = (p * R).sum(axis=1)
    ov = (ov_fut.mul(scale, axis=0).shift(lag).fillna(0.0) * R).sum(axis=1) + opt_ret
    contrib["D_overlay"] = ov
    engine_contrib = pd.DataFrame(contrib)
    engine_contrib["执行偏差"] = gross_ret - engine_contrib.sum(axis=1)

    cls = md.universe["asset_class"]
    class_contrib = gross.T.groupby(cls).sum().T
    if (opt_ret != 0).any():
        class_contrib["option"] = opt_ret

    # 跨模块轧差：如果各引擎、保护层分别下单，要交易多少名义金额
    sep = sum(eng[key].mul(ew[key] * scale, axis=0).diff().abs().sum(axis=1) for key in live)
    sep = sep + ov_fut.mul(scale, axis=0).diff().abs().sum(axis=1)
    net = target.diff().abs().sum(axis=1)
    ann = cfg.ann_factor
    netting = {"分别下单年化换手(倍)": float(sep.mean() * ann), "轧差后年化换手(倍)": float(net.mean() * ann),
               "实际成交年化换手(倍)": float(turnover.mean() * ann)}
    netting["轧差节省比例"] = 1 - netting["轧差后年化换手(倍)"] / max(netting["分别下单年化换手(倍)"], 1e-12)

    # 各引擎独立运行（各自 10% 波动、同样的缓冲/执行/成本），用于相关性与单引擎统计。
    # 原文的 D 包含尾部保护；保护是针对 A/B/C 持仓构造的，会机械地压低 D 与其他引擎的相关性，
    # 所以同时给出不含保护的 D_leadlag。
    eng_ret = {}
    sb = cfg.module_buffer_risk <= 0      # 有模块层缓冲时，单独运行只用模块层缓冲（原版：用组合层缓冲）
    if standalone:
        for key in live:
            _, g, c, _ = _execute(eng[key], md, ctx, cfg, buffer=sb)
            eng_ret[key] = g.sum(axis=1) - c
        if "D" in live and (ov_fut.values.any() or (ov_put.values > 0).any()):
            wd = ew["D"].where(ew["D"] > 0)
            d_full = eng["D"] + ov_fut.div(wd, axis=0).fillna(0.0)
            _, g, c, _ = _execute(d_full, md, ctx, cfg, buffer=sb)
            r_full = g.sum(axis=1) - c
            if iv is not None:
                o, oc = simulate_puts(ov_put.div(wd, axis=0).fillna(0.0).shift(cfg.exec_lag).fillna(0.0),
                                      md.prices, iv, cfg)
                r_full = r_full + o - oc
            eng_ret["D_leadlag"] = eng_ret["D"]
            eng_ret["D"] = r_full
    engine_ret = pd.DataFrame(eng_ret, index=md.returns.index)

    engine_target = {key: eng[key].mul(ew[key] * scale, axis=0) for key in live}
    engine_target["D_overlay"] = ov_fut.mul(scale, axis=0)
    return Result(nav, ret, gross_ret, cost, fee, pos, engine_ret, engine_contrib,
                  class_contrib, ov, scale, cfg, engine_w=ew, turnover=turnover, netting=netting,
                  option_ret=opt_ret, option_cost=opt_cost, engine_target=engine_target)
