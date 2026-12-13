"""组合层：等风险合成 → 尾部保护叠加 → 16% 目标波动 → 调仓缓冲 → 次日执行 → 成本与费用。"""
from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd

from .config import Config
from .data import MarketData
from .engines import Context, engine_a, engine_b, engine_c, engine_d_leadlag, tail_overlay
from .signals import scale_to_vol


@dataclass
class Result:
    nav: pd.Series                     # 组合净值
    ret: pd.Series                     # 组合日收益（扣成本、费用）
    gross_ret: pd.Series               # 扣成本前
    cost: pd.Series                    # 交易+展期成本（正数）
    fee: pd.Series                     # 管理费+业绩报酬（正数）
    positions: pd.DataFrame            # 实际持仓（执行后）
    engine_ret: pd.DataFrame           # 各引擎独立运行的日收益（各自 10% 波动，扣成本）
    engine_contrib: pd.DataFrame       # 各引擎对组合的收益贡献（扣成本前）
    class_contrib: pd.DataFrame        # 各资产大类对组合的收益贡献（扣成本前）
    overlay_ret: pd.Series             # 尾部保护叠加层的贡献
    scale: pd.Series                   # 组合缩放系数
    cfg: Config


def _cost_rates(md: MarketData, cfg: Config):
    u = md.universe
    bps = u["asset_class"].map(cfg.cost_bps).astype(float)
    bps = u["cost_bps"].fillna(bps)
    bps = bps + np.where(u["region"].str.upper() == "CN", cfg.cn_extra_bps, 0.0)
    rolls = u["asset_class"].map(cfg.rolls_per_year).astype(float)
    return (bps / 1e4).reindex(md.returns.columns), rolls.reindex(md.returns.columns)


def _execute(target: pd.DataFrame, md: MarketData, ctx: Context, cfg: Config, buffer: bool):
    """调仓缓冲 + 执行滞后。返回 (持仓, 毛收益, 成本)。"""
    T = target.values
    vol = ctx.vol.values
    held = np.zeros_like(T)
    cur = np.zeros(T.shape[1])
    for t in range(len(T)):
        diff = T[t] - cur
        if buffer:
            trade = (np.abs(diff) * np.nan_to_num(vol[t], nan=1.0) >= cfg.buffer_risk) | \
                    ((T[t] == 0) & (cur != 0)) | (np.sign(T[t]) * np.sign(cur) < 0)
            cur = cur + np.where(trade, diff, 0.0)
        else:
            cur = T[t].copy()
        held[t] = cur
    pos = pd.DataFrame(held, index=target.index, columns=target.columns).shift(cfg.exec_lag).fillna(0.0)
    gross = (pos.shift(1).fillna(0.0) * md.returns)
    rate, rolls = _cost_rates(md, cfg)
    trade_cost = pos.diff().abs().fillna(pos.abs()) * rate
    roll_cost = pos.abs() * (rate * 2 * rolls / cfg.ann_factor)
    cost = (trade_cost + roll_cost).sum(axis=1)
    return pos, gross, cost


def _fees(gross_after_cost: pd.Series, cfg: Config):
    if cfg.mgmt_fee == 0 and cfg.perf_fee == 0:
        return gross_after_cost, pd.Series(0.0, index=gross_after_cost.index)
    r = gross_after_cost.values
    out = np.zeros_like(r)
    fee = np.zeros_like(r)
    nav, hwm, year_start = 1.0, 1.0, None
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


def run(md: MarketData, cfg: Config, ctx: Context = None) -> Result:
    ctx = ctx or Context(md, cfg)
    eng: Dict[str, pd.DataFrame] = {
        "A": engine_a(md, ctx, cfg),
        "B": engine_b(md, ctx, cfg),
        "C": engine_c(md, ctx, cfg),
        "D": engine_d_leadlag(md, ctx, cfg),
    }
    live = {k: v for k, v in eng.items() if v.abs().values.sum() > 0 and cfg.engine_weights.get(k, 0) > 0}
    wsum = sum(cfg.engine_weights[k] for k in live)
    ew = {k: cfg.engine_weights[k] / wsum for k in live}

    abc = sum(ew[k] * eng[k] for k in live if k != "D")
    overlay = tail_overlay(abc, md, ctx, cfg) if (cfg.d_overlay_on and "D" in live) else abc * 0.0
    combined = sum(ew[k] * eng[k] for k in live) + overlay       # 同一品种多空自动轧差

    target = scale_to_vol(combined, ctx.cov, cfg.port_target_vol, cfg.max_gross_leverage)
    scale = (target.abs().sum(axis=1) / combined.abs().sum(axis=1).replace(0, np.nan)).fillna(0.0)

    pos, gross, cost = _execute(target, md, ctx, cfg, buffer=True)
    gross_ret = gross.sum(axis=1)
    net_before_fee = gross_ret - cost
    ret, fee = _fees(net_before_fee, cfg)
    nav = (1 + ret).cumprod()

    # 贡献分解：按"理论目标仓位"拆分，差额（缓冲带来的偏离）计入"执行偏差"
    lagged_scale = scale.shift(cfg.exec_lag + 1).fillna(0.0)
    R = md.returns
    contrib = {}
    for k in live:
        p = (ew[k] * eng[k]).shift(cfg.exec_lag + 1).fillna(0.0)
        contrib[k] = (p.mul(lagged_scale, axis=0) * R).sum(axis=1)
    ov = (overlay.shift(cfg.exec_lag + 1).fillna(0.0).mul(lagged_scale, axis=0) * R).sum(axis=1)
    contrib["D_overlay"] = ov
    engine_contrib = pd.DataFrame(contrib)
    engine_contrib["执行偏差"] = gross_ret - engine_contrib.sum(axis=1)

    cls = md.universe["asset_class"]
    class_contrib = gross.T.groupby(cls).sum().T

    # 各引擎独立运行（各自 10% 波动、同样的缓冲/执行/成本），用于相关性与单引擎统计
    eng_ret = {}
    for k in live:
        e = eng[k] + (overlay / ew["D"] if k == "D" else 0.0)
        _, g, c = _execute(e, md, ctx, cfg, buffer=True)
        eng_ret[k] = g.sum(axis=1) - c
    engine_ret = pd.DataFrame(eng_ret)

    return Result(nav, ret, gross_ret, cost, fee, pos, engine_ret, engine_contrib,
                  class_contrib, ov, scale, cfg)
