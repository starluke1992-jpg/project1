"""评估 1：趋势过滤到底有没有用。

从四个角度检验（evaluate.py 负责组装成报告）：
  1. 有、无过滤的组合对比：直接比较回测结果；
  2. 空仓期收益：被过滤掉的那些时间，资产的超额收益是不是真的更差；
  3. 交易统计：把连续持有的一段当作一笔交易，算胜率、赔率、盈亏比、每笔期望和持有天数，
     口径和作者 11/5、12/1 两篇一致，方便对照；
  4. 随机择时基准：把每个资产的"持有/空仓"序列整体循环平移。平移后持有天数的分布、在场时间、
     交易笔数都不变，只是和行情错开了。真实信号要明显好于这些随机时点，才说明择时有信息量。

时间对齐和回测引擎一致：信号日 s 收盘算出的暴露，s+1 日收盘成交，从 s+2 日的收益开始生效。
"""
import numpy as np
import pandas as pd

from allocation.filters import ma_mom_exposure, negative_trend_exposure
from allocation.strategies import RPConfig

TRADING_DAYS = 252


def exposure_history(total: pd.DataFrame, cash: pd.Series, dates, cfg: RPConfig,
                     volume: pd.DataFrame = None) -> pd.DataFrame:
    """每个信号日的暴露系数（行：信号日，列：资产）。数据不足的资产为 NaN。

    价格由全历史累计得到；均线和动量只看比值，所以和回测里按截至信号日计算的结果相同。
    """
    prices = (1 + total.fillna(0)).cumprod().where(total.notna().cummax())
    cash_idx = (1 + cash.fillna(0)).cumprod()
    rows = {}
    for d in pd.DatetimeIndex(dates):
        p = prices.loc[:d]
        if cfg.trend == "ma_mom":
            rows[d] = ma_mom_exposure(p, cash_idx.loc[:d], cfg.ma, cfg.mom)
        elif cfg.trend == "neg_trend":
            v = volume.loc[:d] if volume is not None else None
            rows[d] = negative_trend_exposure(p, v, cfg.neg_threshold)
        else:
            raise ValueError(f"没有趋势过滤可评估：trend={cfg.trend}")
    return pd.DataFrame(rows).T.reindex(columns=total.columns)


def to_daily(at_signals: pd.DataFrame, index: pd.DatetimeIndex, lag: int = 1) -> pd.DataFrame:
    """信号日的值展开成每天生效的值：信号日 s 的值从 s+lag+1 日的收益开始生效，保持到下一次信号。"""
    return at_signals.reindex(index).shift(lag + 1).ffill()


def extract_trades(exposure: pd.Series, excess: pd.Series, weights: pd.Series = None,
                   held_before: bool = False) -> pd.DataFrame:
    """连续暴露 > 0 的一段算一笔交易（序列通常是截取到评估区间的部分）。

    exposure：每天生效的暴露（NaN 当作 0）；excess：资产日超额收益（相对现金）；
    weights：该资产在组合里的日初权重（可选，用来算对组合的贡献）；
    held_before：区间开始前一天是否已经持有——是的话，第一笔是从区间外开始的。
    裸收益 = Π(1 + 暴露 × 超额收益) − 1；组合贡献 = Σ 日初权重 × 超额收益。
    完整 = False：区间开始前已开仓，或到区间结束还没平仓。这些交易只看到一部分，统计时不计。
    """
    idx = exposure.index
    e = exposure.fillna(0).to_numpy(dtype=float)
    x = excess.reindex(idx).fillna(0).to_numpy(dtype=float)
    w = weights.reindex(idx).fillna(0).to_numpy(dtype=float) if weights is not None else None
    rows, i, n = [], 0, len(e)
    while i < n:
        if e[i] <= 0:
            i += 1
            continue
        j = i
        while j + 1 < n and e[j + 1] > 0:
            j += 1
        seg = slice(i, j + 1)
        rows.append({
            "开始": idx[i], "结束": idx[j], "天数": j - i + 1,
            "裸收益": float(np.prod(1 + e[seg] * x[seg]) - 1),
            "组合贡献": float((w[seg] * x[seg]).sum()) if w is not None else np.nan,
            "开仓权重": float(w[i]) if w is not None else np.nan,
            "完整": not ((i == 0 and held_before) or j == n - 1),
        })
        i = j + 1
    return pd.DataFrame(rows, columns=["开始", "结束", "天数", "裸收益", "组合贡献", "开仓权重", "完整"])


def trade_stats(trades: pd.DataFrame, col: str = "裸收益") -> dict:
    """胜率、赔率（平均盈利 / 平均亏损）、盈亏比（总盈利 / 总亏损）、每笔期望、持有天数。只统计完整的交易。"""
    t = trades[trades["完整"].astype(bool)].dropna(subset=[col]) if len(trades) else trades
    if len(t) == 0:
        return {"笔数": 0}
    v = t[col]
    wins, losses = v[v > 0], v[v < 0]
    return {
        "笔数": len(v),
        "胜率": len(wins) / len(v),
        "赔率": wins.mean() / abs(losses.mean()) if len(wins) and len(losses) else np.nan,
        "盈亏比": wins.sum() / abs(losses.sum()) if len(losses) and losses.sum() != 0 else np.nan,
        "每笔期望": float(v.mean()),
        "盈利笔持有天数": float(t.loc[v > 0, "天数"].mean()) if len(wins) else np.nan,
        "亏损笔持有天数": float(t.loc[v < 0, "天数"].mean()) if len(losses) else np.nan,
    }


def payoff_decomposition(trades: pd.DataFrame) -> dict:
    """作者 12/1 的拆法：加权赔率 = 开仓权重比 × 裸赔率 × 修正项 C。盈亏按组合贡献的正负划分。"""
    t = trades[trades["完整"].astype(bool)].dropna(subset=["组合贡献"]) if len(trades) else trades
    win, loss = t[t["组合贡献"] > 0], t[t["组合贡献"] < 0]
    if len(win) == 0 or len(loss) == 0:
        return {}
    w_ratio = win["开仓权重"].mean() / loss["开仓权重"].mean() if loss["开仓权重"].mean() > 0 else np.nan
    naked = win["裸收益"].mean() / abs(loss["裸收益"].mean()) if loss["裸收益"].mean() != 0 else np.nan
    payoff = win["组合贡献"].mean() / abs(loss["组合贡献"].mean())
    return {"加权赔率": payoff, "开仓权重比": w_ratio, "裸赔率": naked,
            "修正项C": payoff / (w_ratio * naked) if w_ratio and naked else np.nan,
            "盈利笔平均开仓权重": win["开仓权重"].mean(), "亏损笔平均开仓权重": loss["开仓权重"].mean()}


def in_out_returns(exposure: pd.DataFrame, excess: pd.DataFrame) -> pd.DataFrame:
    """按每天生效的暴露（1 / 0.5 / 0）分组，资产在各组里的年化平均超额收益。"""
    rows = {}
    for a in exposure.columns:
        x, e = excess[a], exposure[a]
        ok = x.notna() & e.notna()
        x, e = x[ok], e[ok]
        if len(x) == 0:
            continue
        ann = lambda m: float(x[m].mean() * TRADING_DAYS) if m.any() else np.nan  # noqa: E731
        full, half, out = ann(e >= 1), ann((e > 0) & (e < 1)), ann(e <= 0)
        rows[a] = {"在场时间": float((e > 0).mean()), "满仓期年化超额": full, "半仓期年化超额": half,
                   "空仓期年化超额": out, "空仓减满仓": out - full if pd.notna(out) and pd.notna(full) else np.nan}
    return pd.DataFrame(rows).T


def _shift_valid(col: np.ndarray, valid: np.ndarray, k: int) -> np.ndarray:
    """只在有数据的那些天里循环平移暴露序列。"""
    out = col.copy()
    pos = np.where(valid)[0]
    out[pos] = np.roll(col[pos], k)
    return out


def _random_shifts(rng, n_valid: int) -> int:
    lo = min(126, max(n_valid // 4, 1))
    hi = max(n_valid - lo, lo + 1)
    return int(rng.integers(lo, hi))


def _portfolio_stats(r: np.ndarray) -> dict:
    if len(r) < 2 or np.std(r) == 0:
        return {"年化超额": np.nan, "夏普": np.nan, "最大回撤": np.nan}
    nav = np.cumprod(1 + r)
    return {"年化超额": float(np.mean(r) * TRADING_DAYS),
            "夏普": float(np.mean(r) / np.std(r, ddof=1) * np.sqrt(TRADING_DAYS)),
            "最大回撤": float((nav / np.maximum.accumulate(nav) - 1).min())}


def timing_null(base_weights: pd.DataFrame, exposure: pd.DataFrame, excess: pd.DataFrame,
                rows_mask: pd.Series, n: int = 500, seed: int = 0) -> dict:
    """组合层面的随机择时基准（近似计算）。

    近似组合的日超额收益 = Σ 不过滤时的权重 × 暴露 × 资产超额收益（不重算波动率缩放和缓冲带）。
    随机平移只在评估区间内有数据的日子里做，不会把区间外（比如留出期）的信号挪进来。
    返回：真实暴露、不过滤（暴露恒为 1）、随机平移 n 次的统计，以及真实夏普在随机分布里的位置。
    同时给出每个资产"空仓减满仓"超额收益差在随机分布里的位置。
    """
    cols = list(excess.columns)
    X = excess[cols].fillna(0).to_numpy()
    W = base_weights.reindex(index=excess.index, columns=cols).fillna(0).to_numpy()
    E = exposure.reindex(index=excess.index, columns=cols).to_numpy(dtype=float)
    m = rows_mask.reindex(excess.index).fillna(False).to_numpy(dtype=bool)
    valid = excess[cols].notna().to_numpy() & ~np.isnan(E) & m[:, None]
    E = np.where(valid, E, 0.0)

    def port(Emat):
        return _portfolio_stats((W * Emat * X).sum(axis=1)[m])

    def spreads(Emat):
        out = np.full(len(cols), np.nan)
        for j in range(len(cols)):
            ok = valid[:, j] & m
            full, zero = ok & (Emat[:, j] >= 1), ok & (Emat[:, j] <= 0)
            if full.any() and zero.any():
                out[j] = (X[zero, j].mean() - X[full, j].mean()) * TRADING_DAYS
        return out

    actual, unfiltered = port(E), port(np.where(valid, 1.0, 0.0))
    actual_spread = spreads(E)
    rng = np.random.default_rng(seed)
    null_rows, null_spreads = [], []
    for _ in range(n):
        Es = E.copy()
        for j in range(len(cols)):
            nv = int(valid[:, j].sum())
            if nv > 2:
                Es[:, j] = _shift_valid(E[:, j], valid[:, j], _random_shifts(rng, nv))
        null_rows.append(port(Es))
        null_spreads.append(spreads(Es))
    null = pd.DataFrame(null_rows)
    ns = np.array(null_spreads)
    sharpe_p = (1 + (null["夏普"] >= actual["夏普"]).sum()) / (n + 1) if n else np.nan
    spread_rank = pd.DataFrame({
        "空仓减满仓（真实）": actual_spread,
        "随机中位数": np.nanmedian(ns, axis=0) if n else np.nan,
        "p值（随机不差于真实的比例）": [((1 + np.sum(ns[:, j] <= actual_spread[j])) / (n + 1))
                              if n and not np.isnan(actual_spread[j]) else np.nan for j in range(len(cols))],
    }, index=cols)
    return {"actual": actual, "unfiltered": unfiltered, "null": null, "sharpe_p": sharpe_p,
            "spread": spread_rank, "n": n}
