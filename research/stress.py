"""评估 4：压力情景与集中度。

1. 历史情景：在几段已知的危机窗口里，各策略的区间收益和区间内最大回撤，以及各大类资产当时的表现。
   只统计完全落在评估区间内、并且有数据的窗口，所以开发期不会偷看留出期（2019 年以后）的情景。
2. 集中度：单一资产、债券大类的权重最高到过多少（作者的基金 8 月底 30 年国债一度占 84.6%）。
3. 假设冲击：把几组冲击（如股债同跌、长债大跌）作用在某一天的持仓上，估算组合当天的损失。
   用"最新持仓"和"债券权重最高那天的持仓"各算一次。
"""
import numpy as np
import pandas as pd

from .capture import class_average
from .metrics import DEV, HOLDOUT

# (名称, 开始, 结束)。2026 年两段取自作者文章描述的时间。
SCENARIOS = [
    ("2013 钱荒与债市大跌", "2013-06-01", "2013-11-29"),
    ("2015 股灾", "2015-06-12", "2015-08-26"),
    ("2016 年初熔断", "2016-01-01", "2016-01-28"),
    ("2016 年底债市大跌", "2016-10-24", "2016-12-20"),
    ("2018 贸易摩擦与 A 股熊市", "2018-01-29", "2018-12-28"),
    ("2020 新冠冲击", "2020-02-20", "2020-03-23"),
    ("2022 海外股债双杀", "2022-01-03", "2022-10-31"),
    ("2024 年初小盘股踩踏", "2024-01-02", "2024-02-05"),
    ("2026 战争冲击（据作者文章）", "2026-02-27", "2026-04-03"),
    ("2026 年 11 月\"什么都卖\"（据作者文章）", "2026-11-06", "2026-11-25"),
]

# 各大类的假设冲击（当天收益）。债券 −3% 约相当于 10 年国债收益率上行 35 个基点。
SHOCKS = {
    "股债同跌": {"equity": -0.10, "bond": -0.03, "gold": -0.05, "commodity": -0.08},
    "长债大跌（收益率约 +60bp）": {"bond": -0.05},
    "什么都卖": {"equity": -0.10, "bond": -0.02, "gold": -0.08, "commodity": -0.10},
    "股市急跌": {"equity": -0.15},
}
CLASSES = ("equity", "bond", "gold", "commodity")
CLASS_NAMES = {"equity": "股票", "bond": "债券", "gold": "黄金", "commodity": "商品"}


def period_range(period: str, index: pd.DatetimeIndex):
    if period == "dev":
        return pd.Timestamp(DEV[0]), pd.Timestamp(DEV[1])
    if period == "holdout":
        return pd.Timestamp(HOLDOUT[0]), index[-1]
    return index[0], index[-1]


def _window_stats(daily: pd.Series, start, end) -> tuple:
    r = daily.loc[start:end].dropna()
    if len(r) == 0:
        return np.nan, np.nan
    nav = (1 + r).cumprod()
    return float(nav.iloc[-1] - 1), float((nav / nav.cummax().clip(lower=1.0) - 1).min())


def scenario_table(strategies: dict, total: pd.DataFrame, classes: dict, period: str,
                   scenarios=SCENARIOS) -> tuple:
    """返回 (表格, 跳过的情景及原因)。strategies：名称 -> 日收益。"""
    lo, hi = period_range(period, total.index)
    data_lo, data_hi = total.dropna(how="all").index[0], total.index[-1]
    rows, skipped = [], []
    for name, s, e in scenarios:
        s, e = pd.Timestamp(s), pd.Timestamp(e)
        if s < lo or e > hi:
            skipped.append(f"{name}：不在评估区间内")
            continue
        if s < data_lo or e > data_hi:
            skipped.append(f"{name}：没有数据")
            continue
        row = {"情景": name, "区间": f"{s:%Y-%m-%d} ~ {e:%Y-%m-%d}"}
        for k, r in strategies.items():
            ret, mdd = _window_stats(r, s, e)
            row[f"{k}·收益"] = ret
            row[f"{k}·区间回撤"] = mdd
        for c in CLASSES:
            avg = class_average(total, classes, c)
            if len(avg):
                row[f"{CLASS_NAMES[c]}（大类平均）"] = _window_stats(avg, s, e)[0]
        rows.append(row)
    return pd.DataFrame(rows).set_index("情景") if rows else pd.DataFrame(), skipped


def class_weights(weights: pd.DataFrame, classes: dict) -> pd.DataFrame:
    return weights.T.groupby(lambda a: classes.get(a, "other")).sum().T


def concentration(res, classes: dict, period: str) -> dict:
    """单一资产和债券大类的最高权重及日期，以及区间内债券的平均权重。"""
    w = res.weights
    lo, hi = period_range(period, w.index)
    w = w.loc[lo:hi]
    if w.empty or (w.abs().to_numpy().sum() == 0):
        return {}
    stacked = w.abs().stack()
    (d_max, a_max), v_max = stacked.idxmax(), stacked.max()
    cw = class_weights(w, classes)
    out = {"单一资产最高权重": float(v_max), "对应资产": a_max, "对应日期": d_max}
    if "bond" in cw.columns:
        out.update({"债券最高权重": float(cw["bond"].max()), "债券最高权重日期": cw["bond"].idxmax(),
                    "债券平均权重": float(cw["bond"].mean())})
    return out


def shock_impact(weights: pd.Series, classes: dict, shock: dict) -> float:
    return float(sum(w * shock.get(classes.get(a, ""), 0.0) for a, w in weights.items()))


def shock_table(res, classes: dict, period: str, shocks: dict = SHOCKS) -> pd.DataFrame:
    """用"区间最后一天的持仓"和"区间内债券权重最高那天的持仓"，估算各假设冲击下的单日损失。"""
    w = res.weights
    lo, hi = period_range(period, w.index)
    w = w.loc[lo:hi]
    if w.empty:
        return pd.DataFrame()
    dates = {"区间最后一天": w.index[-1]}
    cw = class_weights(w, classes)
    if "bond" in cw.columns and cw["bond"].max() > 0:
        dates["债券权重最高那天"] = cw["bond"].idxmax()
    rows = {}
    for label, d in dates.items():
        row = {"日期": f"{d:%Y-%m-%d}"}
        for c in CLASSES:
            if c in cw.columns:
                row[f"{CLASS_NAMES[c]}权重"] = float(cw.loc[d, c])
        for name, shock in shocks.items():
            row[name] = shock_impact(w.loc[d], classes, shock)
        rows[label] = row
    return pd.DataFrame(rows).T
