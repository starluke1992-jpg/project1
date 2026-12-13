"""评估 3：收益归因。

两种拆法：
  1. 逐步叠加（阶梯）：纯两层风险平价 → 加单资产上限和波动率上限（= 静态风险平价）
     → 加趋势过滤（= 方案 A v1）→ 扣掉交易成本。每一步增加的年化超额收益，就是这一步的贡献。
     注意：阶梯的顺序会影响各步的数值，这里固定按上面的顺序。
  2. 按资产拆：组合日收益 = 现金收益 + Σ 日初权重 × 资产超额收益 − 交易成本，
     这个等式在回测引擎里是精确成立的，所以每个资产的贡献加起来正好等于组合收益。
用的是算术年化（日均值 × 252），这样各部分可以直接相加。
"""
import numpy as np
import pandas as pd

from .metrics import period_slice, summary

TRADING_DAYS = 252


def asset_contributions(res, excess: pd.DataFrame, period: str = "dev") -> pd.Series:
    """各资产对组合的年化贡献（算术），外加现金和交易成本两项；合计等于组合的算术年化收益。"""
    w0 = res.weights.shift(1).fillna(0.0)
    contrib = w0 * excess.reindex(index=w0.index, columns=w0.columns).fillna(0.0)
    contrib = period_slice(contrib, period)
    years = len(contrib) / TRADING_DAYS
    out = contrib.sum() / years
    out["现金"] = period_slice(res.cash, period).sum() / years
    out["交易成本"] = -period_slice(res.costs, period).sum() / years
    return out


def class_contributions(contrib: pd.Series, classes: dict) -> pd.Series:
    """按大类汇总资产贡献；现金和交易成本单独保留。"""
    grouped = contrib.groupby(lambda a: classes.get(a, a)).sum()
    order = [c for c in ("equity", "bond", "gold", "commodity") if c in grouped.index]
    rest = [c for c in grouped.index if c not in order]
    return grouped[order + rest]


def ladder(steps: list, period: str = "dev") -> pd.DataFrame:
    """steps：[(说明, 回测结果)]，按叠加顺序排列。给出每一步的指标和相对上一步的变化。"""
    rows, prev = [], None
    for label, res in steps:
        r = period_slice(res.returns, period)
        c = period_slice(res.cash, period).reindex(r.index).fillna(0.0)
        s = summary(r, res.cash)
        ex = float((r - c).mean() * TRADING_DAYS)
        row = {"步骤": label, "算术年化超额": ex, "年化收益": s.get("年化收益"), "夏普": s.get("夏普"),
               "最大回撤": s.get("最大回撤"), "这一步带来的超额": ex - prev if prev is not None else np.nan}
        rows.append(row)
        prev = ex
    return pd.DataFrame(rows).set_index("步骤")
