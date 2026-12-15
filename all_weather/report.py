"""绩效指标和年度收益表。"""
import numpy as np
import pandas as pd

from .backtest import TRADING_DAYS, Result


def max_drawdown(nav: pd.Series) -> float:
    return float((nav / nav.cummax() - 1).min())


def longest_underwater_days(nav: pd.Series) -> int:
    """从前高回落到重新创新高（或到样本结束）的最长自然日数。"""
    peak = nav.cummax()
    under = nav < peak
    longest, start = 0, None
    for d, u in under.items():
        if u and start is None:
            start = d
        elif not u and start is not None:
            longest, start = max(longest, (d - start).days), None
    if start is not None:
        longest = max(longest, (nav.index[-1] - start).days)
    return longest


def metrics(res: Result) -> dict:
    r = res.returns.iloc[1:]
    years = (res.nav.index[-1] - res.nav.index[0]).days / 365.25
    cagr = (res.nav.iloc[-1] / res.nav.iloc[0]) ** (1 / years) - 1
    vol = r.std() * np.sqrt(TRADING_DAYS)
    excess = r - res.cash_returns.iloc[1:]
    mdd = max_drawdown(res.nav)
    yearly = yearly_returns({res.name: res})[res.name]
    return {
        "年化收益": cagr,
        "年化波动": vol,
        "夏普": excess.mean() / r.std() * np.sqrt(TRADING_DAYS),
        "最大回撤": mdd,
        "卡玛": cagr / abs(mdd) if mdd < 0 else np.nan,
        "最长回撤天数": longest_underwater_days(res.nav),
        "最差年份": yearly.min(),
        "平均杠杆": res.leverage.mean(),
        "年换手": res.turnover.sum() / years,
    }


def summary_table(results: dict) -> pd.DataFrame:
    return pd.DataFrame({name: metrics(res) for name, res in results.items()}).T


def yearly_returns(results: dict) -> pd.DataFrame:
    """自然年收益；首尾不满一年的按实际区间计算。"""
    out = {}
    for name, res in results.items():
        nav = res.nav
        year_end = nav.groupby(nav.index.year).last()
        prev = year_end.shift(1)
        prev.iloc[0] = nav.iloc[0]
        out[name] = year_end / prev - 1
    return pd.DataFrame(out)


def format_summary(df: pd.DataFrame) -> pd.DataFrame:
    pct = ["年化收益", "年化波动", "最大回撤", "最差年份"]
    out = df.copy().astype(object)
    for c in df.columns:
        if c in pct:
            out[c] = df[c].map(lambda v: f"{v:.1%}")
        elif c == "最长回撤天数":
            out[c] = df[c].map(lambda v: f"{int(v)}")
        elif c in ("平均杠杆", "年换手"):
            out[c] = df[c].map(lambda v: f"{v:.2f}x" if c == "平均杠杆" else f"{v:.0%}")
        else:
            out[c] = df[c].map(lambda v: f"{v:.2f}")
    return out


def to_markdown(df: pd.DataFrame, index_name: str = "") -> str:
    """不依赖 tabulate 的简易 Markdown 表格。"""
    header = "| " + " | ".join([index_name] + [str(c) for c in df.columns]) + " |"
    sep = "|" + "---|" * (len(df.columns) + 1)
    rows = ["| " + " | ".join([str(i)] + [str(v) for v in row]) + " |" for i, row in zip(df.index, df.values)]
    return "\n".join([header, sep, *rows])
