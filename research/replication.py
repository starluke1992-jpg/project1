"""评估 5：复制度检验。

把本仓库的策略和一条外部"目标净值"（比如从作者文章图表里提取的周度净值）放在同一组日期上比较：
相关性、贝塔、跟踪误差、累计收益和最大回撤；如果目标文件里还有同业平均之类的基准列，
再分别算策略和目标相对这个基准的上行、下行捕获，看简单的公开版本能复制作者的"涨跟多少、跌跌多少"到什么程度。

目标文件格式：CSV，第一列是日期，后面是净值列（列名随意，可用参数指定哪一列是目标、哪一列是基准）。
这类文件可能涉及第三方产品的业绩，建议放在 data/private/（不进 git）。
"""
import numpy as np
import pandas as pd

from .capture import capture_stats


def load_target(path, target_col: str = None, benchmark_col: str = None) -> tuple:
    """返回 (目标净值, 基准净值或 None)。默认第一列是目标；有第二列时当作基准。"""
    df = pd.read_csv(path, index_col=0, parse_dates=True).sort_index()
    df = df.apply(pd.to_numeric, errors="coerce")
    cols = list(df.columns)
    if not cols:
        raise ValueError(f"{path} 里没有净值列")
    tcol = target_col or cols[0]
    bcol = benchmark_col or (cols[1] if len(cols) > 1 and cols[1] != tcol else None)
    return df[tcol].dropna(), (df[bcol].dropna() if bcol else None)


def _periods_per_year(index: pd.DatetimeIndex) -> int:
    gap = float(np.median(np.diff(index.values).astype("timedelta64[D]").astype(float)))
    return max(1, int(round(365.25 / gap))) if gap > 0 else 52


def _max_dd(nav: pd.Series) -> float:
    return float((nav / nav.cummax() - 1).min())


def replication_stats(strategy_daily: pd.Series, target_nav: pd.Series, benchmark_nav: pd.Series = None) -> dict:
    """在目标净值的日期上比较。策略净值取每个目标日期当天或之前最近的收盘值。"""
    nav = (1 + strategy_daily.fillna(0)).cumprod()
    start = target_nav.index[0]
    if nav.index[0] > start or nav.index[-1] < target_nav.index[-1]:
        return {"错误": "策略数据没有覆盖目标净值的整个区间"}
    s_nav = nav.reindex(nav.index.union(target_nav.index)).ffill().reindex(target_nav.index)
    s = s_nav.pct_change().dropna()
    t = target_nav.pct_change().dropna()
    ppy = _periods_per_year(target_nav.index)
    beta = float(np.cov(s, t, ddof=1)[0, 1] / t.var(ddof=1)) if t.var(ddof=1) > 0 else np.nan
    out = {
        "区间": f"{target_nav.index[0]:%Y-%m-%d} ~ {target_nav.index[-1]:%Y-%m-%d}",
        "期数": len(t),
        "相关性": float(s.corr(t)),
        "策略对目标的贝塔": beta,
        "跟踪误差（年化）": float((s - t).std(ddof=1) * np.sqrt(ppy)),
        "策略累计收益": float(s_nav.iloc[-1] / s_nav.iloc[0] - 1),
        "目标累计收益": float(target_nav.iloc[-1] / target_nav.iloc[0] - 1),
        "策略最大回撤": _max_dd(s_nav / s_nav.iloc[0]),
        "目标最大回撤": _max_dd(target_nav / target_nav.iloc[0]),
    }
    if benchmark_nav is not None:
        b = benchmark_nav.reindex(target_nav.index).ffill().pct_change().dropna()
        cs, ct = capture_stats(s, b, ppy), capture_stats(t, b, ppy)
        out.update({"策略上行捕获": cs.get("上行捕获"), "策略下行捕获": cs.get("下行捕获"),
                    "目标上行捕获": ct.get("上行捕获"), "目标下行捕获": ct.get("下行捕获")})
    return out
