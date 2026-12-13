"""评估 2：捕获率与市场环境。

捕获率：按周（或月）收益，把基准上涨的那些期和下跌的那些期分开，
  上行捕获 = 策略在基准上涨期的平均收益 / 基准上涨期的平均收益
  下行捕获 = 策略在基准下跌期的平均收益 / 基准下跌期的平均收益
下行捕获明显低于上行捕获，就是"涨时跟得上、跌时少亏"。同时给出相关性、贝塔、跟踪误差和跑赢比例。

市场环境：按月把股票、债券（各自大类内资产的等权平均）的涨跌组合成四种环境，
看策略在每种环境里的平均月收益。"股跌债跌"是风险平价最怕的环境。
"""
import numpy as np
import pandas as pd

PERIODS_PER_YEAR = {"W": 52, "M": 12}
REGIMES = ["股涨债涨", "股涨债跌", "股跌债涨", "股跌债跌"]


def to_periodic(daily_returns: pd.Series, freq: str = "W") -> pd.Series:
    """日收益合成为周（W，周五为周末）或月（M）收益。"""
    rule = {"W": "W-FRI", "M": "ME"}[freq]
    r = daily_returns.dropna()
    out = (1 + r).resample(rule).prod() - 1
    counts = r.resample(rule).count()
    return out[counts > 0]


def capture_stats(strategy: pd.Series, benchmark: pd.Series, periods_per_year: int = 52) -> dict:
    """strategy、benchmark 是同频率的期收益。"""
    df = pd.concat([strategy, benchmark], axis=1, join="inner").dropna()
    if len(df) < 3:
        return {}
    s, b = df.iloc[:, 0], df.iloc[:, 1]
    up, down = b > 0, b < 0
    beta = float(np.cov(s, b, ddof=1)[0, 1] / b.var(ddof=1)) if b.var(ddof=1) > 0 else np.nan
    return {
        "期数": len(df),
        "上行捕获": float(s[up].mean() / b[up].mean()) if up.any() else np.nan,
        "下行捕获": float(s[down].mean() / b[down].mean()) if down.any() else np.nan,
        "相关性": float(s.corr(b)),
        "贝塔": beta,
        "跟踪误差": float((s - b).std(ddof=1) * np.sqrt(periods_per_year)),
        "跑赢期数占比": float((s > b).mean()),
    }


def capture_table(strategies: dict, benchmarks: dict, freq: str = "W") -> pd.DataFrame:
    """strategies、benchmarks：名称 -> 日收益。每个策略对每个基准算一行。"""
    rows = []
    for s_name, s in strategies.items():
        sp = to_periodic(s, freq)
        for b_name, b in benchmarks.items():
            if s_name == b_name:
                continue
            st = capture_stats(sp, to_periodic(b, freq), PERIODS_PER_YEAR[freq])
            if st:
                rows.append({"策略": s_name, "基准": b_name, **st})
    return pd.DataFrame(rows)


def class_average(total: pd.DataFrame, classes: dict, cls: str) -> pd.Series:
    """某个大类内资产日收益的等权平均（有数据的资产参与）。"""
    cols = [a for a, c in classes.items() if c == cls and a in total.columns]
    return total[cols].mean(axis=1, skipna=True) if cols else pd.Series(dtype=float)


def regime_labels(total: pd.DataFrame, classes: dict) -> pd.Series:
    """按月标记市场环境（股票、债券各取大类等权平均的月收益）。"""
    eq = to_periodic(class_average(total, classes, "equity"), "M")
    bd = to_periodic(class_average(total, classes, "bond"), "M")
    df = pd.concat([eq, bd], axis=1, join="inner").dropna()
    lab = np.where(df.iloc[:, 0] >= 0, np.where(df.iloc[:, 1] >= 0, REGIMES[0], REGIMES[1]),
                   np.where(df.iloc[:, 1] >= 0, REGIMES[2], REGIMES[3]))
    return pd.Series(lab, index=df.index)


def regime_table(strategies: dict, labels: pd.Series) -> pd.DataFrame:
    """每种环境的月数，以及各策略在该环境里的平均月收益和正收益月占比。"""
    monthly = pd.DataFrame({k: to_periodic(v, "M") for k, v in strategies.items()}).reindex(labels.index)
    rows = {}
    for reg in REGIMES:
        m = labels == reg
        row = {"月数": int(m.sum())}
        for k in monthly.columns:
            v = monthly.loc[m, k].dropna()
            row[f"{k}·平均月收益"] = float(v.mean()) if len(v) else np.nan
            row[f"{k}·正收益月占比"] = float((v > 0).mean()) if len(v) else np.nan
        rows[reg] = row
    return pd.DataFrame(rows).T
