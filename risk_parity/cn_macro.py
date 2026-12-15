"""中国宏观因子：引擎 B 的“宏观”那一半用的增长、通胀、信用、资金、仓单五个信号。

口径沿用另一份 B 引擎复刻研究（数据随研究包一起提供，见 data/cn_macro/SOURCES.md）：

  G 增长：制造业 PMI 近 3 个月均值减前 3 个月均值，和工业增加值同比减 3 个有效观测前的同比，
          两项各自标准化、按各自的发布日对齐后取平均
  I 通胀：PPI 同比相对 3 个月前的变化
  K 信用：滚动 12 个月社融增量 ÷ 近四季名义 GDP，减去一年前的同一比率（次月最后一天才算公布）
  L 资金：一周 Shibor 的 60 日均值减 20 日均值（正值 = 资金变松）
  S 仓单：各品种上期所仓单相对 28 天前、364 天前的收缩幅度 (旧 − 新) / (旧 + 新 + 1)，两项相加

G、I、K 和 L 都除以此前样本标准差的 2 倍再截到 ±1（G、I、K 用此前 60 个月、至少 24 个；
L 用此前 252 个交易日、至少 125 个），不减均值，保留经济含义上的零点。S 本身就在 ±1 之间。

“分期传导”：G、I、K 取当时可见值、30 天前可见值、60 天前可见值的平均（lags=(0, 30, 60)）；
lags=(0,) 时只用当时最新的读数。L、S 不做平均。

时点：信号日 t 只用 t 之前（不含 t 当天）已经公布的数据。V3 在周五收盘算信号、按周五收盘价调仓，
所以周五当天公布的数据要到下一周才用。月度数据的发布日以研究包里的日期为准（缺失的月份用保守的假设日期）。
"""
from pathlib import Path

import numpy as np
import pandas as pd

MACRO_DIR = Path(__file__).resolve().parents[1] / "data" / "cn_macro"
WARRANT_ASSETS = {"CN_CU": "CU", "CN_AL": "AL", "CN_RB": "RB", "CN_SC": "SC"}   # 有仓单数据的品种


def _standard(x: pd.Series, window: int, need: int) -> pd.Series:
    """除以此前 window 个观测（不含当期）的样本标准差的 2 倍，截到 ±1。"""
    prior_sd = x.shift().rolling(window, min_periods=need).std()
    return (x / (2 * prior_sd.replace(0, np.nan))).clip(-1, 1)


def _at_publication(x: pd.Series, stamps: pd.Series, seen: pd.DatetimeIndex, lag_days: int) -> np.ndarray:
    """每个观测从发布日 + lag_days 起可见；返回 seen 每个时点最近一个可见值。"""
    a = x.dropna().copy()
    a.index = pd.DatetimeIndex(pd.to_datetime(stamps.loc[a.index])) + pd.Timedelta(days=lag_days)
    if not (a.index.is_monotonic_increasing and a.index.is_unique and not a.index.hasnans):
        raise ValueError("宏观数据的发布日缺失或顺序不对")
    return a.reindex(seen, method="ffill").to_numpy()


def _supply(w: pd.DataFrame) -> pd.DataFrame:
    """仓单收缩信号：相对 28 天前、364 天前的变化，(旧 − 新) / (旧 + 新 + 1) 两项相加后截到 ±1。"""
    def tight(days):
        before = w.reindex(w.index - pd.Timedelta(days=days), method="ffill",
                           tolerance=pd.Timedelta(days=21)).set_axis(w.index)
        return (before - w) / (before + w + 1)
    return (tight(28) + tight(364)).clip(-1, 1)


def load_raw(data_dir=MACRO_DIR) -> dict:
    data_dir = Path(data_dir)
    macro = pd.read_csv(data_dir / "macro.csv", index_col="month")
    macro.index = pd.PeriodIndex(macro.index, freq="M")
    if not macro.index.equals(pd.period_range(macro.index[0], macro.index[-1], freq="M")):
        raise ValueError("macro.csv 应该是连续的月度数据")
    shibor = pd.read_csv(data_dir / "liquidity.csv", index_col=0, parse_dates=[0])["shibor_1w"].dropna()
    w1 = pd.read_csv(data_dir / "warrants.csv", index_col=0, parse_dates=[0])
    w2 = pd.read_csv(data_dir / "resources.csv", index_col=0, parse_dates=[0])
    return {"macro": macro, "shibor": shibor, "warrants": w1[["CU", "AL", "RB"]], "warrants_sc": w2[["SC"]]}


def monthly_signals(raw: dict) -> dict:
    """标准化后的月度信号（还没按发布日对齐）：{名称: (序列, 发布日那一列)}。"""
    z = raw["macro"]
    st = lambda x: _standard(x, 60, 24)
    ytd = z["gdp_ytd"].dropna()
    q = ytd.diff().where(ytd.index.month != 3, ytd)            # 年内累计 → 单季
    gdp = q.rolling(4).sum().reindex(z.index, method="ffill")
    impulse = (z["tsf"].rolling(12).sum() / gdp).diff(12)
    return {"pmi": (st(z["pmi"].rolling(3).mean().diff(3)), z["pmi_date"]),
            "ip": (st(z["ip_yoy"].dropna().diff(3)), z["ip_date"]),      # 1 月没有单独的数，2 月是合并值
            "ppi": (st(z["ppi_yoy"].diff(3)), z["ppi_date"]),
            "credit": (st(impulse), z["credit_date"])}


def factors(dates, lags=(0, 30, 60), monthly_delay: int = 1, market_delay: int = 1, raw: dict = None,
            data_dir=MACRO_DIR) -> pd.DataFrame:
    """dates 每个时点的 G、I、K、L 和各品种的仓单信号 S_<资产>。

    monthly_delay / market_delay：月度数据、Shibor 和仓单分别要早于信号日几天公布（默认 1：不含当天）。
    """
    raw = load_raw(data_dir) if raw is None else raw
    dates = pd.DatetimeIndex(dates)
    sig = monthly_signals(raw)

    def monthly(name, lag):
        x, stamps = sig[name]
        return _at_publication(x, stamps, dates - pd.Timedelta(days=monthly_delay), lag)

    out = pd.DataFrame(index=dates)
    for col, parts in (("G", ("pmi", "ip")), ("I", ("ppi",)), ("K", ("credit",))):
        per_lag = [np.mean([monthly(n, lag) for n in parts], axis=0) for lag in lags]
        out[col] = np.mean(per_lag, axis=0)
    r = raw["shibor"]
    ease = _standard(r.rolling(60).mean() - r.rolling(20).mean(), 252, 125)
    seen = dates - pd.Timedelta(days=market_delay)
    out["L"] = ease.reindex(seen, method="ffill", tolerance=pd.Timedelta(days=15)).to_numpy()
    for frame in (raw["warrants"], raw["warrants_sc"]):
        s = _supply(frame).reindex(seen, method="ffill", tolerance=pd.Timedelta(days=21))
        for c in frame.columns:
            out["S_" + c] = s[c].to_numpy()
    return out
