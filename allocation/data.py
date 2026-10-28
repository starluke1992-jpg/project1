"""配置回测用的行情。

CSV 的 date 列是日期，其余各列：
  open/high/low/close   沪深300价格指数（000300），趋势系统在它上面出信号、按它的涨跌计盈亏
  stock                 沪深300全收益指数（H00300，分红再投资），股票部分
  bond                  中证全债指数（H11001，利息再投资），债券部分
  gold                  上海黄金交易所 Au99.99 收盘价（元/克），黄金部分
  cash（可选）           中证货币基金指数（H11025），趋势部分的资金另外按它拿现金收益
"""
import warnings

import pandas as pd

COLUMNS = ["open", "high", "low", "close", "stock", "bond", "gold"]


def load_assets(path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"], index_col="date").sort_index()
    missing = set(COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"缺少列: {sorted(missing)}，现有列: {list(df.columns)}")
    return df.astype(float)


def fetch_assets(start: str = "20041231", end: str | None = None,
                 bond: str = "H11001", cash: str | None = "H11025") -> pd.DataFrame:
    """用 akshare 从中证指数官网和上海黄金交易所拉取，按沪深300的交易日对齐。

    债券、黄金、货币基金指数在某个交易日没有数据时，用之前最近一天的收盘价。
    货币基金指数拉不到时跳过，趋势部分就不算现金收益。
    """
    try:
        import akshare as ak
    except ImportError as e:
        raise ImportError("需要先安装 akshare：pip install akshare") from e
    start = start.replace("-", "")
    end = (end or pd.Timestamp.today().strftime("%Y%m%d")).replace("-", "")

    out = _csindex(ak, "000300", start, end)
    out["stock"] = _align(_csindex(ak, "H00300", start, end)["close"], out.index)
    out["bond"] = _align(_csindex(ak, bond, start, end)["close"], out.index)
    raw = ak.spot_hist_sge(symbol="Au99.99")
    gold = pd.Series(pd.to_numeric(raw["close"]).to_numpy(), index=pd.to_datetime(raw["date"]))
    out["gold"] = _align(gold, out.index)
    if cash:
        try:
            out["cash"] = _align(_csindex(ak, cash, start, end)["close"], out.index)
        except Exception as e:  # 接口或指数代码有变化时，不影响其余数据
            warnings.warn(f"货币基金指数 {cash} 拉取失败，趋势部分不计现金收益：{e}")
    return out


def _csindex(ak, code: str, start: str, end: str) -> pd.DataFrame:
    raw = ak.stock_zh_index_hist_csindex(symbol=code, start_date=start, end_date=end)
    df = raw.rename(columns={"日期": "date", "开盘": "open", "最高": "high", "最低": "low", "收盘": "close"})
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index()[["open", "high", "low", "close"]].astype(float)
    return df[~df.index.duplicated(keep="last")]


def _align(s: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """对齐到 index 的交易日，当天没有值就用之前最近一天的。"""
    s = s.dropna().sort_index()
    s = s[~s.index.duplicated(keep="last")]
    return s.reindex(s.index.union(index)).ffill().reindex(index)
