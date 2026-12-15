"""行情：从 Yahoo Finance 下载复权收盘价（含分红），缓存到本地 CSV，并清洗坏数据。"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

YAHOO_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
DEFAULT_CACHE = Path(__file__).resolve().parents[1] / "data" / "cache"


def fetch_yahoo(symbol: str) -> pd.DataFrame:
    """全部历史日线：close（拆分调整）、adjclose（拆分 + 分红调整）、volume。日期为交易所当地日期。"""
    import requests

    resp = requests.get(
        YAHOO_URL.format(symbol=symbol),
        params={"period1": 0, "period2": 9999999999, "interval": "1d",
                "events": "div,split", "includeAdjustedClose": "true"},
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=30,
    )
    resp.raise_for_status()
    chart = resp.json()["chart"]
    if not chart.get("result"):
        raise ValueError(f"{symbol}: Yahoo 没有返回数据 {chart.get('error')}")
    res = chart["result"][0]
    tz = res["meta"].get("exchangeTimezoneName", "UTC")
    idx = (pd.to_datetime(res["timestamp"], unit="s", utc=True)
           .tz_convert(tz).normalize().tz_localize(None))
    quote = res["indicators"]["quote"][0]
    adj = res["indicators"].get("adjclose", [{}])[0].get("adjclose", quote["close"])
    df = pd.DataFrame({"close": quote["close"], "adjclose": adj, "volume": quote["volume"]},
                      index=pd.DatetimeIndex(idx, name="date"), dtype=float)
    return df[~df.index.duplicated(keep="last")].sort_index()


def load_raw(symbol: str, cache_dir=DEFAULT_CACHE, refresh: bool = False) -> pd.DataFrame:
    path = Path(cache_dir) / f"{symbol.replace('^', '_')}.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path, index_col="date", parse_dates=True)
    df = fetch_yahoo(symbol)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)
    return df


def clean_prices(raw: pd.DataFrame, max_daily_move: float | None = None, name: str = "") -> pd.Series:
    """复权价格序列，处理 Yahoo 数据里的两类问题：

    1. 成交量为 0 的日子价格不可信（上市前、停牌日常给出假价格）：当天视为没有成交，沿用前一天价格。
    2. 一天暴涨、第二天又跌回来（超过涨跌幅限制）：拆分日期标错导致的尖刺，删掉那一天。
       只在给了 max_daily_move（交易所涨跌幅限制）时检查。
    """
    price = raw["adjclose"].astype(float)
    vol = raw["volume"] if "volume" in raw else None
    if vol is not None and (vol > 0).any():
        price = price.where(vol > 0)
    price = price.loc[price.first_valid_index():].ffill()
    if not max_daily_move:
        return price
    while True:
        ret = price.pct_change()
        nxt = ret.shift(-1)
        spike = (ret.abs() > max_daily_move) & (nxt.abs() > max_daily_move) & (np.sign(ret) != np.sign(nxt))
        if not spike.any():
            break
        price = price.mask(spike).ffill()
    bad = price.pct_change().abs() > max_daily_move
    if bad.any():
        warnings.warn(f"{name}: {int(bad.sum())} 天涨跌幅超过 {max_daily_move:.0%}，"
                      f"可能是数据错误：{[d.date().isoformat() for d in price.index[bad]][:5]}")
    return price


def load_prices(tickers, max_daily_move=None, cache_dir=DEFAULT_CACHE, refresh=False) -> pd.DataFrame:
    """多个资产的清洗后复权价格，按日期对齐；资产上市前为 NaN，上市后缺失的日子沿用前值。"""
    cols = {t: clean_prices(load_raw(t, cache_dir, refresh), max_daily_move, t) for t in tickers}
    return pd.DataFrame(cols).ffill()


def load_cash_rate(index: pd.DatetimeIndex, ticker: str | None = None, constant: float = 0.02,
                   cache_dir=DEFAULT_CACHE, refresh=False) -> pd.Series:
    """年化现金利率（小数），对齐到 index。ticker 为 Yahoo 的收益率指数（如 ^IRX，单位为百分比）。"""
    if ticker is None:
        return pd.Series(constant, index=index, name="cash_rate")
    rate = load_raw(ticker, cache_dir, refresh)["close"] / 100
    rate = rate.reindex(rate.index.union(index)).ffill().reindex(index)
    return rate.bfill().rename("cash_rate")
