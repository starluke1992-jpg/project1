"""行情下载、缓存与收益率面板。

数据源（都是公开接口，不需要账号）：
- Yahoo Finance（v8 chart 接口）：沪深300ETF、黄金ETF、三只商品ETF，用复权价
- 新浪期货（主力连续合约日线）：30年国债期货 TL0、10年国债期货 T0；
  折算期货手数（--capital）时另外取 IF0、AU0 的最新价
- V2 另外用 Yahoo Finance 的海外数据：SPY、INDA、TLT、IEF、DBC（复权价）、日经225指数，
  以及 13 周美国国债收益率（^IRX，美元现金利率）

下载结果按 date,close 缓存成 CSV，默认放在 data/cache/（已在 .gitignore 里排除，不随仓库分发）。
"""
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

UA = {"User-Agent": "Mozilla/5.0"}
DEFAULT_CACHE = Path(__file__).resolve().parents[1] / "data" / "cache"

# 名称 -> (数据源, 代码)
SOURCES = {
    "CN_EQ": ("yahoo", "510300.SS"),    # 沪深300ETF
    "GOLD": ("yahoo", "518880.SS"),     # 黄金ETF
    "COMM_NF": ("yahoo", "159980.SZ"),  # 有色ETF
    "COMM_EC": ("yahoo", "159981.SZ"),  # 能源化工ETF
    "COMM_SM": ("yahoo", "159985.SZ"),  # 豆粕ETF
    "TL": ("sina", "TL0"),              # 30年国债期货主力连续（2023-04-21 上市）
    "T": ("sina", "T0"),                # 10年国债期货主力连续
}
EXTRA = {"IF": ("sina", "IF0"), "AU": ("sina", "AU0")}  # 只在折算期货手数时用

# V2（全球）另外需要的数据
GLOBAL_SOURCES = {
    "US_EQ": ("yahoo", "SPY"),      # 标普500 ETF
    "JP_EQ": ("yahoo", "^N225"),    # 日经225指数（日元价格指数）
    "IN_EQ": ("yahoo", "INDA"),     # MSCI印度 ETF（美元计价）
    "US_30Y": ("yahoo", "TLT"),     # 20年以上美国国债 ETF
    "US_10Y": ("yahoo", "IEF"),     # 7-10年美国国债 ETF
    "GL_COMM": ("yahoo", "DBC"),    # 全球商品期货 ETF
    "USD_CASH": ("yahoo", "^IRX"),  # 13周美国国债收益率（%），当作美元现金利率
}
# 在美国上市、以美元计价的 ETF：超额收益 = 收益 − 美元现金收益
USD_ETFS = ("US_EQ", "IN_EQ", "US_30Y", "US_10Y", "GL_COMM")
# 收盘时间晚于 A股收盘（北京时间 15:00）的资产，用前一个交易日的收盘价（见 daily_excess_returns）
LATE_CLOSE = USD_ETFS

TRADING_DAYS = 244     # A股一年大约的交易日数，用来把年化现金利率摊到每天
US_TRADING_DAYS = 252  # 美股一年大约的交易日数


def yahoo_url(ticker: str) -> str:
    return (f"https://query2.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(ticker)}"
            "?range=10y&interval=1d&events=div%7Csplit")


def sina_url(symbol: str) -> str:
    return ("https://stock2.finance.sina.com.cn/futures/api/jsonp.php/"
            f"var%20_{symbol}=/InnerFuturesNewService.getDailyKLine?symbol={symbol}")


def _download(url: str, retries: int = 4, timeout: float = 40) -> bytes:
    last = None
    for k in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
                return r.read()
        except Exception as e:  # 网络抖动时退避重试
            last = e
            time.sleep(2 ** k)
    raise RuntimeError(f"下载失败：{url}（{last}）")


def parse_yahoo(raw: bytes) -> pd.Series:
    """解析 v8 chart 返回的 JSON：优先用复权收盘价（adjclose），日期换成交易所当地日期。

    有交易所时区名时按时区换算（含夏令时）。外汇、美元指数的日线时间戳是当地零点，
    只用固定时差的话，夏令时期间每根日线都会被记到前一天。
    """
    r, idx = _yahoo_result(raw)
    adj = r["indicators"].get("adjclose", [{}])[0].get("adjclose")
    px = adj if adj is not None else r["indicators"]["quote"][0]["close"]
    s = pd.Series(px, index=idx, dtype="float64")
    return s[~s.index.duplicated(keep="last")].dropna().sort_index()


def parse_yahoo_frame(raw: bytes) -> pd.DataFrame:
    """同 parse_yahoo，但同时返回收盘价 close 和复权收盘价 adjclose（没有复权价时等于 close）。

    两者之比的变化就是这段时间的分红（拆股不影响这个比值），用来算股息率。
    """
    r, idx = _yahoo_result(raw)
    close = r["indicators"]["quote"][0]["close"]
    adj = r["indicators"].get("adjclose", [{}])[0].get("adjclose")
    df = pd.DataFrame({"close": close, "adjclose": adj if adj is not None else close}, index=idx, dtype="float64")
    return df[~df.index.duplicated(keep="last")].dropna().sort_index()


def _yahoo_result(raw: bytes):
    """v8 chart 的 JSON → (result, 交易所当地日期)。"""
    r = json.loads(raw)["chart"]["result"][0]
    ts = r.get("timestamp")
    if not ts:
        raise ValueError("Yahoo 返回里没有行情数据")
    meta = r.get("meta", {})
    utc = pd.to_datetime(np.asarray(ts, dtype="int64"), unit="s", utc=True)
    if meta.get("exchangeTimezoneName"):
        idx = utc.tz_convert(meta["exchangeTimezoneName"]).tz_localize(None).normalize()
    else:
        idx = (utc + pd.Timedelta(seconds=meta.get("gmtoffset", 0))).tz_localize(None).normalize()
    return r, idx


def parse_sina(raw: bytes) -> pd.Series:
    """解析新浪期货日线的 JSONP（字段 d=日期，c=收盘）。"""
    txt = raw.decode("utf-8", errors="ignore")
    m = re.search(r"\((\[.*\])\)", txt, re.S)
    if not m:
        raise ValueError("新浪返回的格式无法识别")
    rows = json.loads(m.group(1))
    s = pd.Series([float(x["c"]) for x in rows], index=pd.to_datetime([x["d"] for x in rows]), dtype="float64")
    return s[~s.index.duplicated(keep="last")].sort_index()


def load_series(name: str, source: str, code: str, cache_dir=DEFAULT_CACHE, refresh: bool = False) -> pd.Series:
    """读缓存；没有缓存或 refresh=True 时重新下载。"""
    path = Path(cache_dir) / f"{name}.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0].rename(name)
    raw = _download(yahoo_url(code) if source == "yahoo" else sina_url(code))
    s = parse_yahoo(raw) if source == "yahoo" else parse_sina(raw)
    path.parent.mkdir(parents=True, exist_ok=True)
    s.rename("close").to_csv(path, index_label="date")
    return s.rename(name)


def load_prices(cache_dir=DEFAULT_CACHE, refresh: bool = False, sources=None) -> pd.DataFrame:
    sources = SOURCES if sources is None else sources
    cols = {name: load_series(name, src, code, cache_dir, refresh) for name, (src, code) in sources.items()}
    return pd.DataFrame(cols).sort_index()


def daily_excess_returns(px: pd.DataFrame, cash_rate: float = 0.016, tl_proxy_mult: float = 2.3,
                         foreign_lag: int = 1) -> pd.DataFrame:
    """日度超额收益（相对现金）。

    - ETF：日收益减去现金收益（cash_rate / 244）
    - 国债期货：期货收益本身就是超额收益，不再减现金
    - 30年国债期货上市（2023-04-21）之前没有数据，用 10年国债期货收益 × tl_proxy_mult 近似（久期之比）
    - 商品篮子：三只商品ETF超额收益的等权平均（某只还没上市时用其余几只）

    px 里有 V2 的海外数据（GLOBAL_SOURCES）时，再加上这几列：
    - 美国上市的 ETF（US_EQ、IN_EQ、US_30Y、US_10Y、GL_COMM）：日收益减去美元现金收益（^IRX / 252），
      相当于用美元融资持有（期货的收益也是这个口径）
    - 日经225（JP_EQ）：日元价格指数的收益直接当作超额收益（日元利率接近 0，不含约 2% 的股息，略偏保守）
    - 美国收盘在北京时间次日凌晨，A股周五收盘时只知道美国周四的收盘价。所以这几只 ETF 的日期
      往后挪 foreign_lag 个工作日（周四的收盘算到周五），周度收益就是“上周四 → 本周四”，
      和 A股收盘时能看到的信息一致。foreign_lag=0 时不挪
    """
    cash_d = cash_rate / TRADING_DAYS

    def ret(c):  # 在各自的交易日上算收益，避免节假日错位
        return px[c].dropna().pct_change().reindex(px.index)

    out = pd.DataFrame(index=px.index)
    out["CN_EQ"] = ret("CN_EQ") - cash_d
    out["GOLD"] = ret("GOLD") - cash_d
    out["CN_COMM"] = pd.concat([ret(c) - cash_d for c in ("COMM_NF", "COMM_EC", "COMM_SM")], axis=1).mean(axis=1)
    t, tl = ret("T"), ret("TL")
    out["CN_10Y"] = t
    out["CN_30Y"] = tl.where(tl.notna(), tl_proxy_mult * t)
    if "USD_CASH" not in px:
        return out

    usd = px["USD_CASH"].dropna() / 100 / US_TRADING_DAYS
    extra = {}
    for c in GLOBAL_SOURCES:
        if c == "USD_CASH" or c not in px:
            continue
        r = px[c].dropna().pct_change()
        if c in USD_ETFS:
            r = r - usd.reindex(r.index, method="ffill")
        if c in LATE_CLOSE and foreign_lag:
            r.index = r.index + pd.offsets.BDay(foreign_lag)
        extra[c] = r
    return out.join(pd.DataFrame(extra), how="outer")


def weekly_returns(daily: pd.DataFrame, drop_partial_last: bool = True) -> pd.DataFrame:
    """把日收益复利成周收益（周五为一周结束）。资产有数据之前的周记为缺失，而不是 0。"""
    w = (1 + daily.fillna(0)).resample("W-FRI").prod() - 1
    for c in daily.columns:
        first = daily[c].first_valid_index()
        w.loc[w.index < (first if first is not None else w.index[-1] + pd.Timedelta(days=1)), c] = np.nan
    if drop_partial_last and len(w) and daily.index.max() < w.index[-1]:
        w = w.iloc[:-1]  # 最后一周还没走完
    return w


def load_weekly(cache_dir=DEFAULT_CACHE, refresh: bool = False, cash_rate: float = 0.016,
                tl_proxy_mult: float = 2.3, strategy: str = "v1", foreign_lag: int = 1):
    """下载（或读缓存）→ 日度超额收益 → 周度超额收益。返回 (周收益, 价格)。

    strategy="v2" 时另外下载海外数据（GLOBAL_SOURCES）。
    """
    sources = SOURCES if strategy == "v1" else {**SOURCES, **GLOBAL_SOURCES}
    px = load_prices(cache_dir, refresh, sources)
    return weekly_returns(daily_excess_returns(px, cash_rate, tl_proxy_mult, foreign_lag)), px
