"""公开行情下载（带本地缓存）：Yahoo Finance 的 A 股/QDII ETF 日线，新浪财经的国内期货单个合约日线。

缓存放在 data/cache/replica/（.gitignore 里已排除 data/cache/，原始行情不进 git）。
云端环境需要放行 query1.finance.yahoo.com、stock2.finance.sina.com.cn。
"""
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE = ROOT / "data" / "cache" / "replica"
UA = {"User-Agent": "Mozilla/5.0 (research backtest)"}
YAHOO = "https://query1.finance.yahoo.com/v8/finance/chart/{sym}"
SINA = ("https://stock2.finance.sina.com.cn/futures/api/jsonp.php/var%20_x=/"
        "InnerFuturesNewService.getDailyKLine")


def _get(url, params, tries=4):
    import requests
    last = None
    for i in range(tries):
        try:
            r = requests.get(url, params=params, headers=UA, timeout=30)
            if r.status_code == 200:
                return r.text
            last = f"HTTP {r.status_code}"
        except requests.RequestException as e:
            last = str(e)
        time.sleep(1.5 * 2 ** i)
    raise RuntimeError(f"下载失败 {url} {params}: {last}")


def parse_yahoo(text: str) -> pd.DataFrame:
    r = json.loads(text)["chart"]["result"][0]
    if "timestamp" not in r:
        return pd.DataFrame(columns=["close", "adjclose", "volume"], index=pd.DatetimeIndex([], name="date"))
    tz = r["meta"].get("exchangeTimezoneName", "Asia/Shanghai")
    idx = pd.to_datetime(r["timestamp"], unit="s", utc=True).tz_convert(tz).tz_localize(None).normalize()
    q = r["indicators"]["quote"][0]
    adj = (r["indicators"].get("adjclose") or [{}])[0].get("adjclose") or q["close"]
    df = pd.DataFrame({"close": q["close"], "adjclose": adj, "volume": q.get("volume")},
                      index=pd.DatetimeIndex(idx, name="date")).apply(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=["close", "adjclose"])
    return df[~df.index.duplicated(keep="last")].sort_index()


def parse_sina(text: str) -> pd.DataFrame:
    m = re.search(r"\((\[.*\])\)", text, re.S)
    rows = json.loads(m.group(1)) if m else []
    if not rows or not isinstance(rows[0], dict):
        return pd.DataFrame(columns=["close", "oi", "volume"], index=pd.DatetimeIndex([], name="date"))
    df = pd.DataFrame(rows).rename(columns={"d": "date", "c": "close", "p": "oi", "v": "volume"})
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date")[["close", "oi", "volume"]].apply(pd.to_numeric, errors="coerce").sort_index()
    return df[~df.index.duplicated(keep="last")]


def _cached(path: Path, fetch, refresh: bool = False) -> pd.DataFrame:
    if path.exists() and not refresh:
        return pd.read_csv(path, parse_dates=["date"], index_col="date")
    df = fetch()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)
    return df


def yahoo_daily(sym: str, cache: Path = DEFAULT_CACHE, start: str = "2023-06-01",
                refresh: bool = False) -> pd.DataFrame:
    def fetch():
        p = dict(period1=int(pd.Timestamp(start).timestamp()), period2=int(time.time()), interval="1d",
                 events="div,split", includeAdjustedClose="true")
        return parse_yahoo(_get(YAHOO.format(sym=quote(sym)), p))
    return _cached(Path(cache) / f"yahoo_{re.sub(r'[^A-Za-z0-9]', '_', sym)}.csv", fetch, refresh)


def sina_contract(code: str, cache: Path = DEFAULT_CACHE, refresh: bool = False) -> pd.DataFrame:
    return _cached(Path(cache) / f"sina_{code}.csv", lambda: parse_sina(_get(SINA, {"symbol": code})), refresh)


def default_years(first: int = 23, today: pd.Timestamp = None) -> range:
    """合约年份（两位数）：从 first 年到明年。"""
    today = pd.Timestamp.today() if today is None else today
    return range(first, today.year % 100 + 2)


def contract_codes(product: str, years=None) -> list:
    years = default_years() if years is None else years
    return [f"{product}{y:02d}{m:02d}" for y in years for m in range(1, 13)]


def download_futures(product: str, cache: Path = DEFAULT_CACHE, years=None, workers: int = 6,
                     refresh: bool = False) -> dict:
    """返回 {合约代码: 日线}，只保留有数据的合约。

    refresh=True 时只重新下载还没到期的合约（到期月份不早于本月），已到期合约的缓存不会再变。
    """
    codes = contract_codes(product, years)
    now = int(pd.Timestamp.today().strftime("%y%m"))

    def one(c):
        time.sleep(0.1)
        return c, sina_contract(c, cache, refresh and contract_expiry_key(c) >= now)

    with ThreadPoolExecutor(workers) as ex:
        out = dict(ex.map(one, codes))
    return {c: df for c, df in out.items() if len(df)}


def contract_expiry_key(code: str) -> int:
    """合约代码里的年月（如 TL2603 → 2603），用来比较远近。"""
    return int(re.sub(r"\D", "", code)[-4:])

