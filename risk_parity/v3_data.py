"""V3 的数据：全球股指 / 国债 / 外汇 / 商品（Yahoo Finance）+ 国内期货（新浪，按单个合约拼接）。

和 V1 / V2 一样，所有收益都按 A股周五收盘时能看到的信息对齐，再复利成周度超额收益。

- 美国上市的 ETF：复权价收益 − 美元现金收益（^IRX），相当于用美元融资持有
- 外国股指：价格指数的收益直接当超额收益（不含股息，也不减当地利率，近似股指期货的收益）
- 外汇：做多该货币、做空美元的即期汇率收益，不含利差
- A股 ETF：复权价收益 − 人民币现金收益
- 国内期货：新浪的主力连续合约没有复权，换月那天的价差会被当成收益。这里另外下载每个单合约，
  逐日找出主力连续对应的是哪个合约（收盘价和持仓量完全相同），收益都在同一个合约内部计算，
  换月不再产生跳空；同时用下一个合约的价格算期限结构（展期收益）。
  新浪只保留 2019 年前后以来到期的合约，所以国内期货的数据从 2019 年开始。
- 收盘时间晚于 A股收盘（北京时间 15:00）的市场，用前一个交易日的收盘价（同 V2）

下载结果缓存在 cache_dir/v3/ 下。第一次运行要下载约 60 个 Yahoo 序列和一千多个期货合约，需要十几分钟。
"""
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .data import DEFAULT_CACHE, TRADING_DAYS, US_TRADING_DAYS, _download, parse_yahoo, sina_url

# 名称 -> (Yahoo 代码, 资产类别, 收益口径)
#   usd：美国上市的 ETF，收益减美元现金；cny：A股 ETF，收益减人民币现金；px：外国指数的价格收益；
#   fx：报价是“每美元兑多少该货币”（JPY=X 这类），取倒数，即做多该货币；fxi：报价是“每单位该货币兑多少美元”
YAHOO = {
    "US_EQ": ("SPY", "股票", "usd"),
    "US_TECH": ("QQQ", "股票", "usd"),
    "US_SMALL": ("IWM", "股票", "usd"),
    "EU_EQ": ("^STOXX50E", "股票", "px"),
    "UK_EQ": ("^FTSE", "股票", "px"),
    "JP_EQ": ("^N225", "股票", "px"),
    "HK_EQ": ("^HSI", "股票", "px"),
    "KR_EQ": ("^KS11", "股票", "px"),
    "TW_EQ": ("^TWII", "股票", "px"),
    "AU_EQ": ("^AXJO", "股票", "px"),
    "IN_EQ": ("^NSEI", "股票", "px"),
    "CA_EQ": ("^GSPTSE", "股票", "px"),
    "CN_EQ": ("510300.SS", "股票", "cny"),
    "CN_EQ500": ("510500.SS", "股票", "cny"),
    "US_2Y": ("SHY", "债券", "usd"),
    "US_5Y": ("IEI", "债券", "usd"),
    "US_10Y": ("IEF", "债券", "usd"),
    "US_30Y": ("TLT", "债券", "usd"),
    "EUR": ("EURUSD=X", "外汇", "fxi"),
    "GBP": ("GBPUSD=X", "外汇", "fxi"),
    "AUD": ("AUDUSD=X", "外汇", "fxi"),
    "NZD": ("NZDUSD=X", "外汇", "fxi"),
    "JPY": ("JPY=X", "外汇", "fx"),
    "CAD": ("CAD=X", "外汇", "fx"),
    "CHF": ("CHF=X", "外汇", "fx"),
    "CNY": ("CNY=X", "外汇", "fx"),
    "WTI": ("USO", "商品", "usd"),
    "BRENT": ("BNO", "商品", "usd"),
    "NATGAS": ("UNG", "商品", "usd"),
    "GASOLINE": ("UGA", "商品", "usd"),
    "BASE_METALS": ("DBB", "商品", "usd"),
    "COPPER": ("CPER", "商品", "usd"),
    "SILVER": ("SLV", "商品", "usd"),
    "PLATINUM": ("PPLT", "商品", "usd"),
    "CORN": ("CORN", "商品", "usd"),
    "WHEAT": ("WEAT", "商品", "usd"),
    "SOYBEAN": ("SOYB", "商品", "usd"),
    "SUGAR": ("CANE", "商品", "usd"),
    "GL_COMM": ("DBC", "商品", "usd"),
    "GOLD": ("518880.SS", "黄金", "cny"),
    "GL_GOLD": ("GLD", "黄金", "usd"),
    "VIX_FUT": ("VIXY", "波动率", "usd"),
}
# 只用来算信号、不交易的序列
YAHOO_AUX = {
    "USD_CASH": "^IRX",     # 13周美国国债收益率（%）
    "UST_5Y_YLD": "^FVX",
    "UST_10Y_YLD": "^TNX",
    "UST_30Y_YLD": "^TYX",
    "VIX": "^VIX",
    "DXY": "DX-Y.NYB",
}
# 收盘时间早于 A股收盘的市场（日本、韩国、台湾、澳洲、A股本身），其余都用前一个交易日的收盘价
EARLY_CLOSE = {"JP_EQ", "KR_EQ", "TW_EQ", "AU_EQ", "CN_EQ", "CN_EQ500", "GOLD"}

ALL_MONTHS = tuple(range(1, 13))
# 国内期货：名称 -> (新浪代码前缀, 资产类别, 板块, 主力合约通常在哪些月份)
SINA_FUT = {
    "CN_2Y": ("TS", "债券", "国债", (3, 6, 9, 12)),
    "CN_5Y": ("TF", "债券", "国债", (3, 6, 9, 12)),
    "CN_10Y": ("T", "债券", "国债", (3, 6, 9, 12)),
    "CN_30Y": ("TL", "债券", "国债", (3, 6, 9, 12)),
    "CN_RB": ("RB", "商品", "黑色", (1, 5, 10)),
    "CN_I": ("I", "商品", "黑色", (1, 5, 9)),
    "CN_J": ("J", "商品", "黑色", (1, 5, 9)),
    "CN_FG": ("FG", "商品", "黑色", (1, 5, 9)),
    "CN_SA": ("SA", "商品", "黑色", (1, 5, 9)),
    "CN_CU": ("CU", "商品", "有色", ALL_MONTHS),
    "CN_AL": ("AL", "商品", "有色", ALL_MONTHS),
    "CN_ZN": ("ZN", "商品", "有色", ALL_MONTHS),
    "CN_NI": ("NI", "商品", "有色", ALL_MONTHS),
    "CN_AG": ("AG", "商品", "有色", (2, 4, 6, 8, 10, 12)),
    "CN_SC": ("SC", "商品", "能化", ALL_MONTHS),
    "CN_TA": ("TA", "商品", "能化", (1, 5, 9)),
    "CN_MA": ("MA", "商品", "能化", (1, 5, 9)),
    "CN_PP": ("PP", "商品", "能化", (1, 5, 9)),
    "CN_RU": ("RU", "商品", "能化", (1, 5, 9)),
    "CN_M": ("M", "商品", "农产品", (1, 5, 9)),
    "CN_Y": ("Y", "商品", "农产品", (1, 5, 9)),
    "CN_P": ("P", "商品", "农产品", (1, 5, 9)),
    "CN_CF": ("CF", "商品", "农产品", (1, 5, 9)),
    "CN_SR": ("SR", "商品", "农产品", (1, 5, 9)),
    "CN_C": ("C", "商品", "农产品", (1, 5, 9)),
}
FIRST_CONTRACT_YEAR = 2019   # 新浪不再提供更早到期的合约
SINA_WORKERS = 4             # 下载单个合约时的并发数
TL_LISTED = pd.Timestamp("2023-04-21")

LABELS_V3 = {
    "US_EQ": "标普500", "US_TECH": "纳指100", "US_SMALL": "罗素2000", "EU_EQ": "欧洲斯托克50", "UK_EQ": "富时100",
    "JP_EQ": "日经225", "HK_EQ": "恒生", "KR_EQ": "韩国综指", "TW_EQ": "台湾加权", "AU_EQ": "澳洲200",
    "IN_EQ": "印度Nifty50", "CA_EQ": "加拿大TSX", "CN_EQ": "沪深300", "CN_EQ500": "中证500",
    "US_2Y": "美债2年", "US_5Y": "美债5年", "US_10Y": "美债10年", "US_30Y": "美债长端",
    "CN_2Y": "国债2年", "CN_5Y": "国债5年", "CN_10Y": "国债10年", "CN_30Y": "国债30年",
    "EUR": "欧元", "GBP": "英镑", "AUD": "澳元", "NZD": "纽元", "JPY": "日元", "CAD": "加元", "CHF": "瑞郎",
    "CNY": "人民币",
    "WTI": "WTI原油", "BRENT": "布伦特原油", "NATGAS": "天然气", "GASOLINE": "汽油", "BASE_METALS": "基本金属",
    "COPPER": "COMEX铜", "SILVER": "COMEX白银", "PLATINUM": "铂金", "CORN": "玉米(美)", "WHEAT": "小麦(美)",
    "SOYBEAN": "大豆(美)", "SUGAR": "糖(美)", "GL_COMM": "全球商品(DBC)", "GOLD": "黄金(人民币)",
    "GL_GOLD": "黄金(美元)", "VIX_FUT": "VIX期货",
    "CN_RB": "螺纹钢", "CN_I": "铁矿石", "CN_J": "焦炭", "CN_FG": "玻璃", "CN_SA": "纯碱", "CN_CU": "沪铜",
    "CN_AL": "沪铝", "CN_ZN": "沪锌", "CN_NI": "沪镍", "CN_AG": "沪银", "CN_SC": "原油(上期)", "CN_TA": "PTA",
    "CN_MA": "甲醇", "CN_PP": "聚丙烯", "CN_RU": "橡胶", "CN_M": "豆粕", "CN_Y": "豆油", "CN_P": "棕榈油",
    "CN_CF": "棉花", "CN_SR": "白糖", "CN_C": "玉米",
}
CLASSES_V3 = {**{k: v[1] for k, v in YAHOO.items()}, **{k: v[1] for k, v in SINA_FUT.items()}}
SECTORS_CN = {k: v[2] for k, v in SINA_FUT.items()}


def yahoo_url_full(ticker: str) -> str:
    """Yahoo v8 chart 接口，取 2000 年以来的全部日线。"""
    return (f"https://query2.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(ticker)}"
            "?period1=946684800&period2=4102444800&interval=1d&events=div%7Csplit")


def _yahoo(name: str, ticker: str, cache: Path, refresh: bool) -> pd.Series:
    path = cache / "yahoo" / f"{name}.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0].rename(name)
    s = parse_yahoo(_download(yahoo_url_full(ticker)))
    path.parent.mkdir(parents=True, exist_ok=True)
    s.rename("close").to_csv(path, index_label="date")
    return s.rename(name)


def _parse_sina_frame(raw: bytes) -> pd.DataFrame:
    """新浪期货日线 → DataFrame(close, oi)，没有数据时返回空表。"""
    import json
    import re
    m = re.search(r"\((\[.*\])\)", raw.decode("utf-8", errors="ignore"), re.S)
    rows = json.loads(m.group(1)) if m else []
    if not rows:
        return pd.DataFrame(columns=["close", "oi"], index=pd.DatetimeIndex([], name="date"))
    df = pd.DataFrame({"close": [float(r["c"]) for r in rows], "oi": [float(r["p"]) for r in rows]},
                      index=pd.DatetimeIndex(pd.to_datetime([r["d"] for r in rows]), name="date"))
    return df[~df.index.duplicated(keep="last")].sort_index()


def _sina(symbol: str, cache: Path, refresh: bool) -> pd.DataFrame:
    path = cache / "sina" / f"{symbol}.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path, index_col=0, parse_dates=True)
    df = _parse_sina_frame(_download(sina_url(symbol)))
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index_label="date")
    time.sleep(0.05)
    return df


def _month_key(symbol: str, root: str) -> int:
    """合约代码 → 到期月份序号（年 × 12 + 月），如 RB2105 → 2021*12+5。"""
    yymm = symbol[len(root):]
    return (2000 + int(yymm[:2])) * 12 + int(yymm[2:])


def _contract_symbols(root: str, months, first_year: int, last_year: int) -> list:
    return [f"{root}{y % 100:02d}{m:02d}" for y in range(first_year, last_year + 1) for m in months]


def build_continuous(root: str, months, cache_dir=DEFAULT_CACHE, refresh: bool = False,
                     today: pd.Timestamp = None) -> pd.DataFrame:
    """用单个合约拼出复权的主力连续：返回逐日的 ret（同一合约内的收益）、carry（年化展期收益）、contract。

    - 主力合约：新浪主力连续（代码 + "0"）每天的收盘价和持仓量与某个单合约完全相同，据此逐日识别
    - ret：主力合约当天收盘 / 同一合约前一天收盘 − 1，换月当天也在新合约内部计算，没有跳空
    - carry：ln(主力价格 / 下一个合约价格) ÷ 两者到期相差的年数。远月更便宜（贴水结构）时为正，
      做多能赚到展期收益；远月更贵（升水结构）时为负
    """
    cache = Path(cache_dir) / "v3"
    today = pd.Timestamp.today().normalize() if today is None else today
    # refresh=True 时重新下载主力连续和还没到期的合约；已到期的合约不会再变，只下载一次
    main = _sina(f"{root}0", cache, refresh)
    contracts = {}

    def fetch_all(symbols):
        """并发下载（4 个线程，和逐个下载相比快 3~4 倍），已经下载过的跳过。"""
        def one(sym):
            expired = _month_key(sym, root) < today.year * 12 + today.month
            return sym, _sina(sym, cache, refresh and not expired)

        todo = [s for s in symbols if s not in contracts]
        with ThreadPoolExecutor(max_workers=SINA_WORKERS) as ex:
            for sym, df in ex.map(one, todo):
                if len(df):
                    contracts[sym] = df

    fetch_all(_contract_symbols(root, months, FIRST_CONTRACT_YEAR, today.year + 1))
    if not contracts:
        return pd.DataFrame(columns=["ret", "carry", "contract"])

    def match_all():
        closes = pd.DataFrame({s: d["close"] for s, d in contracts.items()})
        ois = pd.DataFrame({s: d["oi"] for s, d in contracts.items()})
        m = main.loc[main.index >= closes.index.min()]
        cl, oi = closes.reindex(m.index), ois.reindex(m.index)
        hit = cl.sub(m["close"], axis=0).abs().lt(1e-6) & oi.sub(m["oi"], axis=0).abs().lt(0.5)
        return hit.idxmax(axis=1).where(hit.any(axis=1)), closes

    found, closes = match_all()
    first = found.first_valid_index()
    # 开头几天的主力可能是新浪已经不提供的老合约，不算缺口
    missing = found.loc[first:][found.loc[first:].isna()].index if first is not None else []
    if len(missing):  # 主力落在不常见的月份时，补下载附近月份的合约再匹配一次
        years = sorted({d.year for d in missing} | {d.year + 1 for d in missing})
        fetch_all(_contract_symbols(root, ALL_MONTHS, max(FIRST_CONTRACT_YEAR, years[0]), years[-1]))
        found, closes = match_all()
    # 前面几天可能还对不上（主力还是新浪已经不提供的老合约），从第一次对上开始
    first = found.first_valid_index()
    if first is None:
        return pd.DataFrame(columns=["ret", "carry", "contract"])
    found = found.loc[first:].ffill()

    prev = closes.shift(1)
    rows = []
    keys = {s: _month_key(s, root) for s in closes.columns}
    for d, sym in found.items():
        c, p = closes.at[d, sym], prev.at[d, sym]
        ret = c / p - 1 if np.isfinite(c) and np.isfinite(p) and p > 0 else np.nan
        later = [s for s in closes.columns if keys[s] > keys[sym] and np.isfinite(closes.at[d, s])]
        carry = np.nan
        if later and np.isfinite(c):
            nxt = min(later, key=keys.get)
            carry = np.log(c / closes.at[d, nxt]) / ((keys[nxt] - keys[sym]) / 12)
        rows.append((d, ret, carry, sym))
    out = pd.DataFrame(rows, columns=["date", "ret", "carry", "contract"]).set_index("date")
    return out


def shift_bdays(r: pd.Series, n: int) -> pd.Series:
    """日收益的日期往后挪 n 个交易日。周末的特别交易日（比如印度预算日的周六）挪完会和周五撞在同一天，复利合并。"""
    r = r.copy()
    r.index = r.index + pd.offsets.BDay(n)
    return (1 + r).groupby(level=0).prod() - 1 if r.index.has_duplicates else r


def load_v3_daily(cache_dir=DEFAULT_CACHE, refresh: bool = False, cash_rate: float = 0.016,
                  tl_proxy_mult: float = 2.3, foreign_lag: int = 1, verbose: bool = False):
    """日度超额收益（所有资产）、国内期货的日度展期收益、辅助序列（收益率、VIX、美元指数）。"""
    cache = Path(cache_dir) / "v3"
    aux = pd.DataFrame({k: _yahoo(k, t, cache, refresh) for k, t in YAHOO_AUX.items()}).sort_index()
    usd = (aux["USD_CASH"].dropna() / 100 / US_TRADING_DAYS)
    cny = cash_rate / TRADING_DAYS

    rets, carry = {}, {}
    for name, (ticker, _cls, kind) in YAHOO.items():
        px = _yahoo(name, ticker, cache, refresh).dropna()
        px = px[px > 0]
        if kind == "fx":
            px = 1.0 / px
        r = px.pct_change().iloc[1:]
        r = r[r.abs() < 0.5]   # 去掉个别明显的坏数据
        if kind == "usd":
            r = r - usd.reindex(r.index, method="ffill").fillna(0)
        elif kind == "cny":
            r = r - cny
        rets[name] = r if name in EARLY_CLOSE or not foreign_lag else shift_bdays(r, foreign_lag)
    for name, (root, _cls, _sec, months) in SINA_FUT.items():
        if verbose:
            print(f"  国内期货 {root} ...", flush=True)
        df = build_continuous(root, months, cache_dir, refresh)
        rets[name] = df["ret"].dropna()
        carry[name] = df["carry"]
    daily = pd.DataFrame(rets).sort_index()
    # 30年国债期货上市之前，用 10年国债期货 × 倍数代替（同 V1 / V2）
    proxy = tl_proxy_mult * daily["CN_10Y"]
    daily["CN_30Y"] = daily["CN_30Y"].where(daily.index >= TL_LISTED, proxy)
    return daily, pd.DataFrame(carry).sort_index(), aux


def to_weekly(daily: pd.DataFrame) -> pd.DataFrame:
    """日度收益 → 周度收益（周五为一周结束）。资产开始有数据之前记为缺失。"""
    w = (1 + daily.fillna(0)).resample("W-FRI").prod() - 1
    for c in daily.columns:
        first = daily[c].first_valid_index()
        w.loc[w.index <= (first if first is not None else w.index[-1]), c] = np.nan
    return w


def load_v3_weekly(cache_dir=DEFAULT_CACHE, refresh: bool = False, cash_rate: float = 0.016,
                   tl_proxy_mult: float = 2.3, foreign_lag: int = 1, verbose: bool = False):
    """返回 (周度超额收益, 周度信号用数据)。信号用数据是一个 dict：

    - carry：国内期货每周最后一个交易日的年化展期收益
    - yields：美国国债收益率（%，周末值）
    - vix：VIX 指数（周末值）
    - dxy_ret：美元指数的周收益
    """
    daily, carry, aux = load_v3_daily(cache_dir, refresh, cash_rate, tl_proxy_mult, foreign_lag, verbose)
    weekly = to_weekly(daily)
    if len(weekly) and daily.index.max() < weekly.index[-1]:
        weekly = weekly.iloc[:-1]  # 最后一周还没走完
    aux_l = aux.copy()
    aux_l.index = aux_l.index + pd.offsets.BDay(foreign_lag)   # 都是美国收盘后的数据
    aux_l = aux_l[~aux_l.index.duplicated(keep="last")]
    lastw = lambda df: df.resample("W-FRI").last().reindex(weekly.index)
    sig = {
        "carry": lastw(carry),
        "yields": lastw(aux_l[["USD_CASH", "UST_5Y_YLD", "UST_10Y_YLD", "UST_30Y_YLD"]].ffill()),
        "vix": lastw(aux_l["VIX"].ffill()),
        "dxy_ret": lastw(aux_l["DXY"].ffill()).pct_change(),
    }
    return weekly, sig
