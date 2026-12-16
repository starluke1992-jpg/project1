"""V3 的数据：全球股指 / 国债 / 外汇 / 商品（Yahoo Finance）+ 国内期货（新浪，按单个合约拼接）。

和 V1 / V2 一样，所有收益都按 A股周五收盘时能看到的信息对齐，再复利成周度超额收益。

- 美国上市的 ETF：复权价收益 − 美元现金收益（^IRX），相当于用美元融资持有
- 外国股指：价格指数的收益，加上股息率减当地短端利率，近似股指期货的收益（台湾没有政策利率、
  印度的 ETF 分红数据不全，这两个只用价格收益）
- 外汇：做多该货币、做空美元的即期汇率收益，加上两国短端利差，近似外汇远期 / 期货的收益
- 短端利率：各央行的政策利率（国际清算银行 BIS 汇总的日度数据；欧元区 2024 年 9 月以前是主要再融资利率，
  比实际的货币市场利率高 0.25 ~ 0.5 个百分点；港元是基本利率）。人民币用一周 Shibor 过去 60 个交易日的平均，
  2015 年 3 月起才有（一周 Shibor 从 2014-12 开始，要先攒够 60 天），之前人民币只算即期汇率
- 股息率：在美国上市的对应 ETF 过去 3 年的分红 ÷ 价格（复权价与收盘价之比的变化）
- carry_returns=False 恢复旧口径：外汇只算即期汇率，外国股指只算价格收益
- A股 ETF：复权价收益 − 人民币现金收益
- 国内期货：新浪的主力连续合约没有复权，换月那天的价差会被当成收益。这里另外下载每个单合约，
  逐日找出主力连续对应的是哪个合约（收盘价和持仓量完全相同），收益都在同一个合约内部计算，
  换月不再产生跳空；同时用下一个合约的价格算期限结构（展期收益）。
  新浪的这个接口只保留 2019 年前后以来到期的合约，所以默认国内期货的数据从 2019 年开始。
- history="2010"：把数据往前延长到 2009 年（见 README“从 2010 年开始”）
  - 国内商品期货：新浪另一个老接口还有 2009 ~ 2019 年到期的单合约（只有价格和成交量，没有持仓量），
    按收盘价和成交量逐日识别主力合约，同样在合约内部算收益，接在 2019 年以后的数据前面
  - 国债期货：2019 年以前的单合约哪里都下载不到。从各自上市日（5 年期 2013-09、10 年期 2015-03、
    2 年期 2018-08）起，用上证 5 年国债 ETF（511010）的超额收益 × (期货波动 ÷ ETF 波动) 代替，
    倍数用 2019 年 6 月以后两者都有数据的周收益算；30 年期仍是 10 年期 × 倍数
- 收盘时间晚于 A股收盘（北京时间 15:00）的市场，用前一个交易日的收盘价（同 V2）

下载结果缓存在 cache_dir/v3/ 下。第一次运行要下载约 60 个 Yahoo 序列和一千多个期货合约，需要十几分钟；
history="2010" 第一次还要再下载约两千八百个老合约（缓存在 cache_dir/v3/sina_old/，以后不再更新）。
"""
import io
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import cn_macro
from .data import DEFAULT_CACHE, TRADING_DAYS, US_TRADING_DAYS, _download, parse_yahoo, parse_yahoo_frame, sina_url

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

# 引擎 A 的 Carry（持有收益）用到的数据
# 各货币的短端利率：BIS 的央行政策利率（地区代码）；人民币另用一周 Shibor
BIS_AREAS = {"USD": "US", "EUR": "XM", "GBP": "GB", "JPY": "JP", "AUD": "AU", "NZD": "NZ", "CAD": "CA",
             "CHF": "CH", "KRW": "KR", "HKD": "HK"}
FX_CCY = {"EUR": "EUR", "GBP": "GBP", "AUD": "AUD", "NZD": "NZD", "JPY": "JPY", "CAD": "CAD", "CHF": "CHF",
          "CNY": "CNY"}   # 外汇资产 -> 做多的货币（做空美元）
# 股指 -> (算股息率的美国上市 ETF, 当地货币)。台湾（BIS 没有它的政策利率）、印度（ETF 分红数据不全）不在里面
EQ_CARRY = {"US_EQ": ("SPY", "USD"), "US_TECH": ("QQQ", "USD"), "US_SMALL": ("IWM", "USD"),
            "EU_EQ": ("FEZ", "EUR"), "UK_EQ": ("EWU", "GBP"), "JP_EQ": ("EWJ", "JPY"), "HK_EQ": ("EWH", "HKD"),
            "KR_EQ": ("EWY", "KRW"), "AU_EQ": ("EWA", "AUD"), "CA_EQ": ("EWC", "CAD")}
DIV_YEARS = 3        # 股息率取过去几年的平均（个别年份的特别分红会被摊薄）
SHIBOR_DAYS = 60     # 人民币利率：一周 Shibor 过去多少个交易日的平均（避开季末的跳动）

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

# history="2010" 用的数据
HISTORIES = ("2019", "2010")
OLD_FIRST_YEAR = 2009                      # 老接口的单合约从哪年到期的开始下载
HISTORY_FROM = pd.Timestamp("2009-01-01")  # 国内商品期货最早用到哪天
BOND_PROXY = ("CN_BOND_ETF", "511010.SS")  # 上证 5 年国债 ETF，2013-03 上市
BOND_LISTED = {"CN_5Y": pd.Timestamp("2013-09-06"), "CN_10Y": pd.Timestamp("2015-03-20"),
               "CN_2Y": pd.Timestamp("2018-08-17")}
BOND_SCALE_FROM = pd.Timestamp("2019-06-01")   # 期货和 ETF 的波动之比从哪天起算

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


def _yahoo_frame(name: str, ticker: str, cache: Path, refresh: bool) -> pd.DataFrame:
    """收盘价和复权收盘价（算股息率用），缓存在 cache/yahoo_tr/ 下。"""
    path = cache / "yahoo_tr" / f"{name}.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path, index_col=0, parse_dates=True)
    df = parse_yahoo_frame(_download(yahoo_url_full(ticker)))
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index_label="date")
    return df


def bis_url(areas) -> str:
    """BIS 的央行政策利率（WS_CBPOL，日度，只要数据列）。"""
    return ("https://stats.bis.org/api/v1/data/WS_CBPOL/D." + "+".join(areas)
            + "/all?format=csv&detail=dataonly&startPeriod=2000-01-01")


def parse_bis(raw: bytes) -> pd.DataFrame:
    """BIS 的 CSV（REF_AREA、TIME_PERIOD、OBS_VALUE，单位 %）→ 日期 × 地区代码的利率（小数）。"""
    df = pd.read_csv(io.BytesIO(raw), usecols=["REF_AREA", "TIME_PERIOD", "OBS_VALUE"])
    out = df.pivot_table(index="TIME_PERIOD", columns="REF_AREA", values="OBS_VALUE", aggfunc="last")
    out.index = pd.to_datetime(out.index)
    out.columns.name = None
    return out.sort_index() / 100


def _bis(cache: Path, refresh: bool) -> pd.DataFrame:
    path = cache / "bis" / "policy_rates.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path, index_col=0, parse_dates=True)
    df = parse_bis(_download(bis_url(BIS_AREAS.values())))
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index_label="date")
    return df


def short_rates(bis: pd.DataFrame, shibor: pd.Series = None, end=None) -> pd.DataFrame:
    """各货币的短端利率（小数），按自然日向后填充到 end。人民币用一周 Shibor（%）过去 SHIBOR_DAYS 个交易日的平均。"""
    out = pd.DataFrame({ccy: bis[a] for ccy, a in BIS_AREAS.items() if a in bis.columns})
    if shibor is not None and len(shibor):
        cny = (shibor.sort_index() / 100).rolling(SHIBOR_DAYS, min_periods=SHIBOR_DAYS).mean().rename("CNY")
        out = out.join(cny, how="outer")
    if out.empty:
        return out
    last = out.index.max() if end is None else max(out.index.max(), pd.Timestamp(end))
    return out.sort_index().reindex(pd.date_range(out.index.min(), last, freq="D").union(out.index)).ffill()


def dividend_yield(px: pd.DataFrame, years: int = DIV_YEARS) -> pd.Series:
    """过去 years 年的平均股息率（小数）：复权收盘价 ÷ 收盘价 的对数变化 ÷ 年数。不满 years 年时为缺失。"""
    lr = np.log(px["adjclose"] / px["close"]).dropna()
    past = lr.asof(lr.index - pd.DateOffset(years=years))
    return pd.Series((lr.values - past.values) / years, index=lr.index)


def carry_rates(rates: pd.DataFrame, divs: dict) -> pd.DataFrame:
    """引擎 A 外汇、股指的年化持有收益（小数，自然日）：外汇 = 该货币利率 − 美元利率；股指 = 股息率 − 当地利率。

    divs：ETF 代码 -> 股息率序列。缺数据的资产不在结果里，或在缺数据的日子是缺失值。
    """
    if rates.empty or "USD" not in rates:
        return pd.DataFrame(index=rates.index)
    out = {}
    for a, ccy in FX_CCY.items():
        if ccy in rates:
            out[a] = rates[ccy] - rates["USD"]
    for a, (etf, ccy) in EQ_CARRY.items():
        if etf in divs and ccy in rates:
            d = divs[etf].dropna()
            d = d.reindex(rates.index.union(d.index)).ffill().reindex(rates.index)
            out[a] = d - rates[ccy]
    return pd.DataFrame(out, index=rates.index)


def accrual(dates: pd.DatetimeIndex, rate: pd.Series) -> pd.Series:
    """每个区间 (dates[i-1], dates[i]] 的持有收益：区间开始时的年化值 × 天数 / 365；缺数据的区间为 0。"""
    rate = rate.dropna()
    if len(dates) < 2 or rate.empty:
        return pd.Series(0.0, index=dates[1:])
    start = rate.asof(dates[:-1]).values
    days = np.asarray((dates[1:] - dates[:-1]).days, dtype=float)
    return pd.Series(np.nan_to_num(start) * days / 365, index=dates[1:])


def _parse_sina_frame(raw: bytes, second: str = "oi") -> pd.DataFrame:
    """新浪期货日线 → DataFrame(close, oi)；second="volume" 时第二列换成成交量。没有数据时返回空表。"""
    import json
    import re
    m = re.search(r"\((\[.*\])\)", raw.decode("utf-8", errors="ignore"), re.S)
    rows = json.loads(m.group(1)) if m else []
    if not rows:
        return pd.DataFrame(columns=["close", second], index=pd.DatetimeIndex([], name="date"))
    field = {"oi": "p", "volume": "v"}[second]
    df = pd.DataFrame({"close": [float(r["c"]) for r in rows], second: [float(r[field]) for r in rows]},
                      index=pd.DatetimeIndex(pd.to_datetime([r["d"] for r in rows]), name="date"))
    return df[~df.index.duplicated(keep="last")].sort_index()


def sina_old_url(symbol: str) -> str:
    """新浪期货的老接口：还保留 2019 年以前到期的单合约。"""
    return ("https://stock2.finance.sina.com.cn/futures/api/json.php/"
            f"IndexService.getInnerFuturesDailyKLine?symbol={symbol}")


def _parse_sina_old(raw: bytes) -> pd.DataFrame:
    """老接口的日线（[[日期, 开, 高, 低, 收, 成交量], ...]，没有持仓量）→ DataFrame(close, volume)。
    收盘价缺失或为 0 时记为缺失；没有数据（返回 null）时是空表。"""
    import json
    text = raw.decode("utf-8", errors="ignore").strip()
    try:
        rows = json.loads(text) if text else []
    except ValueError:
        rows = []
    rows = [r for r in (rows or []) if isinstance(r, list) and len(r) >= 6 and r[0] and r[0] != "0000-00-00"]
    if not rows:
        return pd.DataFrame(columns=["close", "volume"], index=pd.DatetimeIndex([], name="date"))
    num = lambda x: float(x) if x not in (None, "") else np.nan
    df = pd.DataFrame({"close": [num(r[4]) for r in rows], "volume": [num(r[5]) for r in rows]},
                      index=pd.DatetimeIndex(pd.to_datetime([r[0] for r in rows]), name="date"))
    df["close"] = df["close"].where(df["close"] > 0)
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


def _sina_old(symbol: str, cache: Path, main: bool = False) -> pd.DataFrame:
    """history="2010" 用的老数据，缓存在 cache/sina_old/ 下，只下载一次（2019 年以前的历史不会再变）。
    main=True：主力连续（代码 + "0"）的收盘价和成交量；否则是老接口的单合约。"""
    path = cache / "sina_old" / f"{symbol}.csv"
    if path.exists():
        df = pd.read_csv(path, index_col=0, parse_dates=True)
    else:
        raw = _download(sina_url(symbol) if main else sina_old_url(symbol))
        df = _parse_sina_frame(raw, "volume") if main else _parse_sina_old(raw)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index_label="date")
        time.sleep(0.05)
    if len(df):
        df["close"] = df["close"].where(df["close"] > 0)
    return df


def _month_key(symbol: str, root: str) -> int:
    """合约代码 → 到期月份序号（年 × 12 + 月），如 RB2105 → 2021*12+5。"""
    yymm = symbol[len(root):]
    return (2000 + int(yymm[:2])) * 12 + int(yymm[2:])


def _contract_symbols(root: str, months, first_year: int, last_year: int) -> list:
    return [f"{root}{y % 100:02d}{m:02d}" for y in range(first_year, last_year + 1) for m in months]


EMPTY_CONTINUOUS = ("ret", "carry", "contract")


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

    def fetch(sym):
        expired = _month_key(sym, root) < today.year * 12 + today.month
        return _sina(sym, cache, refresh and not expired)

    return _stitch(root, months, main, fetch, "oi", FIRST_CONTRACT_YEAR, today.year + 1)


def build_continuous_old(root: str, months, cache_dir=DEFAULT_CACHE, first_year: int = OLD_FIRST_YEAR,
                         last_year: int = FIRST_CONTRACT_YEAR) -> pd.DataFrame:
    """2019 年以前的主力连续（history="2010" 用），返回的列和 build_continuous 相同。

    老接口的单合约没有持仓量，改用收盘价和成交量都和主力连续相同来识别主力合约；其余同 build_continuous。
    老接口个别合约在休市日也有零星记录（比如 2015 年春节假期里一天 4 手的成交），只保留主力连续有行情的日子。
    """
    cache = Path(cache_dir) / "v3"
    main = _sina_old(f"{root}0", cache, main=True)
    if not len(main):
        return pd.DataFrame(columns=list(EMPTY_CONTINUOUS))

    def fetch(sym):
        df = _sina_old(sym, cache)
        return df[df.index.isin(main.index)] if len(df) else df

    return _stitch(root, months, main, fetch, "volume", first_year, last_year)


def _stitch(root: str, months, main: pd.DataFrame, fetch, col: str, first_year: int, last_year: int) -> pd.DataFrame:
    """逐日找出主力连续对应的单合约（收盘价和 col 列都相同），在合约内部算收益、对下一个合约算展期收益。

    fetch(合约代码) 返回这个合约的 DataFrame(close, col)；先下载 months 里各月份的合约，
    有对不上的日子再补下载那几年所有月份的合约。
    """
    contracts = {}

    def fetch_all(symbols):
        """并发下载（4 个线程，和逐个下载相比快 3~4 倍），已经下载过的跳过。"""
        todo = [s for s in symbols if s not in contracts]
        with ThreadPoolExecutor(max_workers=SINA_WORKERS) as ex:
            for sym, df in zip(todo, ex.map(fetch, todo)):
                if len(df):
                    contracts[sym] = df

    fetch_all(_contract_symbols(root, months, first_year, last_year))
    if not contracts:
        return pd.DataFrame(columns=list(EMPTY_CONTINUOUS))

    def match_all():
        closes = pd.DataFrame({s: d["close"] for s, d in contracts.items()})
        other = pd.DataFrame({s: d[col] for s, d in contracts.items()})
        m = main.loc[(main.index >= closes.index.min()) & (main.index <= closes.index.max())]
        cl, ot = closes.reindex(m.index), other.reindex(m.index)
        hit = cl.sub(m["close"], axis=0).abs().lt(1e-6) & ot.sub(m[col], axis=0).abs().lt(0.5)
        return hit.idxmax(axis=1).where(hit.any(axis=1)), closes

    found, closes = match_all()
    first = found.first_valid_index()
    # 开头几天的主力可能是新浪已经不提供的老合约，不算缺口
    missing = found.loc[first:][found.loc[first:].isna()].index if first is not None else []
    if len(missing):  # 主力落在不常见的月份时，补下载附近月份的合约再匹配一次
        years = sorted({d.year for d in missing} | {d.year + 1 for d in missing})
        lo, hi = max(first_year, years[0]), min(last_year, years[-1])
        if lo <= hi:
            fetch_all(_contract_symbols(root, ALL_MONTHS, lo, hi))
            found, closes = match_all()
    # 前面几天可能还对不上（主力还是新浪已经不提供的老合约），从第一次对上开始
    first = found.first_valid_index()
    if first is None:
        return pd.DataFrame(columns=list(EMPTY_CONTINUOUS))
    found = found.loc[first:].ffill()
    closes = closes.reindex(closes.index.union(found.index))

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


def splice_before(new: pd.DataFrame, old: pd.DataFrame, since=HISTORY_FROM) -> pd.DataFrame:
    """把 old 里 new 有收益之前的部分（从 since 起，只取周一到周五）接在 new 前面。"""
    if not len(old) or not old["ret"].notna().any():
        return new
    first = new["ret"].first_valid_index() if len(new) else None
    old = old.loc[since:] if first is None else old.loc[since:first - pd.Timedelta(days=1)]
    old = old[old.index.dayofweek < 5]
    if not old["ret"].notna().any():
        return new
    return pd.concat([old, new.loc[first:] if first is not None else new.iloc[:0]]).sort_index()


def bond_proxy(daily: pd.DataFrame, etf_px: pd.Series, cash_rate: float = 0.016, listed: dict = None,
               scale_from=BOND_SCALE_FROM):
    """国债期货上市之后、单合约数据开始之前，用 5 年国债 ETF 的超额收益 × (期货波动 ÷ ETF 波动) 补上。

    倍数 = 两者都有数据（scale_from 以后）的周收益标准差之比；重合不到 52 周的资产不补。
    返回 (补好的日度收益, {资产: 倍数})。
    """
    listed = BOND_LISTED if listed is None else listed
    px = etf_px.dropna()
    px = px[px > 0]
    etf = px.pct_change().iloc[1:]
    etf = etf[etf.abs() < 0.5] - cash_rate / TRADING_DAYS
    weekly = lambda x: (1 + x.fillna(0)).resample("W-FRI").prod() - 1
    scales = {}
    for a, day in listed.items():
        real = daily[a].dropna() if a in daily else pd.Series(dtype=float)
        if not len(real) or not len(etf):
            continue
        both = pd.concat([weekly(etf).rename("etf"), weekly(real).rename("fut")], axis=1).dropna()
        both = both.loc[pd.Timestamp(scale_from):]
        if len(both) < 52:
            continue
        k = float(both["fut"].std() / both["etf"].std())
        fill = etf.loc[pd.Timestamp(day):real.index[0] - pd.Timedelta(days=1)] * k
        if not len(fill):
            continue
        daily = daily.reindex(daily.index.union(fill.index))
        daily.loc[fill.index, a] = fill
        scales[a] = k
    return daily, scales


def shift_bdays(r: pd.Series, n: int) -> pd.Series:
    """日收益的日期往后挪 n 个交易日。周末的特别交易日（比如印度预算日的周六）挪完会和周五撞在同一天，复利合并。"""
    r = r.copy()
    r.index = r.index + pd.offsets.BDay(n)
    return (1 + r).groupby(level=0).prod() - 1 if r.index.has_duplicates else r


def load_v3_daily(cache_dir=DEFAULT_CACHE, refresh: bool = False, cash_rate: float = 0.016,
                  tl_proxy_mult: float = 2.3, foreign_lag: int = 1, verbose: bool = False,
                  carry_returns: bool = True, macro_dir=None, history: str = "2019"):
    """日度超额收益（所有资产）、国内期货的日度展期收益、辅助序列（收益率、VIX、美元指数）、
    引擎 A 外汇和股指的年化持有收益（carry_rates 的结果；carry_returns=False 时为空表）。

    history="2010"：国内商品期货接上 2009 ~ 2019 年的老合约，国债期货从上市日起用国债 ETF 代替（见模块说明）。
    """
    if history not in HISTORIES:
        raise ValueError(f"history 只能是 {' 或 '.join(HISTORIES)}，收到 {history}")
    cache = Path(cache_dir) / "v3"
    aux = pd.DataFrame({k: _yahoo(k, t, cache, refresh) for k, t in YAHOO_AUX.items()}).sort_index()
    usd = (aux["USD_CASH"].dropna() / 100 / US_TRADING_DAYS)
    cny = cash_rate / TRADING_DAYS

    carry_a = pd.DataFrame()
    if carry_returns:
        shibor = cn_macro.load_raw(macro_dir or cn_macro.MACRO_DIR)["shibor"]
        rates = short_rates(_bis(cache, refresh), shibor, end=pd.Timestamp.today().normalize())
        divs = {etf: dividend_yield(_yahoo_frame(etf, etf, cache, refresh)) for etf, _ in EQ_CARRY.values()}
        carry_a = carry_rates(rates, divs)
    # 收益里要加上持有收益的：外汇（利差）和外国股指（股息率 − 当地利率）；美国 ETF 的复权收益已经含了
    accrue_on = {a: carry_a[a] for a in carry_a.columns if YAHOO[a][2] in ("fx", "fxi", "px")}

    rets, carry = {}, {}
    for name, (ticker, _cls, kind) in YAHOO.items():
        px = _yahoo(name, ticker, cache, refresh).dropna()
        px = px[px > 0]
        if kind == "fx":
            px = 1.0 / px
        r = px.pct_change().iloc[1:]
        if name in accrue_on:
            r = r + accrual(px.index, accrue_on[name])
        r = r[r.abs() < 0.5]   # 去掉个别明显的坏数据
        if kind == "usd":
            r = r - usd.reindex(r.index, method="ffill").fillna(0)
        elif kind == "cny":
            r = r - cny
        rets[name] = r if name in EARLY_CLOSE or not foreign_lag else shift_bdays(r, foreign_lag)
    for name, (root, cls, _sec, months) in SINA_FUT.items():
        if verbose:
            print(f"  国内期货 {root} ...", flush=True)
        df = build_continuous(root, months, cache_dir, refresh)
        if history == "2010" and cls == "商品":
            df = splice_before(df, build_continuous_old(root, months, cache_dir))
        rets[name] = df["ret"].dropna()
        carry[name] = df["carry"]
    daily = pd.DataFrame(rets).sort_index()
    if history == "2010":
        daily, _ = bond_proxy(daily, _yahoo(*BOND_PROXY, cache, refresh), cash_rate)
    # 30年国债期货上市之前，用 10年国债期货 × 倍数代替（同 V1 / V2）
    proxy = tl_proxy_mult * daily["CN_10Y"]
    daily["CN_30Y"] = daily["CN_30Y"].where(daily.index >= TL_LISTED, proxy)
    return daily, pd.DataFrame(carry).sort_index(), aux, carry_a


def to_weekly(daily: pd.DataFrame) -> pd.DataFrame:
    """日度收益 → 周度收益（周五为一周结束）。资产开始有数据之前记为缺失。"""
    w = (1 + daily.fillna(0)).resample("W-FRI").prod() - 1
    for c in daily.columns:
        first = daily[c].first_valid_index()
        w.loc[w.index <= (first if first is not None else w.index[-1]), c] = np.nan
    return w


def load_v3_weekly(cache_dir=DEFAULT_CACHE, refresh: bool = False, cash_rate: float = 0.016,
                   tl_proxy_mult: float = 2.3, foreign_lag: int = 1, verbose: bool = False,
                   carry_returns: bool = True, exec_delay: int = 0, macro_dir=None, history: str = "2019"):
    """返回 (周度超额收益, 周度信号用数据)。history="2010" 把国内期货往前延长（见 load_v3_daily）。信号用数据是一个 dict：

    - carry：国内期货每周最后一个交易日的年化展期收益
    - carry_a：引擎 A 外汇、股指的年化持有收益（利差、股息率 − 利率；carry_returns=False 时没有）
    - yields：美国国债收益率（%，周末值）
    - vix：VIX 指数（周末值）
    - dxy_ret：美元指数的周收益
    - daily：日度超额收益（和周度超额收益同一口径，海外资产已经晚一个交易日对齐）；引擎 C 算近期实际波动用
    - pnl：只在 exec_delay > 0 时有。信号在周五收盘算出，晚 exec_delay 个交易日才成交时，每周实际赚到的收益
      （日收益整体往前挪 exec_delay 天再按周复利）；run_v3 用它算盈亏，信号仍用周度超额收益
    """
    daily, carry, aux, carry_a = load_v3_daily(cache_dir, refresh, cash_rate, tl_proxy_mult, foreign_lag, verbose,
                                               carry_returns, macro_dir, history)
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
        "daily": daily.loc[:weekly.index[-1]] if len(weekly) else daily,
    }
    if len(carry_a.columns):
        ca = carry_a.copy()
        ca.index = ca.index + pd.offsets.BDay(foreign_lag)   # 利率、股息率按美国收盘后的数据对齐
        sig["carry_a"] = lastw(ca[~ca.index.duplicated(keep="last")].ffill())
    if exec_delay:
        sig["pnl"] = to_weekly(daily.shift(-int(exec_delay))).reindex(weekly.index)
    return weekly, sig
