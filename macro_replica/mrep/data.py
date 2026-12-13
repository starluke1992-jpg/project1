"""数据读取。

目录结构：
  data/
    universe.csv          symbol,asset_class,region[,sector][,tag][,cost_bps]
    prices/<symbol>.csv   date,close[,near,far,near_expiry,far_expiry]
    macro.csv             （可选）date,cn_pmi,cn_credit_impulse,...

close 必须是"比例复权"的连续合约价格（不能出现负数）。
near/far 为近月、次近月合约价格，near_expiry/far_expiry 为两者到期日，用于计算期限结构 carry。
"""
import os
import warnings
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

ASSET_CLASSES = {"equity", "bond", "commodity", "gold", "fx"}


@dataclass
class MarketData:
    universe: pd.DataFrame          # index=symbol
    prices: pd.DataFrame            # dates x symbols, 前向填充后的收盘价
    returns: pd.DataFrame           # dates x symbols, 简单日收益，缺失=0
    carry: pd.DataFrame             # dates x symbols, 年化 carry，缺失=NaN
    macro: Optional[pd.DataFrame]   # dates x macro cols（已按交易日对齐，未做发布滞后）
    active: pd.DataFrame            # dates x symbols, bool：当日是否有真实报价


def load_data(path: str, start: Optional[str] = None, end: Optional[str] = None) -> MarketData:
    uni = pd.read_csv(os.path.join(path, "universe.csv"), dtype=str).set_index("symbol")
    uni["asset_class"] = uni["asset_class"].str.lower().str.strip()
    bad = set(uni["asset_class"]) - ASSET_CLASSES
    if bad:
        raise ValueError(f"未知 asset_class: {bad}；只允许 {ASSET_CLASSES}")
    for col in ("region", "sector", "tag"):
        if col not in uni.columns:
            uni[col] = ""
        uni[col] = uni[col].fillna("").str.strip()
    if "cost_bps" in uni.columns:
        uni["cost_bps"] = pd.to_numeric(uni["cost_bps"], errors="coerce")
    else:
        uni["cost_bps"] = np.nan

    closes, carries = {}, {}
    for sym in uni.index:
        f = os.path.join(path, "prices", f"{sym}.csv")
        if not os.path.exists(f):
            raise FileNotFoundError(f"缺少价格文件: {f}")
        df = pd.read_csv(f, parse_dates=["date"]).sort_values("date").drop_duplicates("date")
        df = df.set_index("date")
        if start:
            df = df.loc[pd.Timestamp(start):]
        if end:
            df = df.loc[:pd.Timestamp(end)]
        if df["close"].notna().sum() == 0:
            warnings.warn(f"{sym} 在所选区间内没有价格数据，已跳过")
            continue
        if (df["close"] <= 0).any():
            raise ValueError(f"{sym} 存在非正价格，请使用比例复权的连续合约")
        closes[sym] = df["close"].astype(float)
        if {"near", "far", "near_expiry", "far_expiry"} <= set(df.columns):
            ne = pd.to_datetime(df["near_expiry"])
            fe = pd.to_datetime(df["far_expiry"])
            days = (fe - ne).dt.days.replace(0, np.nan)
            carries[sym] = np.log(df["near"].astype(float) / df["far"].astype(float)) * 365.0 / days

    if not closes:
        raise ValueError("所选区间内没有任何品种有价格数据")
    raw = pd.DataFrame(closes).sort_index()
    raw.index = pd.DatetimeIndex(raw.index)
    active = raw.notna()
    prices = raw.ffill()
    returns = (prices / prices.shift(1) - 1).where(active).fillna(0.0)   # 不用 pct_change：其填充行为在 pandas 2/3 间不同
    returns.iloc[0] = 0.0
    carry = pd.DataFrame(carries).reindex(index=raw.index, columns=raw.columns).ffill(limit=5)

    macro = None
    mf = os.path.join(path, "macro.csv")
    if os.path.exists(mf):
        m = pd.read_csv(mf, parse_dates=["date"]).set_index("date").sort_index()
        macro = m.reindex(m.index.union(raw.index)).ffill().reindex(raw.index)

    return MarketData(uni.loc[raw.columns], prices, returns, carry, macro, active)


def load_series(path: str, name: str, md: MarketData = None) -> Optional[pd.Series]:
    """读取一条基准收益序列：优先用 universe 里的同名品种，否则读 <path>/benchmarks/<name>.csv（date,close）。

    用于和外部指数（如红利低波全收益 H20269）做混合配置测试。返回日收益，日期对齐到行情日历。
    """
    if md is not None and name in md.returns.columns:
        return md.returns[name]
    f = os.path.join(path, "benchmarks", f"{name}.csv")
    if not os.path.exists(f):
        return None
    df = pd.read_csv(f, parse_dates=["date"]).sort_values("date").drop_duplicates("date").set_index("date")
    px = df["close"].astype(float)
    if md is not None:
        px = px.reindex(px.index.union(md.returns.index)).ffill().reindex(md.returns.index)
    return (px / px.shift(1) - 1).fillna(0.0).rename(name)
