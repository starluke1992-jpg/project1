"""把下载的行情整理成回测面板：日超额收益、现金收益、"量"（成交量或持仓量）、换月标记。"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import sources
from .universe import CASH_RATE, POOL, classes

TRADING_DAYS = 252


@dataclass
class ReplicaPanel:
    excess: pd.DataFrame          # 各资产日超额收益（相对现金）
    cash: pd.Series               # 现金日收益
    activity: pd.DataFrame        # ETF 成交量 / 期货全部合约持仓量
    rolls: pd.DataFrame           # 期货换月日（True）
    classes: dict
    main_contract: pd.DataFrame = None
    notes: list = field(default_factory=list)

    @property
    def total(self) -> pd.DataFrame:
        return self.excess.add(self.cash, axis=0)

    @property
    def assets(self) -> list:
        return list(self.excess.columns)

    def prices(self) -> pd.DataFrame:
        """由总收益累计的价格指数，只用于趋势信号（比值不受起点影响）。"""
        t = self.total
        return (1 + t.fillna(0)).cumprod().where(t.notna().cummax())


def continuous_future(contracts: dict) -> pd.DataFrame:
    """按前一日持仓量选主力（只向更远月份换），算主力的日收益。

    第 t 天的收益 = 第 t−1 天收盘时选定的主力合约，从 t−1 到 t 的涨跌，所以换月不产生跳空。
    返回列：ret、oi_total（全部合约持仓量之和）、main（第 t 天用来算收益的合约）、roll（第 t 天换了主力）。
    """
    if not contracts:
        return pd.DataFrame(columns=["ret", "oi_total", "main", "roll"])
    codes = sorted(contracts, key=sources.contract_expiry_key)
    close = pd.DataFrame({c: contracts[c]["close"] for c in codes}).sort_index()
    close = close.where(close > 0)
    oi = pd.DataFrame({c: contracts[c]["oi"] for c in codes}).reindex(close.index)
    keys = np.array([sources.contract_expiry_key(c) for c in codes])
    C, O = close.to_numpy(dtype=float), oi.to_numpy(dtype=float)
    n = len(close)
    ret = np.full(n, np.nan)
    main = np.full(n, None, dtype=object)
    roll = np.zeros(n, dtype=bool)
    cur = -1
    for t in range(1, n):
        ok = ~np.isnan(C[t - 1]) & ~np.isnan(C[t]) & ~np.isnan(O[t - 1])
        if cur >= 0:
            ok &= keys >= keys[cur]
        if not ok.any():
            continue
        best = int(np.argmax(np.where(ok, O[t - 1], -np.inf)))
        roll[t] = cur >= 0 and best != cur
        cur = best
        ret[t] = C[t, cur] / C[t - 1, cur] - 1
        main[t] = codes[cur]
    return pd.DataFrame({"ret": ret, "oi_total": oi.sum(axis=1, min_count=1).to_numpy(), "main": main,
                         "roll": roll}, index=close.index)


def etf_series(df: pd.DataFrame) -> pd.DataFrame:
    """ETF：复权价的日收益，以及成交量。"""
    return pd.DataFrame({"ret": df["adjclose"].pct_change(), "volume": df["volume"]}, index=df.index)


def build_panel(raw: dict, start: str = "2024-01-01", cash_rate: float = CASH_RATE,
                min_assets: int = 6) -> ReplicaPanel:
    """raw：{资产: DataFrame}，期货是 continuous_future 的输出，ETF 是 etf_series 的输出。"""
    rets = pd.DataFrame({a: raw[a]["ret"] for a in raw})
    act = pd.DataFrame({a: raw[a]["oi_total"] if "oi_total" in raw[a] else raw[a]["volume"] for a in raw})
    rolls = pd.DataFrame({a: raw[a]["roll"] if "roll" in raw[a] else False for a in raw})
    mains = pd.DataFrame({a: raw[a]["main"] for a in raw if "main" in raw[a]})
    idx = rets.index[rets.notna().sum(axis=1) >= min(min_assets, rets.shape[1])]
    idx = idx[idx >= pd.Timestamp(start)]
    cash = pd.Series(cash_rate / TRADING_DAYS, index=idx)
    kinds = {a: POOL[a][3] if a in POOL else "future" for a in raw}
    rets = rets.reindex(idx)
    excess = pd.DataFrame({a: rets[a] - (cash if kinds[a] == "etf" else 0.0) for a in rets.columns})
    notes = [f"现金收益按年化 {cash_rate:.1%} 的常数近似", "ETF 用复权价；期货按前一日持仓量选主力，换月不产生跳空"]
    return ReplicaPanel(excess=excess, cash=cash, activity=act.reindex(idx),
                        rolls=rolls.reindex(idx).fillna(False).astype(bool),
                        classes={a: classes().get(a, "other") for a in rets.columns},
                        main_contract=mains.reindex(idx), notes=notes)


def load_raw(cache: Path = sources.DEFAULT_CACHE, years=None, refresh: bool = False) -> dict:
    """按资产池下载（已缓存的直接读；refresh=True 时更新 ETF 和还没到期的合约）并整理成 build_panel 的格式。"""
    raw = {}
    for a, (_, _, src, kind, _) in POOL.items():
        provider, sym = src.split(":", 1)
        if provider == "yahoo":
            raw[a] = etf_series(sources.yahoo_daily(sym, cache, refresh=refresh))
        else:
            raw[a] = continuous_future(sources.download_futures(sym, cache, years, refresh=refresh))
    return raw
