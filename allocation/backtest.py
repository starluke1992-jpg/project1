"""配置回测：股票、债券、黄金、趋势系统四部分，按固定权重或风险平价定期再平衡。

- 调仓日（默认每月最后一个交易日）收盘时调回目标权重，其余日子各部分随涨跌漂移。
- 风险平价：用调仓日（含当天）之前 lookback 个交易日的日收益估计协方差，
  求等风险贡献权重（每部分对组合波动的贡献相同），不加杠杆。
- 调仓成本 = cost × 换手，换手 = Σ|目标权重 − 调仓前权重|。
- 趋势部分：趋势系统用 1 倍名义本金做多/做空沪深300，按指数涨跌计盈亏；
  有 cash 列时，这部分资金另外拿现金收益（期货只占保证金，其余资金可以放货币基金）。
"""
import numpy as np
import pandas as pd

from trend_signals import Params, generate_signals

SLEEVES = ["stock", "bond", "gold", "trend"]
NAMES = {"stock": "股票", "bond": "债券", "gold": "黄金", "trend": "趋势"}
DEFAULT_WEIGHTS = {"stock": 0.4, "bond": 0.4, "gold": 0.1, "trend": 0.1}
DAYS_PER_YEAR = 243  # A 股每年约 243 个交易日


def trend_returns(ohlc: pd.DataFrame, params: Params = Params(), cost: float = 0.0002) -> pd.Series:
    """趋势系统的日收益，不含资金的现金收益。

    第 t 天收盘出信号、按收盘价成交（与 strategy.trades 一致），所以第 t 天的涨跌算在第 t−1 天收盘后的持仓上。
    cost 是每单位仓位变化的成本：开仓、平仓各 1 单位，反手 2 单位。
    """
    pos = generate_signals(ohlc, params)["position"]
    ret = ohlc["close"].pct_change().fillna(0)
    return pos.shift(fill_value=0) * ret - cost * pos.diff().abs().fillna(0)


def sleeve_returns(assets: pd.DataFrame, params: Params = Params(), trend_cost: float = 0.0002,
                   trend_ohlc: pd.DataFrame | None = None) -> pd.DataFrame:
    """四个部分的日收益，从四部分都有数据的那天开始。

    trend_ohlc：趋势系统改在这份行情上交易（如行情软件导出的前复权 IF 主力连续），默认用 assets 里的沪深300 OHLC。
    cash 列开始之前的日子不计现金收益，不让它推迟回测起点。
    """
    ohlc = (assets if trend_ohlc is None else trend_ohlc)[["open", "high", "low", "close"]]
    out = assets[["stock", "bond", "gold"]].pct_change()
    out["trend"] = trend_returns(ohlc.dropna(), params, trend_cost)
    if "cash" in assets:
        out["trend"] += assets["cash"].pct_change().fillna(0)
    return out.dropna()


def erc_weights(cov) -> np.ndarray:
    """等风险贡献权重：每部分的风险贡献 w_i·(Σw)_i 相同，权重为正、和为 1。

    用循环坐标下降（Griveau-Billion, Richard & Roncalli 2013）：
    min ½x'Σx − Σ ln(x_i)/n 的解满足 x_i·(Σx)_i = 1/n，归一化后就是等风险贡献权重。
    """
    cov = np.asarray(cov, dtype=float)
    n = len(cov)
    x = 1 / np.sqrt(np.diag(cov))
    for _ in range(10_000):
        prev = x.copy()
        for i in range(n):
            s = cov[i] @ x - cov[i, i] * x[i]
            x[i] = (np.sqrt(s * s + 4 * cov[i, i] / n) - s) / (2 * cov[i, i])
        if np.abs(x - prev).max() <= 1e-10 * x.max():
            break
    return x / x.sum()


def fixed(weights: dict):
    """固定权重，自动归一化。"""
    w = pd.Series(weights, dtype=float)
    w = w / w.sum()
    return lambda hist: w


def risk_parity(lookback: int = 250, min_vol: float = 0.005):
    """风险平价：用最近 lookback 个交易日的协方差求等风险贡献权重；数据不够 lookback 天时不建仓。

    min_vol 是年化波动率下限：某部分（比如长时间空仓的趋势系统）波动接近 0 时，权重不会无限放大。
    """
    floor = min_vol ** 2 / DAYS_PER_YEAR

    def target(hist: pd.DataFrame):
        if len(hist) < lookback:
            return None
        cov = hist.iloc[-lookback:].cov().to_numpy(copy=True)
        np.fill_diagonal(cov, np.maximum(np.diag(cov), floor))
        return pd.Series(erc_weights(cov), index=hist.columns)

    return target


def rebalance_dates(index: pd.DatetimeIndex, freq: str = "M") -> pd.DatetimeIndex:
    """每个周期（M 月、Q 季、Y 年）的最后一个交易日。

    数据的最后一天不算：看不出它是不是周期的最后一天，算进去的话截断数据会改变当天的净值。
    """
    s = pd.Series(index, index=index)
    dates = pd.DatetimeIndex(s.groupby(index.to_period(freq)).max())
    return dates[dates != index[-1]]


def backtest(rets: pd.DataFrame, target, rebalance: str = "M", cost: float = 0.0005, start=None) -> pd.DataFrame:
    """返回每天收盘后的净值 nav、各部分权重和当天的换手 turnover。

    target(hist) 给出目标权重，hist 是截至调仓日（含当天）的日收益，返回 None 表示还不建仓。
    净值从 start 之后第一次建仓那天开始，起点 1 再扣掉建仓成本。
    """
    reb = set(rebalance_dates(rets.index, rebalance))
    start = rets.index[0] if start is None else pd.Timestamp(start)
    r = rets.to_numpy()
    nav, w = np.nan, None
    rows = []
    for i, date in enumerate(rets.index):
        if w is not None:
            w = w * (1 + r[i])
            nav *= w.sum()
            w = w / w.sum()
        turnover = 0.0
        if date in reb and date >= start:
            tw = target(rets.iloc[: i + 1])
            if tw is not None:
                tw = tw.reindex(rets.columns, fill_value=0).to_numpy()
                if abs(tw.sum() - 1) > 1e-9:
                    raise ValueError(f"目标权重之和应为 1，实际 {tw.sum():.4f}（权重的名字要和收益的列名一致）")
                turnover = float(np.abs(tw - (0 if w is None else w)).sum())
                nav = (1.0 if w is None else nav) * (1 - cost * turnover)
                w = tw
        rows.append((nav, *(np.full(len(rets.columns), np.nan) if w is None else w), turnover))
    out = pd.DataFrame(rows, index=rets.index, columns=["nav", *rets.columns, "turnover"])
    return out.dropna(subset=["nav"])


def run(rets: pd.DataFrame, weights: dict | None = None, lookback: int = 250, rebalance: str = "M",
        cost: float = 0.0005, start=None):
    """跑全部组合，返回 (净值表, 风险平价每天的权重)。

    净值表的列：四个部分各自买入持有，加上股债60/40、固定权重、风险平价三个组合。
    全部从风险平价第一次建仓那天开始，起点为 1（不计建仓成本），这样各列可以直接比较。
    """
    rp = backtest(rets, risk_parity(lookback), rebalance, cost, start)
    t0 = rp.index[0]
    combos = {
        "股债60/40": backtest(rets[["stock", "bond"]], fixed({"stock": 0.6, "bond": 0.4}), rebalance, cost, t0),
        "固定权重": backtest(rets, fixed(weights or DEFAULT_WEIGHTS), rebalance, cost, t0),
        "风险平价": rp,
    }
    navs = (1 + rets.loc[t0:]).cumprod().rename(columns=NAMES)
    navs = navs / navs.iloc[0]
    for name, bt in combos.items():
        navs[name] = bt["nav"] / bt["nav"].iloc[0]
    return navs, rp[rets.columns.tolist()]


def metrics(navs: pd.DataFrame) -> pd.DataFrame:
    """年化收益、年化波动、最大回撤、收益回撤比（年化收益 / |最大回撤|）。"""
    years = (navs.index[-1] - navs.index[0]).days / 365.25
    rets = navs.pct_change().iloc[1:]
    cagr = (navs.iloc[-1] / navs.iloc[0]) ** (1 / years) - 1
    mdd = (navs / navs.cummax() - 1).min()
    return pd.DataFrame({
        "年化收益": cagr,
        "年化波动": rets.std() * np.sqrt(len(rets) / years),
        "最大回撤": mdd,
        "收益回撤比": cagr / -mdd,
    })


def declines(price: pd.Series, threshold: float = 0.2, rebound: float = 0.2) -> pd.DataFrame:
    """大幅下跌段：从前高跌超过 threshold 算一段下跌，低点之后反弹超过 rebound 这段才结束，然后重新找前高。

    返回每段的前高日 peak、低点日 trough、跌幅 depth，以及是否已经结束 ended（最后一段可能还在下跌中）。
    """
    p = price.to_numpy()
    rows, peak, trough = [], 0, None
    for i in range(1, len(p)):
        if trough is None:
            if p[i] > p[peak]:
                peak = i
            elif p[i] <= p[peak] * (1 - threshold):
                trough = i
        elif p[i] < p[trough]:
            trough = i
        elif p[i] >= p[trough] * (1 + rebound):
            rows.append((peak, trough, True))
            peak, trough = i, None
    if trough is not None:
        rows.append((peak, trough, False))
    return pd.DataFrame({
        "peak": [price.index[a] for a, _, _ in rows],
        "trough": [price.index[b] for _, b, _ in rows],
        "depth": [p[b] / p[a] - 1 for a, b, _ in rows],
        "ended": [e for _, _, e in rows],
    })


def during(navs: pd.DataFrame, episodes: pd.DataFrame) -> pd.DataFrame:
    """每段下跌（前高收盘 → 低点收盘）期间各列的收益，行名是“前高日 → 低点日”。"""
    out = {}
    for e in episodes.itertuples():
        seg = navs.loc[e.peak:e.trough]
        out[f"{e.peak:%Y-%m-%d} → {e.trough:%Y-%m-%d}"] = seg.iloc[-1] / seg.iloc[0] - 1
    return pd.DataFrame(list(out.values()), index=list(out), columns=navs.columns)


def yearly(navs: pd.DataFrame) -> pd.DataFrame:
    """逐年收益；第一年从回测起点算起（起点是那年最后一个交易日时略去），最后一年截至数据最后一天。"""
    end = navs.groupby(navs.index.year).last()
    base = end.shift()
    base.iloc[0] = navs.iloc[0]
    out = (end / base - 1).rename_axis(None)
    return out.iloc[1:] if (navs.index.year == navs.index[0].year).sum() == 1 else out
