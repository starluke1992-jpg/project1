"""作者 2.0 模型的近似：每周算满负荷权重，每天用负向趋势因子决定哪些资产空仓。

  满负荷权重（每周最后一个交易日）：大类等风险（A股、美股、国债、黄金、商品各一份风险），
    大类内按波动率倒数；用最近 cov_window 天的收益估计风险，组合按目标波动率放大，杠杆不超过 max_gross。
  负向趋势因子（每天）：趋势力度（对数价格回归斜率的 t 值）+ 波动放大 + 成交量/持仓量放大，
    低于阈值就清仓、持有现金；回到阈值以上再按满负荷权重加回。被清仓的权重不分给别的资产。
  默认参数是校准出来的（python -m replica calibrate）：分配方法和风险窗口按作者披露的满负荷权重挑，
    因子窗口和阈值按作者 8 月披露的进出日期挑、用 11 月披露的操作检验。国债的趋势窗口单独更长
    （作者说 3/30 之后债券没再触发、9–11 月一直拿着长债，15 天窗口会让国债频繁进出）。
  非调整日只处理因子开关变化的资产，其余资产保持原持仓（作者："每周正常的权重调整"）。
时间顺序和回测引擎一致：T 日收盘算信号，T+1 日收盘成交。
"""
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from allocation.backtest import run_backtest, week_ends

from .hrp import full_load_weights

TRADING_DAYS = 252


@dataclass
class ReplicaConfig:
    method: str = "class_rp"       # 满负荷权重的分配方法：hrp / herc / class_rp
    cov_window: int = 60           # 风险估计窗口（天）
    target_vol: float = 0.10       # 目标波动率（作者：实操 10%）
    max_gross: float = 4.0         # 杠杆上限（作者：不超过 4 倍）
    denoise: bool = True           # RMT 去噪
    exclude: tuple = ("cgb10",)    # 不参与配置的资产（2.0 的披露里只出现 30 年国债）
    gate: bool = True              # 是否使用负向趋势因子
    trend_window: int = 15         # 趋势力度窗口（校准结果；方案 A 的过滤器用 60）
    class_windows: tuple = (("bond", 60),)   # 个别大类单独的趋势窗口（校准结果：国债 60 天）
    threshold: float = 0.0         # 因子低于这个值就清仓（校准结果；方案 A 用 −1）
    vol_short: int = 20
    vol_long: int = 120
    vol_mult: float = 1.2          # 短期波动 / 长期波动超过这个倍数且趋势向下，扣 1 分
    act_mult: float = 1.2          # 短期量 / 长期量超过这个倍数且趋势向下，扣 0.5 分
    band_abs: float = 0.005        # 调整幅度小于净值 0.5% 不调

    def to_dict(self):
        return asdict(self)


def _rolling_tstat(logp: pd.Series, n: int) -> pd.Series:
    """对数价格在最近 n 天上的回归斜率 t 值（与 allocation.filters._slope_tstat 相同）。"""
    x = np.arange(n) - (n - 1) / 2
    sxx = float((x ** 2).sum())

    def tstat(y):
        beta = float(x @ (y - y.mean())) / sxx
        resid = y - y.mean() - beta * x
        se = np.sqrt((resid ** 2).sum() / (n - 2) / sxx)
        return beta / se if se > 0 else 0.0

    return logp.rolling(n).apply(tstat, raw=True)


def trend_score_history(price: pd.Series, activity: pd.Series = None, window: int = 60, vol_short: int = 20,
                        vol_long: int = 120, vol_mult: float = 1.2, act_mult: float = 1.2) -> pd.Series:
    """每天的负向趋势因子得分（只用当天及以前的数据），口径同 allocation.filters.negative_trend_score。"""
    p = price.dropna()
    p = p[p > 0]
    out = pd.Series(np.nan, index=price.index)
    if len(p) < max(window, vol_long + 1):
        return out
    logp = np.log(p)
    score = _rolling_tstat(logp, window)
    r = logp.diff()
    ratio = r.rolling(vol_short).std() / r.rolling(vol_long).std().clip(lower=1e-12)
    down = score < 0
    score = score - ((ratio > vol_mult) & down).astype(float)
    if activity is not None:
        v = activity.reindex(p.index)
        long_mean = v.rolling(vol_long).mean()
        act_ratio = v.rolling(vol_short).mean() / long_mean
        score = score - (((act_ratio > act_mult) & (long_mean > 0)) & down).astype(float) * 0.5
    ok = np.arange(len(p)) >= max(window, vol_long + 1) - 1
    score[~ok] = np.nan
    out.loc[p.index] = score
    return out


def asset_windows(assets, cfg: ReplicaConfig, classes: dict = None) -> dict:
    """每个资产的趋势窗口：class_windows 里列出的大类用自己的窗口，其余用 trend_window。"""
    by_class = dict(cfg.class_windows)
    return {a: by_class.get((classes or {}).get(a), cfg.trend_window) for a in assets}


def score_history(prices: pd.DataFrame, activity: pd.DataFrame, cfg: ReplicaConfig,
                  classes: dict = None) -> pd.DataFrame:
    """classes 为 None 时所有资产都用 trend_window。"""
    wins = asset_windows(prices.columns, cfg, classes)
    return pd.DataFrame({a: trend_score_history(prices[a], activity[a] if activity is not None else None,
                                                wins[a], cfg.vol_short, cfg.vol_long, cfg.vol_mult, cfg.act_mult)
                         for a in prices.columns})


def gate_from_scores(scores: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """1 = 可以持有，0 = 处于下跌趋势、清仓；得分算不出来（数据不够）时为 NaN。"""
    return (scores >= threshold).astype(float).where(scores.notna())


def held_from_gate(gate: pd.DataFrame, lag: int = 1) -> pd.DataFrame:
    """信号日 T 的开关，在 T+lag 日收盘成交，所以 T+lag 日收盘后的持仓状态 = T 日的开关。"""
    return gate.shift(lag)


def make_strategy(gate: pd.DataFrame, cfg: ReplicaConfig, classes: dict, reweight_dates) -> tuple:
    """返回 (目标权重函数, 记录字典)。记录里有每周的满负荷权重和事前波动。"""
    reweight = set(pd.DatetimeIndex(reweight_dates))
    log = {"full": {}, "vol": {}}
    state = {"full": None, "vol": np.nan, "gate": None}

    def fn(ctx):
        d = ctx.date
        assets = [a for a in ctx.excess.columns if a not in cfg.exclude]
        if d in reweight or state["full"] is None:
            full, vol = full_load_weights(ctx.excess[assets].iloc[-cfg.cov_window:], cfg.target_vol, cfg.max_gross,
                                          min_history=int(cfg.cov_window * 0.8), denoise=cfg.denoise,
                                          method=cfg.method, classes=classes)
            if cfg.gate:
                g_today = gate.loc[d].reindex(full.index) if d in gate.index else pd.Series(np.nan, index=full.index)
                full = full[g_today.notna()]                     # 因子算不出来的资产（数据不够）不参与
            state.update(full=full, vol=vol)
            log["full"][d], log["vol"][d] = full, vol
            g = gate.loc[d].reindex(full.index).fillna(0.0) if cfg.gate else pd.Series(1.0, index=full.index)
            state["gate"] = g
            return full * g, vol
        full = state["full"]
        g = gate.loc[d].reindex(full.index).fillna(0.0) if cfg.gate else pd.Series(1.0, index=full.index)
        changed = g != state["gate"]
        state["gate"] = g
        tgt = pd.Series(np.nan, index=full.index)                # NaN：保持原持仓
        tgt[changed] = (full * g)[changed]
        return tgt, state["vol"]

    return fn, log


def run_replica(panel, cfg: ReplicaConfig = ReplicaConfig(), start: str = None, name: str = "作者 2.0 近似"):
    """返回 (回测结果, 每日开关, 每周满负荷权重 DataFrame, 每日因子得分)。"""
    scores = score_history(panel.prices(), panel.activity, cfg, panel.classes)
    gate = gate_from_scores(scores, cfg.threshold)
    excess, cash = panel.excess, panel.cash
    if start:
        first = excess.index[excess.index >= pd.Timestamp(start)][0]
        dates = excess.index[excess.index >= first]
    else:
        dates = excess.index
    fn, log = make_strategy(gate, cfg, panel.classes, week_ends(excess.index))
    from .universe import costs_bps
    res = run_backtest(excess, cash, fn, dates, name=name, cost_bps=pd.Series(costs_bps()),
                       band_abs=cfg.band_abs, funded=False, roll_flags=panel.rolls, keep_nan=True,
                       params=cfg.to_dict())
    full = pd.DataFrame(log["full"]).T.reindex(columns=panel.assets)
    return res, gate, full, scores
