"""ALLW（SPDR Bridgewater All Weather ETF）的资产配置估计与业绩归因。

没有使用持仓数据，而是做收益风格分析（Sharpe 1992）：
  ALLW 日超额收益 = α + Σ β_i × 资产 i 的日超额收益 + 残差，  β_i ≥ 0
β_i 是 ALLW 对资产 i 的“有效名义敞口”。ALLW 用期货加杠杆，所以 Σβ 可以大于 1。
每个自然年单独回归一次，得到这一年的平均配置；再把收益按 β 拆到各类资产上（Carino 方法链接各日贡献，
各部分加起来正好等于全年复利收益）。

  python -m all_weather.allw              # 输出到 results/
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .data import DEFAULT_CACHE, clean_prices, load_cash_rate, load_raw

FUND = "ALLW"
# 代码: (名称, 大类)
FACTORS = {
    "SPY": ("美国股票", "股票"),
    "EFA": ("非美发达市场股票", "股票"),
    "EEM": ("新兴市场股票", "股票"),
    "TLT": ("20年+美债", "名义国债"),
    "IEF": ("7-10年美债", "名义国债"),
    "BNDX": ("非美债券（美元对冲）", "名义国债"),
    "TIP": ("美国通胀保值债", "通胀挂钩债"),
    "GLD": ("黄金", "黄金"),
    "DBC": ("商品", "商品"),
}
CLASSES = ["股票", "名义国债", "通胀挂钩债", "黄金", "商品"]
BONDS = "债券合计"   # 名义国债和通胀挂钩债高度相关，单独的拆分不稳定，合计稳定得多
RESIDUAL, CASH = "残差（选择/择时/费用/噪音）", "现金"


def nnls(X: np.ndarray, y: np.ndarray, tol: float = 1e-14, max_iter: int = 100_000) -> np.ndarray:
    """非负最小二乘 min ||y − Xb||²，b ≥ 0。在正规方程上做循环坐标下降（凸问题，收敛到全局最优）。"""
    G, h = X.T @ X, X.T @ y
    b = np.zeros(X.shape[1])
    for _ in range(max_iter):
        prev = b.copy()
        for j in range(len(b)):
            b[j] = max(0.0, b[j] + (h[j] - G[j] @ b) / G[j, j])
        if np.abs(b - prev).max() <= tol:
            break
    return b


def style_regression(y: pd.Series, X: pd.DataFrame) -> dict:
    """带截距的非负风格回归。返回 beta、日 alpha、R²、残差。"""
    xm, ym = X.mean(), y.mean()
    beta = pd.Series(nnls((X - xm).to_numpy(), (y - ym).to_numpy()), index=X.columns)
    alpha = float(ym - xm @ beta)
    resid = y - alpha - X @ beta
    return {"beta": beta, "alpha": alpha, "resid": resid, "r2": float(1 - resid.var() / y.var())}


def carino_link(parts: pd.DataFrame) -> pd.Series:
    """把各日的收益贡献（每行之和 = 当日总收益）链接成整段的贡献，合计等于整段复利收益。"""
    r = parts.sum(axis=1)
    total = float((1 + r).prod() - 1)
    k = np.where(np.abs(r) > 1e-12, np.log1p(r) / r, 1.0)
    big_k = np.log1p(total) / total if abs(total) > 1e-12 else 1.0
    return parts.mul(k / big_k, axis=0).sum()


def load_data(cache_dir=DEFAULT_CACHE, refresh=False):
    tickers = [FUND, *FACTORS]
    prices = pd.DataFrame({t: clean_prices(load_raw(t, cache_dir, refresh)) for t in tickers})
    prices = prices.loc[prices[FUND].first_valid_index():].ffill()
    cash_rate = load_cash_rate(prices.index, "^IRX", cache_dir=cache_dir, refresh=refresh)
    days = pd.Series(prices.index, index=prices.index).diff().dt.days
    cash = (cash_rate.shift(1) * days / 365).iloc[1:]
    rets = prices.pct_change().iloc[1:]
    return rets, cash


def analyze_period(rets: pd.DataFrame, cash: pd.Series, n_boot: int = 300, seed: int = 0) -> dict:
    """一段时间的配置估计 + 收益归因 + 风险归因。"""
    excess = rets.sub(cash, axis=0)
    y, X = excess[FUND], excess[list(FACTORS)]
    fit = style_regression(y, X)
    beta = fit["beta"]
    cls_of = {t: c for t, (_, c) in FACTORS.items()}

    # 收益归因：每天 总收益 = 现金 + Σβ·超额收益 + (α + 残差)
    parts = X.mul(beta, axis=1)
    parts[CASH] = cash
    parts[RESIDUAL] = fit["alpha"] + fit["resid"]
    linked = carino_link(parts)
    by_class = linked[list(FACTORS)].groupby(cls_of).sum().reindex(CLASSES)
    contrib = pd.concat([by_class, linked[[CASH, RESIDUAL]]])

    # 风险归因：各大类对拟合部分方差的贡献占比
    cov = X.cov().to_numpy()
    b = beta.to_numpy()
    rc = pd.Series(b * (cov @ b) / (b @ cov @ b), index=beta.index).groupby(cls_of).sum().reindex(CLASSES)

    # 自助法：按日重抽样，看各大类敞口的稳定性
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        bb = style_regression(y.iloc[idx], X.iloc[idx])["beta"]
        boots.append(_with_bond_total(bb.groupby(cls_of).sum().reindex(CLASSES).fillna(0.0)))
    boots = pd.DataFrame(boots)

    total = float((1 + rets[FUND]).prod() - 1)
    years = len(y) / 252
    return {
        "beta": beta,
        "exposure": _with_bond_total(beta.groupby(cls_of).sum().reindex(CLASSES)),
        "exposure_lo": boots.quantile(0.05),
        "exposure_hi": boots.quantile(0.95),
        "r2": fit["r2"],
        "alpha_ann": fit["alpha"] * 252,
        "tracking_error": float(fit["resid"].std() * np.sqrt(252)),
        "total_return": total,
        "vol": float(rets[FUND].std() * np.sqrt(252)),
        "contrib": contrib,
        "risk_share": rc,
        "days": len(y),
        "years": years,
        "start": rets.index[0],
        "end": rets.index[-1],
    }


def _with_bond_total(exposure: pd.Series) -> pd.Series:
    return pd.concat([exposure, pd.Series({BONDS: exposure["名义国债"] + exposure["通胀挂钩债"]})])


def rolling_exposures(rets: pd.DataFrame, cash: pd.Series, window: int = 126, step: int = 5) -> pd.DataFrame:
    excess = rets.sub(cash, axis=0)
    cls_of = {t: c for t, (_, c) in FACTORS.items()}
    rows = {}
    for end in range(window, len(excess) + 1, step):
        win = excess.iloc[end - window: end]
        beta = style_regression(win[FUND], win[list(FACTORS)])["beta"]
        rows[win.index[-1]] = beta.groupby(cls_of).sum().reindex(CLASSES)
    return pd.DataFrame(rows).T


def replica_returns(start) -> pd.DataFrame:
    """同期对照：本仓库的四象限全天候复刻（10% 目标波动）和股债 60/40。"""
    from .backtest import Config, run
    from .data import load_prices
    from .universe import US
    from .weights import AllWeather, FixedWeights

    prices = load_prices(US.tickers)
    cash = load_cash_rate(prices.index, US.cash_ticker)
    res = run(prices, cash, [AllWeather("本仓库全天候复刻（10%波动）", US.quadrant_map, 0.10, 3.0),
                             FixedWeights("股债60/40", US.benchmarks["股债60/40"])], Config())
    return pd.DataFrame({n: r.returns for n, r in res.items()}).loc[start:]


def main(argv=None):
    ap = argparse.ArgumentParser(description="ALLW 资产配置估计与业绩归因（收益风格分析）")
    ap.add_argument("--out", default="results")
    ap.add_argument("--cache-dir", default=str(DEFAULT_CACHE))
    ap.add_argument("--refresh", action="store_true", help="重新下载行情")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args(argv)

    from .report import to_markdown

    rets, cash = load_data(args.cache_dir, args.refresh)
    periods = {str(y): (rets.loc[str(y)], cash.loc[str(y)]) for y in sorted(set(rets.index.year))}
    periods["全期"] = (rets, cash)
    out = {k: analyze_period(r, c) for k, (r, c) in periods.items()}

    pct = lambda v: f"{v:+.1%}"  # noqa: E731
    print(f"ALLW {rets.index[0]:%Y-%m-%d} ~ {rets.index[-1]:%Y-%m-%d}，{len(rets)} 个交易日\n")

    alloc = pd.DataFrame({k: [f"{a['exposure'][c]:.0%}（{a['exposure_lo'][c]:.0%}~{a['exposure_hi'][c]:.0%}）"
                              for c in CLASSES + [BONDS]]
                          + [f"{a['exposure'][CLASSES].sum():.0%}", f"{a['r2']:.2f}"]
                          for k, a in out.items()}, index=CLASSES + [BONDS, "总名义敞口", "R²"])
    print("估计的有效名义敞口（括号内为 90% 自助法区间）：")
    print(to_markdown(alloc, "大类"))

    detail = pd.DataFrame({k: a["beta"].map(lambda v: f"{v:.0%}") for k, a in out.items()})
    detail.index = [f"{FACTORS[t][0]} {t}" for t in detail.index]
    print("\n按 ETF 细分：")
    print(to_markdown(detail, "资产"))

    contrib = pd.DataFrame({k: a["contrib"] for k, a in out.items()})
    contrib.loc["ALLW 总收益"] = [a["total_return"] for a in out.values()]
    print("\n收益归因（各部分之和 = 区间复利收益）：")
    print(to_markdown(contrib.map(pct), "来源"))

    risk = pd.DataFrame({k: a["risk_share"] for k, a in out.items()})
    print("\n风险归因（各大类对系统性波动的贡献占比）：")
    print(to_markdown(risk.map(lambda v: f"{v:.0%}"), "大类"))

    stats = pd.DataFrame({k: {"区间收益": pct(a["total_return"]), "年化波动": f"{a['vol']:.1%}",
                              "年化 α": pct(a["alpha_ann"]), "跟踪误差": f"{a['tracking_error']:.1%}"}
                          for k, a in out.items()})
    print("\n" + to_markdown(stats, ""))

    rep = replica_returns(rets.index[0]).reindex(rets.index).fillna(0.0)
    comp = pd.concat([rets[FUND].rename("ALLW"), rep], axis=1)
    yearly = comp.groupby(comp.index.year).apply(lambda d: (1 + d).prod() - 1)
    yearly.loc["全期"] = (1 + comp).prod() - 1
    print("\n同期对照：")
    print(to_markdown(yearly.map(pct), "年份"))
    print(f"ALLW 与本仓库复刻的日收益相关系数：{comp.corr().iloc[0, 1]:.2f}")

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    roll = rolling_exposures(rets, cash)
    pd.DataFrame({k: a["exposure"] for k, a in out.items()}).to_csv(outdir / "allw_exposure.csv")
    pd.DataFrame({k: pd.concat([a["exposure_lo"].add_suffix("_p5"), a["exposure_hi"].add_suffix("_p95")])
                  for k, a in out.items()}).to_csv(outdir / "allw_exposure_interval.csv")
    pd.DataFrame({k: a["beta"] for k, a in out.items()}).to_csv(outdir / "allw_beta.csv")
    contrib.to_csv(outdir / "allw_attribution.csv")
    risk.to_csv(outdir / "allw_risk_share.csv")
    roll.to_csv(outdir / "allw_rolling_exposure.csv")
    if not args.no_plot:
        from .plot import plot_allw

        plot_allw(comp, roll, contrib.drop(columns="全期").drop(index="ALLW 总收益"),
                  str(outdir / "allw.png"))
        print(f"\n图：{outdir / 'allw.png'}")
    print(f"数据：{outdir}/allw_*.csv")
    return out


if __name__ == "__main__":
    main()
