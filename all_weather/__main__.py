"""命令行入口。

  python -m all_weather --market us          # 美股 ETF
  python -m all_weather --market cn          # A 股 ETF
  python -m all_weather --market all --out results
"""
import argparse
from pathlib import Path

import pandas as pd

from .backtest import Config, run
from .data import DEFAULT_CACHE, load_cash_rate, load_prices
from .report import format_summary, summary_table, to_markdown, yearly_returns
from .universe import MARKETS, QUADRANTS
from .weights import AllWeather, EqualWeight, FixedWeights, RiskParity


def build_strategies(market, target_vol: float, max_leverage: float) -> list:
    universe = tuple(a.ticker for a in market.assets)
    out = [FixedWeights(name, w) for name, w in market.benchmarks.items()]
    out += [
        EqualWeight("等权", universe),
        RiskParity("风险平价", universe),
        AllWeather("全天候", market.quadrant_map),
    ]
    if target_vol:
        out.append(AllWeather(f"全天候 {target_vol:.0%}波动", market.quadrant_map, target_vol, max_leverage))
    return out


def run_market(key: str, args) -> dict:
    market = MARKETS[key]
    prices = load_prices(market.tickers, market.max_daily_move, args.cache_dir, args.refresh)
    cash = load_cash_rate(prices.index, market.cash_ticker, args.cn_cash_rate, args.cache_dir, args.refresh)
    cfg = Config(lookback=args.lookback, rebalance=args.rebalance, cost_bps=args.cost_bps,
                 financing_spread=args.spread, start=args.start, end=args.end)
    results = run(prices, cash, build_strategies(market, args.target_vol, args.max_leverage), cfg)

    first = next(iter(results.values())).nav.index
    print(f"\n==== {market.name}  {first[0]:%Y-%m-%d} ~ {first[-1]:%Y-%m-%d} ====")
    if market.cash_ticker is None:
        print(f"（现金利率按固定 {args.cn_cash_rate:.1%} 计算）")
    summary = summary_table(results)
    print(to_markdown(format_summary(summary), "策略"))

    yearly = yearly_returns(results)
    print("\n年度收益：")
    print(to_markdown(yearly.map(lambda v: f"{v:.1%}"), "年份"))

    aw = results["全天候"]
    names = market.names
    latest = aw.weights.iloc[-1]
    print(f"\n全天候最新目标权重（{aw.weights.index[-1]:%Y-%m-%d}，满仓版）：")
    for t, v in latest[latest > 0].sort_values(ascending=False).items():
        quads = "、".join(next(a.quadrants for a in market.assets if a.ticker == t))
        print(f"  {names.get(t, t):<10s} {t:<10s} {v:6.1%}   {quads}")
    qr = aw.quadrant_risk.iloc[-1].reindex(QUADRANTS)
    print("  象限风险贡献：" + "  ".join(f"{q} {v:.0%}" for q, v in qr.items()))
    lev = [r for n, r in results.items() if n.startswith("全天候 ")]
    if lev:
        print(f"  {lev[0].name}：当前杠杆 {lev[0].leverage.iloc[-1]:.2f}x，平均 {lev[0].leverage.mean():.2f}x")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({n: r.nav for n, r in results.items()}).to_csv(out / f"{key}_nav.csv")
    summary.to_csv(out / f"{key}_summary.csv")
    yearly.to_csv(out / f"{key}_yearly.csv")
    aw.weights.rename(columns=names).to_csv(out / f"{key}_all_weather_weights.csv")
    if not args.no_plot:
        from .plot import plot_results

        chart = out / f"{key}.png"
        plot_results(results, names, str(chart),
                     title=f"全天候回测 · {market.name}（{first[0]:%Y-%m} ~ {first[-1]:%Y-%m}）")
        print(f"\n图：{chart}")
    print(f"数据：{out}/{key}_*.csv")
    return results


def main(argv=None):
    ap = argparse.ArgumentParser(description="桥水全天候（四象限风险平价）回测")
    ap.add_argument("--market", choices=["us", "cn", "all"], default="all", help="us 美股ETF，cn A股ETF")
    ap.add_argument("--start", help="回测起始日（之前的数据只用于估计协方差）")
    ap.add_argument("--end")
    ap.add_argument("--lookback", type=int, default=252, help="估计协方差的交易日数")
    ap.add_argument("--rebalance", choices=["M", "Q", "W"], default="M", help="调仓频率：月/季/周")
    ap.add_argument("--target-vol", type=float, default=0.10, help="加杠杆版的目标年化波动率，0 表示不做")
    ap.add_argument("--max-leverage", type=float, default=3.0, help="加杠杆版的杠杆上限")
    ap.add_argument("--cost-bps", type=float, default=5.0, help="单边交易成本（基点）")
    ap.add_argument("--spread", type=float, default=0.005, help="融资利差（年化），加在现金利率之上")
    ap.add_argument("--cn-cash-rate", type=float, default=0.02, help="A股回测用的固定现金利率（年化）")
    ap.add_argument("--out", default="results", help="输出目录")
    ap.add_argument("--cache-dir", default=str(DEFAULT_CACHE), help="行情缓存目录")
    ap.add_argument("--refresh", action="store_true", help="重新下载行情（否则用缓存）")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args(argv)

    for key in (["us", "cn"] if args.market == "all" else [args.market]):
        run_market(key, args)


if __name__ == "__main__":
    main()
