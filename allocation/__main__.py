"""命令行入口。

  python -m allocation --download --plot docs/allocation.png   # 拉取到今天的行情，存到 --prices，再回测
  python -m allocation --prices data/assets_daily.csv           # 用已保存的行情回测
"""
import argparse
from pathlib import Path

import pandas as pd

from trend_signals import load_csv

from .backtest import NAMES, SLEEVES, declines, during, metrics, run, sleeve_returns, yearly
from .data import fetch_assets, load_assets


def _pct(df: pd.DataFrame) -> str:
    return df.map(lambda v: "" if pd.isna(v) else f"{v:.1%}").to_string()


def main(argv=None):
    ap = argparse.ArgumentParser(description="配置回测：股票、债券、黄金、趋势系统四部分，固定权重或风险平价")
    ap.add_argument("--prices", default="data/assets_daily.csv", help="行情 CSV，列的含义见 allocation/data.py")
    ap.add_argument("--download", action="store_true", help="先用 akshare 拉取到今天的行情，存到 --prices")
    ap.add_argument("--trend-csv", help="趋势系统改在这份 OHLC 上交易，如行情软件导出的前复权 IF 主力连续")
    ap.add_argument("--weights", default="40,40,10,10", help="固定权重：股票,债券,黄金,趋势")
    ap.add_argument("--rebalance", default="M", choices=["M", "Q", "Y"], help="调仓频率：每月/季/年最后一个交易日")
    ap.add_argument("--lookback", type=int, default=250, help="风险平价估计协方差用的交易日数")
    ap.add_argument("--cost", type=float, default=0.0005, help="调仓成本，按换手的比例")
    ap.add_argument("--start", help="回测起点，之前的数据只用于预热")
    ap.add_argument("--threshold", type=float, default=0.2, help="下跌段：股票从前高下跌超过这个幅度")
    ap.add_argument("--plot", help="输出图片路径，如 docs/allocation.png")
    args = ap.parse_args(argv)
    pd.set_option("display.unicode.east_asian_width", True)  # 中文列名按两个字符宽度对齐

    if args.download:
        assets = fetch_assets()
        Path(args.prices).parent.mkdir(parents=True, exist_ok=True)
        assets.to_csv(args.prices, float_format="%.4f", index_label="date")
        print(f"行情已保存：{args.prices}（{assets.index[0]:%Y-%m-%d} ~ {assets.index[-1]:%Y-%m-%d}）")
    else:
        assets = load_assets(args.prices)

    weights = dict(zip(SLEEVES, (float(x) for x in args.weights.split(","))))
    trend = load_csv(args.trend_csv) if args.trend_csv else None
    rets = sleeve_returns(assets, trend_ohlc=trend)
    navs, rp_weights = run(rets, weights, args.lookback, args.rebalance, args.cost, args.start)
    episodes = declines(navs["股票"], args.threshold)

    total = sum(weights.values())
    fixed_desc = " / ".join(f"{NAMES[k]} {v / total:.0%}" for k, v in weights.items())
    print(f"回测区间：{navs.index[0]:%Y-%m-%d} ~ {navs.index[-1]:%Y-%m-%d}")
    print(f"固定权重：{fixed_desc}；风险平价：{args.lookback} 日协方差，等风险贡献；调仓：{args.rebalance}，"
          f"成本 {args.cost:.2%}；趋势部分{'含' if 'cash' in assets else '不含'}现金收益")

    m = metrics(navs)
    shown = m.map(lambda v: f"{v:.1%}")
    shown["收益回撤比"] = m["收益回撤比"].map(lambda v: f"{v:.2f}")
    print("\n全区间：")
    print(shown.to_string())

    print(f"\n股票下跌段（前高 → 低点，跌幅超过 {args.threshold:.0%}）期间的收益：")
    table = during(navs, episodes)
    if not episodes.empty and not episodes["ended"].iloc[-1]:
        table = table.rename(index={table.index[-1]: table.index[-1] + "（未结束）"})
    print(_pct(table) if not table.empty else "  没有")

    print("\n逐年收益（第一年从回测起点算，最后一年截至最后一个交易日）：")
    print(_pct(yearly(navs)))

    w = rp_weights.rename(columns=NAMES)
    print("\n风险平价的权重：")
    print(_pct(pd.DataFrame({"平均": w.mean(), "最低": w.min(), "最高": w.max(),
                             f"最新（{w.index[-1]:%Y-%m-%d}）": w.iloc[-1]}).T))

    if args.plot:
        from .plot import plot_allocation

        subtitle = f"{navs.index[0]:%Y-%m-%d} ~ {navs.index[-1]:%Y-%m-%d}"
        plot_allocation(navs, episodes, args.plot, subtitle, args.threshold)
        print(f"\n图已保存：{args.plot}")


if __name__ == "__main__":
    main()
