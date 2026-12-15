"""命令行入口。

  python -m risk_parity                                     # 默认参数（V1），从数据允许的最早一周开始
  python -m risk_parity --start 2022-07-15 --plot v1.png    # 指定建仓日并画图
  python -m risk_parity --bond 10y --halflife 26            # 换成10年国债期货、半衰期26周
  python -m risk_parity --cov window                        # 改回 52 周等权窗口的协方差
  python -m risk_parity --attribution                       # 收益归因：各资产贡献了多少收益
  python -m risk_parity --grid                              # 参数稳健性表
  python -m risk_parity --compare my_nav.csv                # 与任意净值序列（date,nav）对比
  python -m risk_parity --capital 5000000                   # 按最新目标仓位折算名义金额和期货手数
"""
import argparse
import itertools
from dataclasses import replace

import pandas as pd

from .data import DEFAULT_CACHE, EXTRA, load_series, load_weekly
from .engine import LABELS, Params, run_backtest
from .report import (attribution, compare_nav, format_stats, load_nav_csv, perf_stats, position_sizing,
                     yearly_table)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m risk_parity", description="中国四资产风险平价（V1）回测")
    ap.add_argument("--start", help="建仓日（净值=1），默认数据允许的最早一周")
    ap.add_argument("--end", help="最后一周（含），默认最近一个完整的周")
    ap.add_argument("--target-vol", type=float, default=0.16, help="年化目标波动，默认 0.16")
    ap.add_argument("--cov", choices=["ewma", "window"], default="ewma",
                    help="协方差估计：ewma 指数加权（默认）/ window 等权滚动窗口")
    ap.add_argument("--halflife", type=float, default=18.0, help="指数加权的半衰期（周），默认 18")
    ap.add_argument("--cov-window", type=int, default=52,
                    help="等权窗口长度（周）；指数加权时是开始交易前至少需要的周数。默认 52")
    ap.add_argument("--bond", choices=["30y", "10y"], default="30y", help="国债期货：30年 TL 或 10年 T")
    ap.add_argument("--weighting", choices=["erc", "invvol"], default="erc", help="等风险贡献 / 反波动率")
    ap.add_argument("--max-leverage", type=float, default=6.0, help="总杠杆上限，默认 6")
    ap.add_argument("--cost-bps", type=float, default=5.0, help="每单位换手的成本（基点），默认 5")
    ap.add_argument("--cash-rate", type=float, default=0.016, help="年化现金利率，默认 0.016")
    ap.add_argument("--tl-proxy-mult", type=float, default=2.3,
                    help="30年国债期货上市前，用 10年国债期货收益乘以这个倍数代替，默认 2.3")
    ap.add_argument("--data-dir", default=str(DEFAULT_CACHE), help="行情缓存目录")
    ap.add_argument("--refresh", action="store_true", help="重新下载行情（否则用缓存）")
    ap.add_argument("--out", help="把每周的收益、仓位写到这个 CSV")
    ap.add_argument("--plot", help="输出图片路径，如 v1.png")
    ap.add_argument("--attribution", action="store_true", help="收益归因：各资产贡献了多少收益（累计和逐年）")
    ap.add_argument("--grid", action="store_true", help="打印参数稳健性表")
    ap.add_argument("--compare", help="对比用的净值 CSV（列 date,nav 或 日期,净值）")
    ap.add_argument("--capital", type=float, help="账户规模（元）：按最新目标仓位折算名义金额和期货手数")
    args = ap.parse_args(argv)

    weekly, px = load_weekly(args.data_dir, args.refresh, args.cash_rate, args.tl_proxy_mult)
    p = Params(target_vol=args.target_vol, cov_method=args.cov, halflife=args.halflife,
               cov_window=args.cov_window, max_leverage=args.max_leverage,
               cost_bps=args.cost_bps, weighting=args.weighting, cash_rate=args.cash_rate, bond=args.bond)
    res = run_backtest(weekly, p, start=args.start, end=args.end)

    print("绩效：")
    print(format_stats(perf_stats(res)))
    print("\n逐年（收益%；平均名义仓位，倍）：")
    print(yearly_table(res).to_string(float_format=lambda v: f"{v:.2f}"))
    print(f"\n下一周目标仓位（用截至 {res.weights.index[-1]:%Y-%m-%d} 的数据）：")
    print("  " + "，".join(f"{LABELS[a]} {w:.2f} 倍" for a, w in res.next_weights.items())
          + f"；总杠杆 {res.next_weights.abs().sum():.2f} 倍")

    if args.attribution:
        summary, yearly = attribution(res)
        print("\n收益归因（每周各项收益 × 上周末净值，以期初 1 元计；累计贡献单位为百分点，各项加总 = 总收益）：")
        print(summary.to_string(float_format=lambda v: f"{v:.2f}", na_rep=""))
        print("\n逐年归因（各项当年赚的钱 ÷ 年初净值，%；加总 = 当年收益）：")
        print(yearly.to_string(float_format=lambda v: f"{v:+.2f}"))

    if args.grid:
        print("\n参数稳健性（同一区间）：")
        rows = []
        specs = [("ewma", 9), ("ewma", 18), ("ewma", 26), ("window", 26), ("window", 52)]
        for (method, n), bond, wt in itertools.product(specs, ("30y", "10y"), ("erc", "invvol")):
            q = replace(p, cov_method=method, bond=bond, weighting=wt,
                        **({"halflife": n} if method == "ewma" else {"cov_window": n}))
            s = perf_stats(run_backtest(weekly, q, start=res.nav.index[0], end=args.end))
            rows.append({"协方差": f"指数加权 半衰期{n}周" if method == "ewma" else f"等权 {n}周", "国债": bond,
                         "权重": wt, "年化收益%": s["年化收益"] * 100, "年化波动%": s["年化波动"] * 100,
                         "夏普": s["夏普比率"], "最大回撤%": s["最大回撤"] * 100, "年化换手": s["年化换手"],
                         "单周最大仓位变化": s["单周最大仓位变化"]})
        print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    if args.compare:
        stats, hy = compare_nav(res, load_nav_csv(args.compare))
        print(f"\n与 {args.compare} 对比：")
        for k, v in stats.items():
            if k == "年化 alpha":
                v = f"{v:+.2%}"
            elif k == "跟踪误差（年化）":
                v = f"{v:.2%}"
            elif isinstance(v, float):
                v = f"{v:.2f}"
            print(f"  {k}：{v}")
        print("\n半年度收益（%）：")
        print(hy.to_string(float_format=lambda v: f"{v:+.1f}"))

    if args.capital:
        prices = {k: px[k].dropna().iloc[-1] for k in ("TL", "T")}
        for k, (src, code) in EXTRA.items():
            prices[k] = load_series(k, src, code, args.data_dir, args.refresh).iloc[-1]
        print(f"\n按账户规模 {args.capital:,.0f} 元折算（最新价；仅供参考，不构成投资建议）：")
        print(position_sizing(res, args.capital, prices).to_string(index=False))

    if args.out:
        df = pd.concat([res.nav, res.returns, res.excess, res.turnover, res.cost,
                        res.weights.add_prefix("w_"), res.contrib.add_prefix("contrib_")], axis=1)
        df.index.name = "date"
        df.to_csv(args.out, float_format="%.6f")
        print(f"\n每周明细已保存：{args.out}")
    if args.plot:
        from .plot import plot_backtest

        plot_backtest(res, args.plot)
        print(f"图已保存：{args.plot}")


if __name__ == "__main__":
    main()
