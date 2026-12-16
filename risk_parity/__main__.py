"""命令行入口。

  python -m risk_parity                                     # 默认参数（V1），从数据允许的最早一周开始
  python -m risk_parity --start 2022-07-15 --plot v1.png    # 指定建仓日并画图
  python -m risk_parity --bond 10y --halflife 26            # 换成10年国债期货、半衰期26周
  python -m risk_parity --cov window                        # 改回 52 周等权窗口的协方差
  python -m risk_parity --attribution                       # 收益归因：各资产贡献了多少收益
  python -m risk_parity --grid                              # 参数稳健性表
  python -m risk_parity --compare my_nav.csv                # 与任意净值序列（date,nav）对比
  python -m risk_parity --capital 5000000                   # 按最新目标仓位折算名义金额和期货手数
  python -m risk_parity --strategy v2                       # V2：全球九资产风险平价 + 趋势跟踪
  python -m risk_parity --strategy v2 --trend-weight 0      # V2 只保留风险平价部分
  python -m risk_parity --strategy v3 --attribution         # V3：四个收益引擎 + 等风险合成
  python -m risk_parity --strategy v3 --engines C,D         # V3 只用其中几个引擎
  python -m risk_parity --strategy v3 --scale fixed         # V3 用固定缩放系数（过去 156 周的平均事前波动）
  python -m risk_parity --strategy v3 --engine-weights C=3  # V3 引擎不等权：C 是其他引擎的 3 倍（占一半）
  python -m risk_parity --strategy v3 --b-signal proxy --b-strength off   # V3 引擎 B 改回旧做法（价格代替宏观数据、每周满风险）
  python -m risk_parity --strategy v3 --a-trend sign --trend-lookbacks 4,13,26,52 --a-carry cn --a-caps off --spot-returns
                                                            # V3 引擎 A 改回旧做法（只看方向、只用国内商品期货的展期收益、
                                                            # 不设仓位上限，外汇只算即期、外国股指只算价格）
  python -m risk_parity --strategy v3 --exec-delay 1        # V3 晚一个交易日成交（检验对成交时点的依赖）
  python -m risk_parity --strategy v3 --c-bonds 30y         # V3 引擎 C 改回旧做法（中国国债只用 30 年期）
  python -m risk_parity --strategy v3 --c-vol-days 20       # V3 引擎 C 按事前波动和最近 20 个交易日实际波动的较大者缩放
  python -m risk_parity --strategy v3 --c-duration-cap 10   # V3 引擎 C 的中国国债久期不超过 10 年
  python -m risk_parity --strategy v3 --cn-rotation trend   # V3 引擎 B、C 的中国国债按 10 年期趋势在 2/5/10/30 年期之间轮动
  python -m risk_parity --strategy v3 --history 2010 --start 2010-01-01
                                                            # V3 数据往前延长到 2010 年（国内商品期货接老合约、
                                                            # 国债期货上市后用国债 ETF 代替），从 2010 年开始回测
"""
import argparse
import itertools
from dataclasses import replace

import pandas as pd

from .data import DEFAULT_CACHE, EXTRA, load_series, load_weekly
from .engine import Params, run_backtest
from .report import (attribution, calendar_returns, compare_nav, format_stats, grouped_attribution, load_nav_csv,
                     perf_stats, position_sizing, yearly_table)

NAMES = {"v1": "中国四资产风险平价（V1）", "v2": "全球风险平价 + 趋势跟踪（V2）", "v3": "多引擎全球宏观（V3）"}


def _engines(text: str) -> tuple:
    out = tuple(x.strip().upper() for x in text.split(",") if x.strip())
    if not out or set(out) - set("ABCD"):
        raise argparse.ArgumentTypeError("引擎写成用逗号分隔的字母，如 A,B,C,D")
    return out


def _engine_weights(text: str) -> dict:
    out = {}
    for part in (x.strip() for x in text.split(",")):
        if not part:
            continue
        key, sep, val = part.partition("=")
        key = key.strip().upper()
        try:
            w = float(val)
        except ValueError:
            w = float("nan")
        if not sep or key not in ("A", "B", "C", "D") or not 0 < w < float("inf"):
            raise argparse.ArgumentTypeError("引擎权重写成 引擎=相对权重，逗号分隔，如 C=3 或 A=1,B=1,C=2,D=1（没写的引擎是 1）")
        out[key] = w
    if not out:
        raise argparse.ArgumentTypeError("引擎权重写成 引擎=相对权重，如 C=3")
    return out


def _weights_text(engines, weights) -> str:
    """引擎组合的权重写法：等权，或按引擎顺序的相对权重，如 1:1:3:1。"""
    w = [float((weights or {}).get(e, 1.0)) for e in engines]
    return "等权" if len(set(w)) == 1 else ":".join(f"{v:g}" for v in w)


def _print_compare(res, path):
    stats, hy = compare_nav(res, load_nav_csv(path))
    print(f"\n与 {path} 对比：")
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


def _main_v3(args):
    from .v3 import (ENGINE_NAMES, V3Params, class_attribution, diversification, engine_attribution, engine_stats,
                     run_v3)
    from .v3_data import CLASSES_V3, LABELS_V3, load_v3_weekly

    print("读取数据（第一次运行要下载一千多个期货合约，需要十几分钟"
          + ("；--history 2010 还要再下载约两千八百个老合约" if args.history == "2010" else "")
          + "；之后用缓存）……", flush=True)
    weekly, sig = load_v3_weekly(args.data_dir, args.refresh, args.cash_rate, args.tl_proxy_mult, args.foreign_lag,
                                 carry_returns=not args.spot_returns, exec_delay=args.exec_delay,
                                 history=args.history)
    b_missing = args.b_macro_missing or ("neutral" if args.history == "2010" else "skip")
    p = V3Params(target_vol=args.target_vol, halflife=args.halflife, cash_rate=args.cash_rate,
                 engines=args.engines, engine_weights=args.engine_weights, buffer=args.buffer, scale=args.scale,
                 scale_window=args.scale_window, b_signal=args.b_signal, b_lags=args.b_lags,
                 b_strength=args.b_strength, a_trend=args.a_trend, a_carry=args.a_carry, a_caps=args.a_caps,
                 c_bonds=args.c_bonds, c_vol_days=args.c_vol_days, c_duration_cap=args.c_duration_cap,
                 cn_rotation=args.cn_rotation, cn_rotation_tl=args.cn_rotation_tl, b_macro_missing=b_missing,
                 **({"trend_lookbacks": args.trend_lookbacks} if args.trend_lookbacks else {}))
    res = run_v3(weekly, sig, p, start=args.start, end=args.end)
    f2 = lambda v: f"{v:.2f}"
    print(f"{NAMES['v3']}：" + "、".join(ENGINE_NAMES[e] for e in p.engines))
    if _weights_text(p.engines, p.engine_weights) != "等权":
        sh = p.engine_shares(p.engines)
        print("引擎权重：" + "、".join(f"{e} {sh[e]:.0%}" for e in p.engines)
              + "（只有部分引擎能运行的周，在这几个引擎之间按同样的比例分配）")
    else:
        print("引擎权重：等权")
    if "A" in p.engines:
        print(f"引擎 A：趋势 {'/'.join(str(x) for x in p.trend_lookbacks)} 周，"
              + ("连续强弱" if p.a_trend == "strength" else "只看方向")
              + ("；Carry 用外汇、股指、美国国债、国内商品期货的持有收益" if p.a_carry == "global"
                 else "；Carry 只用国内商品期货的展期收益排序")
              + (f"；名义仓位上限 美国国债每个 {p.a_caps[0]:.0%}、其他每个 {p.a_caps[1]:.0%}"
                 + (f"、合计 {p.a_caps[2]:.0%}" if len(p.a_caps) == 3 else "") if p.a_caps else "；不设名义仓位上限"))
    if "C" in p.engines:
        print("引擎 C：中国国债" + ("用 10 年期和 5 年期各一半" if p.c_bonds == "5y10y" else "只用 30 年期")
              + (f"；按事前波动和最近 {p.c_vol_days} 个交易日实际波动的较大者缩放" if p.c_vol_days
                 else "；只按事前波动缩放")
              + (f"；中国国债久期上限 {p.c_duration_cap:g} 年" if p.c_duration_cap else ""))
    if p.cn_rotation != "off" and ("B" in p.engines or "C" in p.engines):
        print("中国国债期限轮动（引擎 B、C）：" + ("按 10 年期国债期货的趋势在 2/5/10/30 年期之间分配" if p.cn_rotation == "trend"
                                       else "一直按最强一档分配（对照）") + f"，30 年期最多 {p.cn_rotation_tl:.0%}")
    print("收益口径：" + ("外汇只算即期汇率，外国股指只算价格收益（旧口径）" if args.spot_returns
                      else "外汇含两国利差，外国股指含股息率减当地利率")
          + (f"；信号出来后晚 {args.exec_delay} 个交易日成交" if args.exec_delay else "；用算信号的收盘价成交"))
    if "B" in p.engines:
        print("引擎 B 的宏观分：" + (f"真实宏观数据（G、I、K 取 {'/'.join(str(x) for x in p.b_lags)} 天前可见值的平均）"
                                if p.b_signal == "data" else "用价格代替宏观数据（旧做法）")
              + {"relative": f"；保留信号强弱（相对过去 {p.b_strength_window} 周的平均强度）",
                 "absolute": "；保留信号强弱（绝对强度，平均风险低于其他引擎）",
                 "off": "；每周缩放到满风险"}[p.b_strength]
              + ("；缺信用 K、资金 L 时按 0 算" if p.b_signal == "data" and p.b_macro_missing == "neutral" else ""))
    if args.history == "2010":
        print("数据：从 2010 年开始（国内商品期货 2019 年以前接老合约；国债期货上市后、2019 年以前用 5 年国债 ETF 代替）")
    print("组合缩放：" + ("每周按协方差缩放到目标波动" if p.scale == "dynamic" else
                      f"固定缩放系数（目标波动 ÷ 过去 {p.scale_window} 周事前波动的平均值）"))
    print("绩效：")
    print(format_stats(perf_stats(res)))
    vol52 = (res.excess.rolling(52).std() * (52 ** 0.5)).dropna()
    if len(vol52):
        print(f"  滚动 52 周的实际波动：{vol52.min():.1%} ~ {vol52.max():.1%}（目标 {p.target_vol:.0%}）")
    print("\n逐年收益（%）：")
    print((calendar_returns(res) * 100).to_frame().T.to_string(float_format=lambda v: f"{v:+.1f}", index=False))
    print(f"\n各引擎单独运行（目标波动 {p.engine_vol:.0%}，扣各自的交易成本）：")
    print(engine_stats(res, start=res.nav.index[0]).to_string(float_format=f2))
    if len(p.engines) > 1:
        div = diversification(res, start=res.nav.index[0])
        print("\n引擎之间的周收益相关系数：")
        print(div["相关矩阵"].to_string(float_format=f2))
        print(f"  两两平均相关 {div['两两平均相关']:.3f}；有效独立押注数 {div['有效独立押注数']:.2f} / {len(div['特征值'])}")
    if "D" in p.engines:
        h = res.hedge_state
        print(f"\n尾部保护：{(h > 0).mean():.0%} 的周处于开启状态，开启时平均强度 {h[h > 0].mean():.2f}"
              if (h > 0).any() else "\n尾部保护：回测期间没有开启")
    nw = res.next_weights
    by_cls = nw.groupby(lambda a: CLASSES_V3[a]).sum()
    print(f"\n下一周目标仓位（用截至 {res.weights.index[-1]:%Y-%m-%d} 的数据），按类别合计的名义仓位：")
    print("  " + "，".join(f"{c} {v:+.2f} 倍" for c, v in by_cls.items()) + f"；总名义仓位 {nw.abs().sum():.2f} 倍")
    risk = (nw * weekly[nw.index].iloc[-156:].std() * (52 ** 0.5)).abs().sort_values(ascending=False)
    print("  风险最大的 10 个仓位：" + "，".join(f"{LABELS_V3[a]} {nw[a]:+.2f} 倍" for a in risk.index[:10]))

    if args.attribution:
        print("\n逐年归因·按资产类别（各项当年赚的钱 ÷ 年初净值，%；加总 = 当年收益；“全程”为累计贡献，百分点）：")
        print(class_attribution(res).to_string(float_format=lambda v: f"{v:+.2f}"))
        print("\n逐年归因·按引擎（口径同上；“缓冲偏差”是交易缓冲让实际仓位偏离目标仓位带来的收益）：")
        print(engine_attribution(res).to_string(float_format=lambda v: f"{v:+.2f}"))
        summary, _ = attribution(res)
        top = summary.drop(index=["现金收益", "交易成本", "合计"]).sort_values("累计贡献")
        print("\n累计贡献最多和最少的资产（百分点）：")
        print("  最多：" + "，".join(f"{a} {v:+.1f}" for a, v in top["累计贡献"].iloc[::-1].head(8).items()))
        print("  最少：" + "，".join(f"{a} {v:+.1f}" for a, v in top["累计贡献"].head(8).items()))

    if args.grid:
        print("\n引擎组合、权重、交易缓冲与缩放方式（同一区间，组合目标波动不变）：")
        rows = []
        combos = [p.engines] + [(e,) for e in p.engines] + [
            tuple(x for x in p.engines if x != e) for e in p.engines] if len(p.engines) > 1 else [p.engines]
        other = "fixed" if p.scale == "dynamic" else "dynamic"
        sub = lambda eng: {e: v for e, v in (p.engine_weights or {}).items() if e in eng} or None
        specs = ([(c, sub(c), p.buffer, p.scale, {}) for c in combos]
                 + [(p.engines, p.engine_weights, b, p.scale, {}) for b in (0.0, 0.1, 0.3) if b != p.buffer]
                 + [(p.engines, p.engine_weights, p.buffer, other, {})])
        # 权重的对照：等权时加一行“C 占一半”，不等权时加一行等权
        if _weights_text(p.engines, p.engine_weights) != "等权":
            specs.append((p.engines, None, p.buffer, p.scale, {}))
        elif "C" in p.engines and len(p.engines) > 1:
            specs.append((p.engines, {"C": float(len(p.engines) - 1)}, p.buffer, p.scale, {}))
        # 引擎 A 的对照：换成旧信号（只看方向、4/13/26/52 周、只用国内商品期货的展期收益、不设上限）
        if "A" in p.engines:
            old_a = dict(trend_lookbacks=(4, 13, 26, 52), a_trend="sign", a_carry="cn", a_caps=None)
            if any(getattr(p, k) != v for k, v in old_a.items()):
                specs.append((p.engines, p.engine_weights, p.buffer, p.scale, old_a))
        # 引擎 B 的对照：换成另一种宏观分（真实数据 ↔ 价格代理，后者按旧做法每周满风险）
        if "B" in p.engines:
            alt = (dict(b_signal="proxy", b_strength="off") if p.b_signal == "data"
                   else dict(b_signal="data", b_strength="relative"))
            specs.append((p.engines, p.engine_weights, p.buffer, p.scale, alt))
        # 引擎 C 的对照：换成旧做法（中国国债只用 30 年期、只按事前波动缩放）
        if "C" in p.engines:
            old_c = dict(c_bonds="30y", c_vol_days=0, c_duration_cap=None)   # 旧做法：30 年期
            if any(getattr(p, k) != v for k, v in old_c.items()):
                specs.append((p.engines, p.engine_weights, p.buffer, p.scale, old_c))
        b_text = lambda q: "—" if "B" not in q.engines else ("数据" if q.b_signal == "data" else "代理")
        c_text = lambda q: "—" if "C" not in q.engines else ("旧" if q.c_bonds == "30y" and not q.c_vol_days else "新")
        a_text = lambda q: "—" if "A" not in q.engines else ("旧" if q.a_trend == "sign" and q.a_carry == "cn" else "新")
        for eng, wts, buf, scale, extra in specs:
            q = replace(p, engines=eng, engine_weights=wts, buffer=buf, scale=scale, **extra)
            r = run_v3(weekly, sig, q, start=res.nav.index[0], end=args.end)
            s = perf_stats(r)
            rows.append({"引擎": "".join(eng), "权重": _weights_text(eng, wts), "A 信号": a_text(q),
                         "B 宏观分": b_text(q), "C": c_text(q), "缓冲": buf,
                         "缩放": {"dynamic": "动态", "fixed": "固定"}[scale],
                         "年化收益%": s["年化收益"] * 100,
                         "年化波动%": s["年化波动"] * 100, "夏普": s["夏普比率"], "最大回撤%": s["最大回撤"] * 100,
                         "年化换手": s["年化换手"], "年化成本%": s["年化交易成本"] * 100})
        print(pd.DataFrame(rows).to_string(index=False, float_format=f2))

    if args.compare:
        _print_compare(res, args.compare)
    if args.out:
        df = pd.concat([res.nav, res.returns, res.excess, res.turnover, res.cost, res.hedge_state, res.scale,
                        res.engine_returns.add_prefix("engine_"), res.weights.add_prefix("w_")], axis=1)
        df.index.name = "date"
        df.to_csv(args.out, float_format="%.6f")
        print(f"\n每周明细已保存：{args.out}")
    if args.plot:
        from .plot import plot_v3

        plot_v3(res, args.plot, title=f"{NAMES['v3']}回测")
        print(f"图已保存：{args.plot}")
    return res


def _lookbacks(text: str) -> tuple:
    try:
        out = tuple(int(x) for x in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError("回看期写成用逗号分隔的周数，如 4,13,26,52")
    if not out or min(out) < 1:
        raise argparse.ArgumentTypeError("回看期至少 1 周")
    return out


def _caps(text: str):
    if text.strip().lower() in ("off", "none", "0"):
        return None
    try:
        out = tuple(float(x) for x in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError("写成用逗号分隔的数，如 1.5,0.5 或 1.5,0.5,4；不设上限写 off")
    if len(out) not in (2, 3) or min(out) <= 0:
        raise argparse.ArgumentTypeError("要两个或三个正数：美国国债每个、其他每个[、合计]")
    return out


def _days(text: str) -> tuple:
    try:
        out = tuple(int(x) for x in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError("写成用逗号分隔的天数，如 0,30,60")
    if not out or min(out) < 0:
        raise argparse.ArgumentTypeError("天数不能为负，至少写一个")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m risk_parity",
                                 description="风险平价回测：V1 中国四资产 / V2 全球风险平价 + 趋势跟踪")
    ap.add_argument("--strategy", choices=["v1", "v2", "v3"], default="v1",
                    help="v1 中国四资产风险平价（默认）；v2 全球九资产风险平价 + 趋势跟踪；v3 四个收益引擎的全球宏观组合")
    ap.add_argument("--engines", type=_engines, default=("A", "B", "C", "D"),
                    help="V3：用哪几个引擎，逗号分隔，默认 A,B,C,D")
    ap.add_argument("--engine-weights", type=_engine_weights,
                    help="V3：引擎的相对权重，如 C=3（C 是其他引擎的 3 倍，四个引擎时即占一半）；没写的引擎是 1。默认等权")
    ap.add_argument("--buffer", type=float, default=0.2,
                    help="V3：仓位变化小于原仓位的这个比例时不交易（开仓、平仓、反向除外），默认 0.2")
    ap.add_argument("--scale", choices=["dynamic", "fixed"], default="dynamic",
                    help="V3：组合整体怎么缩放到目标波动。dynamic（默认）每周按协方差缩放；"
                         "fixed 缩放系数 = 目标波动 ÷ 过去 --scale-window 周事前波动的平均值，不随单周的协方差变化")
    ap.add_argument("--scale-window", type=int, default=156,
                    help="V3 --scale fixed：取过去多少周事前波动的平均值（不足时用已有的全部周），默认 156")
    ap.add_argument("--b-signal", choices=["data", "proxy"], default="data",
                    help="V3 引擎 B 的宏观分：data（默认）用真实宏观数据（增长、通胀、信用、资金、仓单）；"
                         "proxy 用价格代替（旧做法）")
    ap.add_argument("--b-lags", type=_days, default=(0, 30, 60),
                    help="V3 引擎 B：增长、通胀、信用取几个时点（天前）可见值的平均，默认 0,30,60；写 0 只用最新读数")
    ap.add_argument("--b-strength", choices=["relative", "absolute", "off"], default="relative",
                    help="V3 引擎 B 的风险怎么随信号强弱变化：relative（默认）信号强弱相对过去 156 周的平均水平，"
                         "平均风险和其他引擎相同；absolute 所有信号都满分时才是满风险；off 每周都缩放到满风险（旧做法）")
    ap.add_argument("--a-trend", choices=["strength", "sign"], default="strength",
                    help="V3 引擎 A 的趋势信号：strength（默认）连续强弱，累计收益按波动标准化后截断；sign 只看方向（旧做法）")
    ap.add_argument("--a-carry", choices=["global", "cn"], default="global",
                    help="V3 引擎 A 的 Carry：global（默认）外汇利差、股指股息率减利率、美国国债收益率减现金利率、"
                         "国内商品期货展期收益；cn 只用国内商品期货的展期收益横向排序（旧做法）")
    ap.add_argument("--a-caps", type=_caps, default=(1.5, 0.5),
                    help="V3 引擎 A 的名义仓位上限（按单独运行、10%% 波动时计）：美国国债每个,其他每个[,合计]，"
                         "默认 1.5,0.5（不设合计上限）；off 不设上限（旧做法）")
    ap.add_argument("--c-bonds", choices=["5y10y", "30y"], default="5y10y",
                    help="V3 引擎 C 的中国国债：5y10y（默认）10 年期和 5 年期国债期货各一半；30y 只用 30 年期（旧做法）")
    ap.add_argument("--c-vol-days", type=int, default=0,
                    help="V3 引擎 C 按事前波动和最近几个交易日实际波动的较大者缩放，如 20；默认 0，只按事前波动")
    ap.add_argument("--c-duration-cap", type=float,
                    help="V3 引擎 C 中国国债的久期上限（年，按单独运行、10%% 波动时的仓位计；10 年期按 8 年、5 年期按 4.5 年、"
                         "30 年期按 18 年算），默认不设")
    ap.add_argument("--cn-rotation", choices=["off", "trend", "long"], default="off",
                    help="V3 引擎 B、C 的中国国债期限轮动：off（默认）不用；trend 按 10 年期国债期货的趋势在 2/5/10/30 年期"
                         "之间分配；long 一直按最强一档分配（对照）")
    ap.add_argument("--cn-rotation-tl", type=float, default=0.3,
                    help="期限轮动时 30 年期最多占中国国债多头的比例，默认 0.3")
    ap.add_argument("--history", choices=["2019", "2010"], default="2019",
                    help="V3 的数据从哪年开始：2019（默认）国内期货只用新浪现在提供的单合约；2010 国内商品期货接上 "
                         "2009~2019 年的老合约，国债期货从上市日起用 5 年国债 ETF 代替。要从 2010 年开始回测时再加 "
                         "--start 2010-01-01（不加时等四个引擎都能运行才开始）")
    ap.add_argument("--b-macro-missing", choices=["skip", "neutral"],
                    help="V3 引擎 B 宏观数据缺失时：skip 不运行；neutral 只要有增长 G、通胀 I，缺的信用 K、资金 L 按 0 算。"
                         "默认 --history 2010 时 neutral，否则 skip")
    ap.add_argument("--spot-returns", action="store_true",
                    help="V3：外汇只算即期汇率、外国股指只算价格收益（旧口径）；默认外汇含利差、股指含股息率减当地利率")
    ap.add_argument("--exec-delay", type=int, default=0,
                    help="V3：信号出来后晚几个交易日才成交，默认 0（用算信号的收盘价成交）")
    ap.add_argument("--trend-weight", type=float,
                    help="趋势部分的权重（0~1）：组合 = (1−θ)×风险平价 + θ×趋势。默认 V1 为 0，V2 为 0.25")
    ap.add_argument("--trend-lookbacks", type=_lookbacks,
                    help="趋势信号的回看期（周），逗号分隔。默认 V1、V2 为 4,13,26,52；V3（引擎 A）为 13,26,52")
    ap.add_argument("--foreign-lag", type=int, default=1,
                    help="V2：美国上市的 ETF 用前几个交易日的收盘价（美国收盘晚于 A股），默认 1")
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
    if args.engine_weights and set(args.engine_weights) - set(args.engines):
        ap.error("--engine-weights 里的引擎要在 --engines 里")
    if args.exec_delay < 0:
        ap.error("--exec-delay 不能为负")
    if args.c_vol_days < 0 or args.c_vol_days == 1:
        ap.error("--c-vol-days 是 0（不用）或不小于 2 的整数")
    if args.c_duration_cap is not None and args.c_duration_cap <= 0:
        ap.error("--c-duration-cap 要大于 0")
    if not 0 <= args.cn_rotation_tl <= 1:
        ap.error("--cn-rotation-tl 在 0 到 1 之间")
    if args.strategy == "v3":
        return _main_v3(args)

    weekly, px = load_weekly(args.data_dir, args.refresh, args.cash_rate, args.tl_proxy_mult,
                             args.strategy, args.foreign_lag)
    p = Params(target_vol=args.target_vol, cov_method=args.cov, halflife=args.halflife,
               cov_window=args.cov_window, max_leverage=args.max_leverage,
               cost_bps=args.cost_bps, weighting=args.weighting, cash_rate=args.cash_rate, bond=args.bond,
               strategy=args.strategy, trend_weight=args.trend_weight,
               trend_lookbacks=args.trend_lookbacks or (4, 13, 26, 52))
    res = run_backtest(weekly, p, start=args.start, end=args.end)
    labels = res.labels

    print(f"{NAMES[p.strategy]}" + (f"，趋势权重 {p.trend_weight:g}" if p.trend_weight > 0 else ""))
    print("绩效：")
    print(format_stats(perf_stats(res)))
    print("\n逐年（收益%；平均名义仓位，倍）：")
    print(yearly_table(res).to_string(float_format=lambda v: f"{v:.2f}"))
    print(f"\n下一周目标仓位（用截至 {res.weights.index[-1]:%Y-%m-%d} 的数据）：")
    print("  " + "，".join(f"{labels[a]} {w:.2f} 倍" for a, w in res.next_weights.items())
          + f"；总杠杆 {res.next_weights.abs().sum():.2f} 倍")

    if args.attribution:
        summary, yearly = attribution(res)
        print("\n收益归因（每周各项收益 × 上周末净值，以期初 1 元计；累计贡献单位为百分点，各项加总 = 总收益）：")
        print(summary.to_string(float_format=lambda v: f"{v:.2f}", na_rep=""))
        if p.strategy == "v1":
            print("\n逐年归因（各项当年赚的钱 ÷ 年初净值，%；加总 = 当年收益）：")
            print(yearly.to_string(float_format=lambda v: f"{v:+.2f}"))
        else:
            print("\n逐年归因·按资产类别（各项当年赚的钱 ÷ 年初净值，%；加总 = 当年收益；“全程”为累计贡献，百分点）：")
            print(grouped_attribution(res, "class").to_string(float_format=lambda v: f"{v:+.2f}"))
        if p.trend_weight > 0:
            print("\n逐年归因·风险平价部分 vs 趋势部分（口径同上）：")
            print(grouped_attribution(res, "sleeve").to_string(float_format=lambda v: f"{v:+.2f}"))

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
        if p.strategy == "v2":
            print("\n趋势权重（其余参数同上面的设定）：")
            rows = []
            for tw in (0.0, 0.25, 0.5, 0.75, 1.0):
                r = run_backtest(weekly, replace(p, trend_weight=tw), start=res.nav.index[0], end=args.end)
                s = perf_stats(r)
                rows.append({"趋势权重": tw, "年化收益%": s["年化收益"] * 100, "年化波动%": s["年化波动"] * 100,
                             "夏普": s["夏普比率"], "最大回撤%": s["最大回撤"] * 100, "平均总杠杆": s["平均总杠杆"],
                             "年化换手": s["年化换手"]})
            print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    if args.compare:
        _print_compare(res, args.compare)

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

        plot_backtest(res, args.plot, title=f"{NAMES[p.strategy]}回测")
        print(f"图已保存：{args.plot}")


if __name__ == "__main__":
    main()
