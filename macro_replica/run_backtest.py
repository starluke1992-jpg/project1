"""运行回测并生成报告。

用法：
  python run_backtest.py --data data --out output
  python run_backtest.py --data data --out output --start 2011-01-01 --sweep
  python run_backtest.py --data data --out output --benchmarks IF ES --mix-bench H20269 --mgmt-fee 0.02 --perf-fee 0.2
  python run_backtest.py --data data --out output_orig --original      # 原版构建方法，用于对比
"""
import argparse
import copy
import itertools
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mrep.config import Config
from mrep.data import load_data, load_series
from mrep.engines import Context
from mrep.metrics import (carino, corr_structure, deflated_sharpe, mix_frontier, pbo_cscv, perf,
                          return_stack, rolling_pair_corr, rolling_vol_stats, sharpe_inference,
                          sharpe_matrix, smile_test, split_perf, stress_windows, var_es, yearly)
from mrep.portfolio import run
from mrep.risk import bias_stats, factor_table
from mrep.signals import CovCache


def trim(r: pd.Series) -> pd.Series:
    nz = r.ne(0)
    return r.loc[nz.idxmax():] if nz.any() else r


def fmt_table(df: pd.DataFrame, pct_cols=(), digits=2) -> str:
    df = df.copy()
    for c in df.columns:
        if c in pct_cols:
            df[c] = df[c].map(lambda x: "" if pd.isna(x) else f"{x:.2%}")
        else:
            df[c] = df[c].map(lambda x: x if isinstance(x, str) else ("" if pd.isna(x) else f"{x:.{digits}f}"))
    header = "| | " + " | ".join(map(str, df.columns)) + " |"
    sep = "|---" * (len(df.columns) + 1) + "|"
    rows = [f"| {i} | " + " | ".join(map(str, r)) + " |" for i, r in zip(df.index, df.values)]
    return "\n".join([header, sep] + rows)


def fmt_dict(d: dict, pct_keys=()) -> list:
    out = []
    for k, v in d.items():
        if isinstance(v, float):
            out.append(f"- {k}：{v:.2%}" if k in pct_keys else f"- {k}：{v:.3f}")
        else:
            out.append(f"- {k}：{v}")
    return out


PCT = ("年化收益CAGR", "年化波动", "最大回撤", "月度胜率", "滚动12月胜率", "滚动12月最差",
       "日VaR95", "日ES95", "日VaR99", "日ES99")


def sweep(md, base: Config, ctx: Context):
    """参数扫描：原文未披露的参数 + 本版的构建选择。结果用于敏感性、Deflated Sharpe 和 PBO。"""
    grid = {
        "a_lookbacks": [(21, 63, 126, 252), (63, 126, 252), (10, 21, 63)],
        "engine_mix": ["equal", "no_D", "no_B"],
        "d_overlay_on": [True, False],
        "engine_alloc": ["fixed", "erc"],
        "buffer_risk": [0.002, 0.005],
    }
    rows, rets = [], {}
    for lb, mix, ov, alloc, buf in itertools.product(*grid.values()):
        cfg = copy.deepcopy(base)
        cfg.a_lookbacks, cfg.d_overlay_on, cfg.engine_alloc, cfg.buffer_risk = lb, ov, alloc, buf
        if mix == "no_D":
            cfg.engine_weights = {"A": 1 / 3, "B": 1 / 3, "C": 1 / 3, "D": 0.0}
        elif mix == "no_B":
            cfg.engine_weights = {"A": 1 / 3, "B": 0.0, "C": 1 / 3, "D": 1 / 3}
        res = run(md, cfg, ctx, standalone=False)
        r = trim(res.ret)
        p = perf(r, cfg.ann_factor)
        key = f"{lb}|{mix}|{ov}|{alloc}|{buf}"
        rets[key] = res.ret
        rows.append({"lookbacks": str(lb), "引擎组合": mix, "尾部保护": ov, "引擎分配": alloc, "缓冲": buf,
                     "夏普": p.get("夏普(rf=0)", np.nan), "CAGR": p.get("年化收益CAGR", np.nan),
                     "最大回撤": p.get("最大回撤", np.nan)})
    return pd.DataFrame(rows), pd.DataFrame(rets)


def charts(res, out):
    ann = res.cfg.ann_factor
    fig, ax = plt.subplots(4, 1, figsize=(11, 14), sharex=True)
    nav = (1 + trim(res.ret)).cumprod()
    ax[0].semilogy(nav, label="Portfolio (net)", lw=1.6)
    for k in res.engine_ret:
        ax[0].semilogy((1 + trim(res.engine_ret[k])).cumprod(), label=f"Engine {k}", lw=0.9, alpha=0.8)
    ax[0].legend(); ax[0].set_title("NAV (log)"); ax[0].grid(alpha=0.3)
    ax[1].fill_between(nav.index, nav / nav.cummax() - 1, 0, color="tab:red", alpha=0.4)
    ax[1].set_title("Drawdown"); ax[1].grid(alpha=0.3)
    r = trim(res.ret)
    ax[2].plot(r.rolling(ann).std() * np.sqrt(ann), label="Rolling 1y realized vol (daily)")
    ax[2].plot(r.rolling(5).sum().rolling(ann).std() * np.sqrt(ann / 5), label="Rolling 1y realized vol (5d overlap)")
    ax[2].axhline(res.cfg.port_target_vol, ls="--", c="k")
    ax[2].legend(); ax[2].set_title("Realized volatility"); ax[2].grid(alpha=0.3)
    er = res.engine_ret[[c for c in ("A", "B", "C", "D") if c in res.engine_ret]].loc[r.index[0]:]
    pairs = [(a, b) for i, a in enumerate(er.columns) for b in er.columns[i + 1:]]
    if pairs:
        w = res.cfg.rolling_corr_window
        avg = pd.concat([er[a].rolling(w).corr(er[b]) for a, b in pairs], axis=1).mean(axis=1)
        ax[3].plot(avg, label=f"Avg pairwise engine corr ({w}d)")
        ax[3].axhline(0, c="k", lw=0.6); ax[3].legend(); ax[3].grid(alpha=0.3)
        ax[3].set_title("Engine correlation")
    fig.tight_layout(); fig.savefig(os.path.join(out, "charts.png"), dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="output")
    ap.add_argument("--start"); ap.add_argument("--end")
    ap.add_argument("--benchmarks", nargs="*", default=[], help="微笑曲线/压力区间用的基准品种")
    ap.add_argument("--mix-bench", nargs="*", default=[],
                    help="混合配置测试用的基准：universe 中的品种，或 data/benchmarks/<名称>.csv")
    ap.add_argument("--stack-funding", type=float, default=0.02, help="收益叠加时基准的年化资金成本")
    ap.add_argument("--mgmt-fee", type=float, default=0.0)
    ap.add_argument("--perf-fee", type=float, default=0.0)
    ap.add_argument("--ann-factor", type=int, default=252)
    ap.add_argument("--original", action="store_true", help="使用原版（zip 中）的构建方法")
    ap.add_argument("--hedge", choices=["futures", "put"], help="尾部保护股指端的工具")
    ap.add_argument("--engine-alloc", choices=["fixed", "erc"], help="引擎间分配方式")
    ap.add_argument("--sweep", action="store_true", help="跑参数敏感性扫描（72 组，几分钟）")
    ap.add_argument("--max-leverage", type=float, help="名义总杠杆上限（默认 8；国内国债期货需要较高名义敞口，上限太低时组合达不到目标波动）")
    ap.add_argument("--vol-horizon", type=int, help="波动校准用几日重叠收益（默认 5；1 = 按日收益波动校准，与原文口径一致）")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    kw = dict(benchmarks=tuple(a.benchmarks), mgmt_fee=a.mgmt_fee, perf_fee=a.perf_fee, ann_factor=a.ann_factor)
    cfg = Config.original(**kw) if a.original else Config(**kw)
    if a.hedge:
        cfg.d_hedge_instrument = a.hedge
    if a.engine_alloc:
        cfg.engine_alloc = a.engine_alloc
    if a.max_leverage:
        cfg.max_gross_leverage = a.max_leverage
    if a.vol_horizon:
        cfg.vol_feedback_horizon = a.vol_horizon
    t0 = time.time()
    md = load_data(a.data, a.start, a.end)
    ctx = Context(md, cfg)
    res = run(md, cfg, ctx)
    ann = cfg.ann_factor
    port = trim(res.ret)
    p0 = port.index[0]

    mode = "原版构建方法（--original）" if a.original else "改进版构建方法"
    L = ["# 四引擎组合回测报告", "",
         f"- 构建方法：{mode}；协方差 {cfg.cov_overlap} 日重叠收益；子信号独立缩放 {cfg.independent_sleeves}；"
         f"引擎分配 {cfg.engine_alloc}；尾部保护 {cfg.d_hedge_instrument if cfg.d_overlay_on else '关闭'}；"
         f"波动校准 {cfg.vol_feedback}（{cfg.vol_feedback_horizon} 日口径）；名义杠杆上限 {cfg.max_gross_leverage:g} 倍",
         f"- 数据：{md.returns.index[0].date()} ~ {md.returns.index[-1].date()}，{md.returns.shape[1]} 个品种",
         f"- 组合有效起点：{p0.date()}；目标波动 {cfg.port_target_vol:.0%}；"
         f"执行：收盘信号、{cfg.exec_lag} 日后收盘成交；rf=0（期货超额收益口径）",
         f"- 费用：管理费 {cfg.mgmt_fee:.1%}，业绩报酬 {cfg.perf_fee:.0%}", ""]

    # 1 ------------------------------------------------------------------
    tbl = {"主组合": {**perf(port, ann), **var_es(port)}}
    for k in res.engine_ret:
        label = "引擎D_leadlag(不含保护)" if k == "D_leadlag" else f"引擎{k}(单独)"
        tbl[label] = perf(trim(res.engine_ret[k]), ann)
    L += ["## 1. 全样本表现", "", fmt_table(pd.DataFrame(tbl).T, PCT), "",
          "引擎单独运行时各自缩放到 10% 事前波动。原文的引擎 D 含尾部保护；保护是针对 A/B/C 的持仓构造的，"
          "所以另列不含保护的 D_leadlag 作对照。", ""]

    # 2 ------------------------------------------------------------------
    L += ["## 2. 分段表现（检验是否依赖特定时期）", ""]
    seg = {"主组合": split_perf(port, cfg.split_dates, ann)}
    for k in res.engine_ret:
        seg[f"引擎{k}"] = split_perf(trim(res.engine_ret[k]), cfg.split_dates, ann)
    seg_df = pd.concat(seg)
    seg_df.index = [f"{x} {y}" for x, y in seg_df.index]
    L += [fmt_table(seg_df, PCT), ""]

    # 3 ------------------------------------------------------------------
    y = pd.DataFrame({"主组合": yearly(port), **{f"引擎{k}": yearly(trim(res.engine_ret[k])) for k in res.engine_ret}})
    L += ["## 3. 分年度收益", "", fmt_table(y, tuple(y.columns)), ""]

    # 4 ------------------------------------------------------------------
    L += ["## 4. 引擎相关性与分散化", ""]
    sets = {"原文口径（D 含尾部保护）": [c for c in ("A", "B", "C", "D") if c in res.engine_ret]}
    if "D_leadlag" in res.engine_ret:
        sets["D 不含保护"] = [c for c in ("A", "B", "C", "D_leadlag") if c in res.engine_ret]
    for label, cols in sets.items():
        cs = corr_structure(res.engine_ret[cols].loc[p0:], ann)
        L += [f"**{label}**", "", fmt_table(cs["corr"]), "",
              f"- 两两平均相关 {cs['avg_corr']:.3f}（原文 0.159）；特征值 {np.round(cs['eigen'], 3).tolist()}；"
              f"N_eff {cs['N_eff']:.2f} / {len(cs['corr'])}（原文 3.76）；DR {cs['DR']:.3f}（原文 1.645）", ""]
    rc = rolling_pair_corr(res.engine_ret[sets["原文口径（D 含尾部保护）"]].loc[p0:], cfg.rolling_corr_window)
    if rc:
        L += [f"- 滚动 {cfg.rolling_corr_window} 日平均两两相关：均值 {rc['均值']:.3f}，范围 [{rc['最小']:.3f}, "
              f"{rc['最大']:.3f}]，落在 [-0.05, 0.35] 的时间占比 {rc['落在[-0.05,0.35]的时间占比']:.0%}", ""]
    L += ["注意：低相关只说明各引擎的收益来源不同，不说明它们有正收益。四个零收益的引擎同样可以有很高的 N_eff。", ""]

    # 5 ------------------------------------------------------------------
    cc = res.class_contrib.copy()
    cc["成本"] = -res.cost
    cc["费用"] = -res.fee
    yc = cc.groupby(cc.index.year).sum()
    yc.loc["合计(算术)"] = yc.sum()
    link = carino(cc.loc[p0:], res.ret.loc[p0:])
    total = float((1 + port).prod() - 1)
    yc.loc["Carino 复利贡献"] = link
    yc.loc["Carino 占比"] = link / total if abs(total) > 1e-12 else np.nan
    L += ["## 5. 资产大类收益归因", "", fmt_table(yc, tuple(yc.columns)), "",
          f"- 全期复利收益 {total:.2%}；Carino 链接后各项之和 {link.sum():.2%}（应相等）", ""]

    # 6 ------------------------------------------------------------------
    ec = res.engine_contrib.groupby(res.engine_contrib.index.year).sum()
    ec.loc["合计(算术)"] = ec.sum()
    L += ["## 6. 引擎收益贡献（算术，扣成本前）", "", fmt_table(ec, tuple(ec.columns)), ""]

    # 7 ------------------------------------------------------------------
    for b in cfg.benchmarks:
        if b in md.returns.columns:
            sm = smile_test(port, md.returns[b].loc[p0:])
            if len(sm):
                L += [f"## 7. 微笑曲线：按 {b} 月收益五分位（含显著性）", "",
                      fmt_table(sm, ("基准月均", "组合月均", "标准误", "线性beta预测")), "",
                      f"- 组合对 {b} 的月度 beta：{sm.attrs['beta']:.3f}。"
                      "危机阿尔法要求 Q1 的 t(相对线性) 显著为正；|t|<2 时与线性 beta 无法区分。", ""]

    # 8 ------------------------------------------------------------------
    series = {"主组合": port, **{f"引擎{k}": trim(res.engine_ret[k]) for k in res.engine_ret}}
    for b in cfg.benchmarks:
        if b in md.returns.columns:
            series[b] = md.returns[b]
    sw_df = stress_windows(series)
    if len(sw_df):
        L += ["## 8. 历史压力区间（原文列举的区间）", "", fmt_table(sw_df, tuple(sw_df.columns)), ""]

    # 9 ------------------------------------------------------------------
    L += ["## 9. 风险工程", "", "**波动锚定精度**", "", fmt_table(rolling_vol_stats(port, ann), ("均值", "中位数", "标准差", "25%", "75%", "最小", "最大")), "",
          "日收益算出的实现波动看不到收盘不同步和多日自相关，周/月口径更接近真实持有风险。", ""]
    covs = {f"{k}日重叠协方差": (ctx.cov if k == cfg.cov_overlap else
                                CovCache(md.returns, cfg.cov_halflife, ann, k)) for k in sorted({1, cfg.cov_overlap})}
    bs = bias_stats(res.positions, md.returns, covs)
    L += ["**风险模型偏差统计**（持仓固定 h 天的实际收益 / 事前波动，理想值 1.00；>1 = 低估风险）", "",
          fmt_table(bs), ""]
    nt = res.netting
    L += ["**跨模块轧差与换手**", "",
          f"- 各引擎和保护层分别下单的年化换手 {nt['分别下单年化换手(倍)']:.1f} 倍净值；轧差后 "
          f"{nt['轧差后年化换手(倍)']:.1f} 倍（节省 {nt['轧差节省比例']:.0%}）；缓冲后实际成交 {nt['实际成交年化换手(倍)']:.1f} 倍",
          f"- 年化成本 {res.cost.loc[p0:].mean() * ann:.2%}；平均名义杠杆 {res.positions.loc[p0:].abs().sum(axis=1).mean():.2f} 倍", ""]
    ft = factor_table(res.positions, ctx.cov, md.universe, cfg.factor_every)
    for label, d in ft.items():
        d = d.loc[p0:]
        if len(d):
            s = pd.DataFrame({"全期均值": d.mean(), "最近一年均值": d.loc[d.index[-1] - pd.Timedelta(days=365):].mean()})
            L += [f"**因子方差分解：{label}**", "", fmt_table(s, ("全期均值", "最近一年均值")), ""]
    L += ["原文称约 45% 的方差是\"非方向性特质/跨市场结构残差\"。如果加入中国在岸因子后残差明显下降，"
          "说明那部分残差主要是在岸市场的方向性敞口。", ""]

    # 10 -----------------------------------------------------------------
    sec = 10
    for name in a.mix_bench:
        b = load_series(a.data, name, md)
        if b is None:
            L += [f"## {sec}. 混合配置：找不到基准 {name}", ""]
            continue
        mf = mix_frontier(port, b.loc[p0:], ann)
        rs = return_stack(port, b.loc[p0:], ann, a.stack_funding)
        L += [f"## {sec}. 混合配置：{name}（日相关 {mf.attrs['corr']:.3f}）", "", "**资金切分（每日再平衡）**", "",
              fmt_table(mf, PCT), "", f"**收益叠加（扣 {a.stack_funding:.1%} 年化资金成本）**", "", fmt_table(rs, PCT), "",
              "混合结果完全由两者的波动、夏普、相关性决定，不提供关于组合本身的新证据。", ""]

    # 11 -----------------------------------------------------------------
    n_trials, trial_std = cfg.n_trials, cfg.trial_sr_std
    if a.sweep:
        sw, sw_ret = sweep(md, cfg, ctx)
        sw.to_csv(os.path.join(a.out, "sweep.csv"), index=False)
        n_trials, trial_std = len(sw), float(sw["夏普"].std())
        pb = pbo_cscv(sw_ret.loc[p0:])
        by = {c: sw.groupby(c)["夏普"].median() for c in ("lookbacks", "引擎组合", "尾部保护", "引擎分配", "缓冲")}
        L += ["## 11. 参数扫描与过拟合概率", "",
              f"- 共 {len(sw)} 组；夏普 中位数 {sw['夏普'].median():.2f}，最低 {sw['夏普'].min():.2f}，"
              f"最高 {sw['夏普'].max():.2f}，标准差 {trial_std:.2f}（明细见 sweep.csv）",
              *[f"- 按 {c} 分组的夏普中位数：" + "，".join(f"{i}={v:.2f}" for i, v in s.items()) for c, s in by.items()],
              ""]
        if pb:
            L += ["**PBO（CSCV，Bailey et al. 2017）**", "", *fmt_dict(pb),
                  "- 解读：PBO 是\"样本内最优的设计在样本外跌到中位数以下\"的概率，>0.5 说明挑选过程基本是在挑运气。", ""]

    # 12 -----------------------------------------------------------------
    ds = deflated_sharpe(port, n_trials, trial_std, ann)
    si = sharpe_inference(port, ann, cfg.sr_prior_mean, cfg.sr_prior_std)
    n_eng = len(sets["原文口径（D 含尾部保护）"])
    L += ["## 12. 统计推断与前瞻", "", "**Deflated Sharpe（Bailey & López de Prado 2014）**", "", *fmt_dict(ds),
          "- DSR < 0.95 时，不能排除结果只是多次尝试中的幸运者。", "",
          f"**夏普的不确定性与收缩**（先验 N({cfg.sr_prior_mean}, {cfg.sr_prior_std}²)，代表同类策略的常见水平）", "",
          *fmt_dict(si), "",
          f"**理论组合夏普 = 单引擎夏普 × √(N/(1+(N−1)ρ))，N={n_eng}**（原文图 9B 的同一公式）", "",
          fmt_table(sharpe_matrix(n_eng)), "",
          "## 说明", "",
          "- 引擎 A、C 按公开文献实现，还原度较高；B、D 原文几乎未披露，属合理猜测。",
          "- 期权尾部保护用 BS 模型定价（隐含波动 = 实现波动 × 倍数 + 偏斜），不是真实报价。",
          "- 合约整数手、保证金利息、跨境资金成本、冲击成本未建模。", ""]

    with open(os.path.join(a.out, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    pd.DataFrame({"portfolio": res.ret, "gross": res.gross_ret, "cost": res.cost, "fee": res.fee,
                  "turnover": res.turnover}) \
        .join(res.engine_ret.add_prefix("engine_")).join(res.engine_w.add_prefix("w_")) \
        .to_csv(os.path.join(a.out, "daily_returns.csv"))
    res.positions.iloc[-1].rename("weight").to_frame().to_csv(os.path.join(a.out, "latest_positions.csv"))
    charts(res, a.out)
    print(f"完成，用时 {time.time() - t0:.0f}s，报告：{os.path.join(a.out, 'report.md')}")


if __name__ == "__main__":
    main()
