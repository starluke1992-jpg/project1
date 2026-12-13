"""运行回测并生成报告。

用法：
  python run_backtest.py --data data --out output
  python run_backtest.py --data data --out output --start 2011-01-01 --sweep
  python run_backtest.py --data data --out output --benchmarks IF ES --mgmt-fee 0.02 --perf-fee 0.2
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
from mrep.data import load_data
from mrep.engines import Context
from mrep.metrics import corr_structure, deflated_sharpe, perf, smile, split_perf, yearly
from mrep.portfolio import run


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


PCT = ("年化收益CAGR", "年化波动", "最大回撤", "月度胜率", "滚动12月胜率", "滚动12月最差")


def sweep(md, base: Config, ctx: Context):
    """小规模参数扫描：看结果对"未披露参数"有多敏感，同时给 Deflated Sharpe 提供尝试次数。"""
    grid = {
        "a_lookbacks": [(21, 63, 126, 252), (63, 126, 252), (10, 21, 63)],
        "engine_target_mix": ["equal", "no_D", "no_B"],
        "d_overlay_on": [True, False],
        "buffer_risk": [0.001, 0.003, 0.006],
    }
    rows = []
    for lb, mix, ov, buf in itertools.product(*grid.values()):
        cfg = copy.deepcopy(base)
        cfg.a_lookbacks, cfg.d_overlay_on, cfg.buffer_risk = lb, ov, buf
        if mix == "no_D":
            cfg.engine_weights = {"A": 1 / 3, "B": 1 / 3, "C": 1 / 3, "D": 0.0}
        elif mix == "no_B":
            cfg.engine_weights = {"A": 1 / 3, "B": 0.0, "C": 1 / 3, "D": 1 / 3}
        res = run(md, cfg, ctx)
        p = perf(trim(res.ret), cfg.ann_factor)
        rows.append({"lookbacks": str(lb), "引擎组合": mix, "尾部保护": ov, "缓冲": buf,
                     "夏普": p.get("夏普(rf=0)", np.nan), "CAGR": p.get("年化收益CAGR", np.nan),
                     "最大回撤": p.get("最大回撤", np.nan)})
    return pd.DataFrame(rows)


def charts(res, out):
    ann = res.cfg.ann_factor
    fig, ax = plt.subplots(3, 1, figsize=(11, 11), sharex=True)
    nav = (1 + trim(res.ret)).cumprod()
    ax[0].semilogy(nav, label="Portfolio (net)", lw=1.6)
    for k in res.engine_ret:
        ax[0].semilogy((1 + trim(res.engine_ret[k])).cumprod(), label=f"Engine {k}", lw=0.9, alpha=0.8)
    ax[0].legend(); ax[0].set_title("NAV (log)"); ax[0].grid(alpha=0.3)
    ax[1].fill_between(nav.index, nav / nav.cummax() - 1, 0, color="tab:red", alpha=0.4)
    ax[1].set_title("Drawdown"); ax[1].grid(alpha=0.3)
    rv = trim(res.ret).rolling(ann).std() * np.sqrt(ann)
    ax[2].plot(rv, label="Rolling 1y realized vol"); ax[2].axhline(res.cfg.port_target_vol, ls="--", c="k")
    ax[2].legend(); ax[2].set_title("Realized volatility"); ax[2].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(out, "charts.png"), dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="output")
    ap.add_argument("--start"); ap.add_argument("--end")
    ap.add_argument("--benchmarks", nargs="*", default=[])
    ap.add_argument("--mgmt-fee", type=float, default=0.0)
    ap.add_argument("--perf-fee", type=float, default=0.0)
    ap.add_argument("--ann-factor", type=int, default=252)
    ap.add_argument("--sweep", action="store_true", help="跑参数敏感性扫描（54 组，较慢）")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    cfg = Config(benchmarks=tuple(a.benchmarks), mgmt_fee=a.mgmt_fee, perf_fee=a.perf_fee,
                 ann_factor=a.ann_factor)
    t0 = time.time()
    md = load_data(a.data, a.start, a.end)
    ctx = Context(md, cfg)
    res = run(md, cfg, ctx)
    ann = cfg.ann_factor
    port = trim(res.ret)

    L = ["# 同类近似版回测报告", "",
         f"- 数据：{md.returns.index[0].date()} ~ {md.returns.index[-1].date()}，{md.returns.shape[1]} 个品种",
         f"- 组合有效起点：{port.index[0].date()}；目标波动 {cfg.port_target_vol:.0%}；"
         f"执行：收盘信号、{cfg.exec_lag} 日后收盘成交；rf=0",
         f"- 费用：管理费 {cfg.mgmt_fee:.1%}，业绩报酬 {cfg.perf_fee:.0%}", ""]

    tbl = {"主组合": perf(port, ann)}
    for k in res.engine_ret:
        tbl[f"引擎{k}(单独,10%波动)"] = perf(trim(res.engine_ret[k]), ann)
    L += ["## 1. 全样本表现", "", fmt_table(pd.DataFrame(tbl).T, PCT), ""]

    L += ["## 2. 分段表现（检验是否依赖特定时期）", ""]
    seg = {"主组合": split_perf(port, cfg.split_dates, ann)}
    for k in res.engine_ret:
        seg[f"引擎{k}"] = split_perf(trim(res.engine_ret[k]), cfg.split_dates, ann)
    seg_df = pd.concat(seg)
    seg_df.index = [f"{a} {b}" for a, b in seg_df.index]
    L += [fmt_table(seg_df, PCT), ""]

    y = pd.DataFrame({"主组合": yearly(port), **{f"引擎{k}": yearly(trim(res.engine_ret[k])) for k in res.engine_ret}})
    L += ["## 3. 分年度收益", "", fmt_table(y, tuple(y.columns)), ""]

    cs = corr_structure(res.engine_ret.loc[port.index[0]:], ann)
    L += ["## 4. 引擎相关性与分散化", "", fmt_table(cs["corr"]), "",
          f"- 两两平均相关：{cs['avg_corr']:.3f}（原文 0.159）",
          f"- 特征值：{np.round(cs['eigen'], 3).tolist()}",
          f"- Meucci 有效独立押注数 N_eff：{cs['N_eff']:.2f} / {len(cs['corr'])}（原文 3.76）",
          f"- 等波动分散化比率 DR：{cs['DR']:.3f}（原文 1.645）", ""]

    yc = pd.DataFrame({
        **{f"{c}": res.class_contrib[c].groupby(res.class_contrib.index.year).sum() for c in res.class_contrib},
        "成本": -res.cost.groupby(res.cost.index.year).sum(),
        "费用": -res.fee.groupby(res.fee.index.year).sum()})
    yc.loc["合计(算术)"] = yc.sum()
    L += ["## 5. 资产大类收益归因（算术，与原文同口径）", "", fmt_table(yc, tuple(yc.columns)), ""]
    ec = res.engine_contrib.groupby(res.engine_contrib.index.year).sum()
    ec.loc["合计(算术)"] = ec.sum()
    L += ["## 6. 引擎收益贡献（算术，扣成本前）", "", fmt_table(ec, tuple(ec.columns)), ""]

    for b in cfg.benchmarks:
        if b in md.returns.columns:
            sm = smile(port, md.returns[b].loc[port.index[0]:])
            L += [f"## 7. 微笑曲线：按 {b} 月收益五分位", "", fmt_table(sm, ("bench", "port")), ""]

    n_trials = cfg.n_trials
    trial_std = cfg.trial_sr_std
    if a.sweep:
        sw = sweep(md, cfg, ctx)
        sw.to_csv(os.path.join(a.out, "sweep.csv"), index=False)
        n_trials = len(sw)
        trial_std = float(sw["夏普"].std())
        L += ["## 8. 参数敏感性扫描", "",
              f"- 共 {len(sw)} 组；夏普 中位数 {sw['夏普'].median():.2f}，"
              f"最低 {sw['夏普'].min():.2f}，最高 {sw['夏普'].max():.2f}，标准差 {trial_std:.2f}",
              "- 明细见 sweep.csv", ""]
    ds = deflated_sharpe(port, n_trials, trial_std, ann)
    L += ["## 9. 过拟合检验：Deflated Sharpe（Bailey & López de Prado 2014）", "",
          *[f"- {k}：{v:.3f}" if isinstance(v, float) else f"- {k}：{v}" for k, v in ds.items()],
          "- 解读：DSR < 0.95 时，不能排除结果只是多次尝试中的幸运者。", "",
          "## 说明", "",
          "- 引擎 A、C 按公开文献实现，还原度较高；B、D 原文几乎未披露，属合理猜测。",
          "- 尾部保护用期货近似，拿不到期权的真实凸性。",
          "- 合约整数手、保证金利息、跨境资金成本、冲击成本未建模。", ""]

    with open(os.path.join(a.out, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    pd.DataFrame({"portfolio": res.ret, "gross": res.gross_ret, "cost": res.cost, "fee": res.fee}) \
        .join(res.engine_ret.add_prefix("engine_")).to_csv(os.path.join(a.out, "daily_returns.csv"))
    res.positions.iloc[-1].rename("weight").to_frame().to_csv(os.path.join(a.out, "latest_positions.csv"))
    charts(res, a.out)
    print(f"完成，用时 {time.time() - t0:.0f}s，报告：{os.path.join(a.out, 'report.md')}")


if __name__ == "__main__":
    main()
