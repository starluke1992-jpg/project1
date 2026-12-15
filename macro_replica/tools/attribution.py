"""收益归因：收益主要来自哪些资产，各用了多少杠杆。

用法（与 run_backtest.py 相同的配置参数）：
    python tools/attribution.py --data data_real --out results_real/vol16 --start 2008-01-01 \\
        --max-leverage 16 --vol-horizon 1 --window 2020-07-31 2026-12-04 --window 2009-01-01 2026-12-11

口径：
  - 毛贡献：前一日收盘持仓 × 当日收益。逐日逐品种相加，严格等于组合毛收益
  - 成本：实际成交名义 × 单边成本 + 持仓名义 × 展期成本，逐品种拆分，严格等于组合成本
  - 复利贡献：Carino 链接。各项之和等于区间的复利总收益
  - 名义杠杆：|持仓| / 净值，多空都按正数计；净敞口带符号（正 = 净多）
  - 风险占比：Euler 风险贡献 w_i(Σw)_i / w'Σw 的时间平均，用事前协方差（每 5 个交易日取一次）
  - 引擎：各引擎缩放后的目标仓位（轧差、缓冲之前）。与实际持仓的差额计为"执行偏差（缓冲/漂移）"
输出：<out>/attribution.md、<out>/attribution_<起>_<止>.csv（逐品种明细）
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from mrep.config import Config  # noqa: E402
from mrep.data import load_data  # noqa: E402
from mrep.engines import Context  # noqa: E402
from mrep.metrics import carino  # noqa: E402
from mrep.portfolio import _cost_rates, run  # noqa: E402

GROUP_ORDER = ["国内国债", "海外国债", "国内股指", "海外股指", "国内商品", "海外商品", "国内黄金", "海外黄金", "外汇", "期权"]
ENGINE_NAMES = {"A": "A 动量+期限结构", "B": "B 中国在岸", "C": "C 风险平价", "D": "D 领先滞后",
                "D_overlay": "D 尾部保护层"}


def names() -> dict:
    try:
        import fetch_real_data as F
        out = {s: v[5] for s, v in F.GLOBAL.items()}
        out.update({s: v[4] for s, v in F.CN.items()})
        return out
    except Exception:          # 数据不是用 fetch_real_data 生成的
        return {}


def group_of(u: pd.DataFrame) -> pd.Series:
    cn = u["region"].str.upper() == "CN"
    lab = {"bond": ("国内国债", "海外国债"), "equity": ("国内股指", "海外股指"),
           "commodity": ("国内商品", "海外商品"), "gold": ("国内黄金", "海外黄金"), "fx": ("外汇", "外汇")}
    return pd.Series([lab[c][0] if n else lab[c][1] for c, n in zip(u["asset_class"], cn)], index=u.index)


def per_asset(res, md, cfg):
    """逐品种的毛贡献、成本；并核对与组合总数一致。"""
    pos = res.positions
    R = md.returns
    prev = pos.shift(1).fillna(0.0)
    gross = prev * R
    if cfg.weight_drift:
        drifted = prev * (1 + R) / (1 + gross.sum(axis=1)).values[:, None]
    else:
        drifted = prev
    traded = (pos - drifted).abs()
    rate, rolls = _cost_rates(md, cfg)
    cost = traded * rate + pos.abs() * (rate * 2 * rolls / cfg.ann_factor)
    if res.option_ret is not None and (res.option_ret != 0).any():
        gross["期权"] = res.option_ret
        cost["期权"] = res.option_cost
    err_g = (gross.sum(axis=1) - res.gross_ret).abs().max()
    err_c = (cost.sum(axis=1) - res.cost).abs().max()
    assert err_g < 1e-9 and err_c < 1e-9, f"归因与组合不一致：毛收益误差 {err_g:.2e}，成本误差 {err_c:.2e}"
    return gross, cost


def risk_share(res, ctx, a, b, every=5):
    pos = res.positions.loc[a:b]
    idx = pos.index[::every]
    loc = ctx.cov.index.get_indexer(idx)
    W = pos.loc[idx].values
    SW = np.einsum("tij,tj->ti", ctx.cov.covs[loc], W.astype(np.float32)).astype(np.float64)
    rc = W * SW
    tot = rc.sum(axis=1)
    ok = tot > 0
    share = rc[ok] / tot[ok][:, None]
    return pd.Series(share.mean(axis=0), index=pos.columns)


def window_tables(res, md, ctx, cfg, gross, cost, a, b, nm):
    ann = cfg.ann_factor
    u = md.universe
    grp = group_of(u)
    if "期权" in gross.columns:
        grp["期权"] = "期权"
    g, c = gross.loc[a:b], cost.loc[a:b]
    net = g - c
    total = res.ret.loc[a:b]
    if (res.fee.loc[a:b] != 0).any():
        net["费用"] = -res.fee.loc[a:b]
        grp["费用"] = "费用"
    years = len(total) / ann
    comp_total = float((1 + total).prod() - 1)
    car = carino(net, total)
    pos = res.positions.loc[a:b]
    rs = risk_share(res, ctx, a, b).reindex(net.columns).fillna(0.0)

    lev = pos.abs().mean().reindex(net.columns).fillna(0.0)
    expo = pos.mean().reindex(net.columns).fillna(0.0)
    asset = pd.DataFrame({
        "名称": [nm.get(s, s) for s in net.columns],
        "组": grp.reindex(net.columns).values,
        "年化毛贡献": g.mean().reindex(net.columns).fillna(0.0) * ann,
        "年化成本": c.mean().reindex(net.columns).fillna(0.0) * ann,
        "年化净贡献": net.mean() * ann,
        "复利贡献": car,
        "平均名义杠杆": lev,
        "平均净敞口": expo,
        "做多时间": (pos > 1e-9).mean().reindex(net.columns).fillna(0.0),
        "做空时间": (pos < -1e-9).mean().reindex(net.columns).fillna(0.0),
        "风险占比": rs,
    }, index=net.columns)
    asset["每倍杠杆年化净贡献"] = asset["年化净贡献"] / asset["平均名义杠杆"].where(asset["平均名义杠杆"] > 1e-6)

    # 资产组（组内杠杆可直接相加；净敞口相加只有方向意义）
    num = ["年化毛贡献", "年化成本", "年化净贡献", "复利贡献", "平均名义杠杆", "风险占比"]
    G = asset.groupby("组")[num].sum()
    G = G.reindex([x for x in GROUP_ORDER + ["费用"] if x in G.index])
    G["收益占比"] = G["复利贡献"] / comp_total
    G["每倍杠杆年化净贡献"] = G["年化净贡献"] / G["平均名义杠杆"].where(G["平均名义杠杆"] > 1e-6)
    G["品种数"] = asset.groupby("组").size().reindex(G.index)
    G.loc["合计"] = [g.sum(axis=1).mean() * ann, c.sum(axis=1).mean() * ann, net.sum(axis=1).mean() * ann,
                    car.sum(), pos.abs().sum(axis=1).mean(), rs.sum(), car.sum() / comp_total,
                    net.sum(axis=1).mean() * ann / pos.abs().sum(axis=1).mean(), len(asset)]

    # 多空拆分
    R = md.returns.loc[a:b]
    prev = res.positions.shift(1).fillna(0.0).loc[a:b]
    longs = (prev.clip(lower=0) * R).mean() * ann
    shorts = (prev.clip(upper=0) * R).mean() * ann
    LS = pd.DataFrame({"多头毛贡献": longs.groupby(grp.reindex(longs.index)).sum(),
                       "空头毛贡献": shorts.groupby(grp.reindex(shorts.index)).sum(),
                       "平均多头杠杆": pos.clip(lower=0).mean().groupby(grp.reindex(pos.columns)).sum(),
                       "平均空头杠杆": (-pos.clip(upper=0)).mean().groupby(grp.reindex(pos.columns)).sum()})
    LS = LS.reindex([x for x in GROUP_ORDER if x in LS.index])
    LS.loc["合计"] = LS.sum()

    # 引擎：目标仓位口径
    lag = cfg.exec_lag + 1
    E, EL, EG, ELG = {}, {}, {}, {}
    for k, tgt in (res.engine_target or {}).items():
        t = tgt.reindex(columns=md.returns.columns).fillna(0.0)
        contrib = (t.shift(lag).fillna(0.0) * md.returns).loc[a:b]
        tw = t.loc[a:b]
        lab = ENGINE_NAMES.get(k, k)
        E[lab] = contrib.sum(axis=1).mean() * ann
        EL[lab] = tw.abs().sum(axis=1).mean()
        EG[lab] = (contrib.mean() * ann).groupby(grp.reindex(contrib.columns)).sum()
        ELG[lab] = tw.abs().mean().groupby(grp.reindex(tw.columns)).sum()
    eng = pd.DataFrame({"年化毛贡献": pd.Series(E), "平均名义杠杆（轧差前）": pd.Series(EL)})
    if len(eng):
        resid = g.sum(axis=1).mean() * ann - eng["年化毛贡献"].sum()
        eng.loc["执行偏差（缓冲/漂移）"] = [resid, np.nan]
        eng.loc["成本"] = [-c.sum(axis=1).mean() * ann, np.nan]
        eng.loc["合计（净）"] = [net.sum(axis=1).mean() * ann, pos.abs().sum(axis=1).mean()]
    order = [x for x in GROUP_ORDER if x in grp.values]
    EG = pd.DataFrame(EG).reindex(order).T if EG else None
    ELG = pd.DataFrame(ELG).reindex(order).T if ELG else None

    # 分年度（算术，净贡献）
    Y = net.T.groupby(grp.reindex(net.columns)).sum().T
    Y = Y.groupby(Y.index.year).sum().reindex(columns=[x for x in GROUP_ORDER + ["费用"] if x in Y.columns])
    Y["组合（复利）"] = (1 + total).groupby(total.index.year).prod() - 1

    return dict(asset=asset, group=G, ls=LS, eng=eng, eng_grp=EG, eng_lev=ELG, yearly=Y,
                comp_total=comp_total, years=years, total=total,
                lev_total=pos.abs().sum(axis=1), vol=total.std() * np.sqrt(ann))


def pct(x, d=1):
    return "" if pd.isna(x) else f"{x * 100:.{d}f}%"


def num(x, d=2):
    return "" if pd.isna(x) else f"{x:.{d}f}"


def md_table(df, fmts, index_name=""):
    cols = list(df.columns)
    lines = ["| " + index_name + " | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for i, r in df.iterrows():
        cells = [fmts.get(c, num)(r[c]) if not isinstance(r[c], str) else r[c] for c in cols]
        lines.append(f"| {i} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def section(T, a, b):
    L = []
    G = T["group"]
    L += [f"## {a} ~ {b}（{T['years']:.1f} 年）", "",
          f"区间复利总收益 {T['comp_total']:.1%}，年化波动 {T['vol']:.1%}；"
          f"平均名义杠杆 {T['lev_total'].mean():.2f} 倍（中位数 {T['lev_total'].median():.2f}，最高 {T['lev_total'].max():.2f}）。", "",
          "### 1. 按资产组", "",
          md_table(G[["年化净贡献", "收益占比", "平均名义杠杆", "风险占比", "每倍杠杆年化净贡献", "年化毛贡献", "年化成本", "品种数"]],
                   {"年化净贡献": pct, "收益占比": lambda x: pct(x, 0), "平均名义杠杆": lambda x: num(x, 2) + " 倍",
                    "风险占比": lambda x: pct(x, 0), "每倍杠杆年化净贡献": pct, "年化毛贡献": pct, "年化成本": pct,
                    "品种数": lambda x: f"{x:.0f}"}, "资产组"), "",
          "- 收益占比：Carino 复利贡献 / 区间总收益；风险占比：事前协方差下的 Euler 风险贡献",
          "- 每倍杠杆年化净贡献 = 年化净贡献 / 平均名义杠杆，衡量名义敞口的使用效率", ""]
    LS = T["ls"]
    L += ["### 2. 多头与空头", "",
          md_table(LS, {c: pct for c in ["多头毛贡献", "空头毛贡献"]} |
                   {c: (lambda x: num(x, 2) + " 倍") for c in ["平均多头杠杆", "平均空头杠杆"]}, "资产组"), ""]
    if len(T["eng"]):
        L += ["### 3. 按引擎", "", md_table(T["eng"], {"年化毛贡献": pct,
                                                     "平均名义杠杆（轧差前）": lambda x: "" if pd.isna(x) else num(x, 2) + " 倍"}, "引擎"), "",
              "引擎贡献按各引擎缩放后的目标仓位计算；各引擎名义杠杆相加大于组合实际杠杆，差额是同一品种多空轧差抵消的部分。", "",
              "**引擎 × 资产组：年化毛贡献**", "",
              md_table(T["eng_grp"], {c: pct for c in T["eng_grp"].columns}, "引擎"), "",
              "**引擎 × 资产组：平均名义杠杆（倍，轧差前）**", "",
              md_table(T["eng_lev"], {c: (lambda x: num(x, 2)) for c in T["eng_lev"].columns}, "引擎"), ""]
    A = T["asset"].sort_values("年化净贡献", ascending=False)
    cols = ["名称", "组", "年化净贡献", "平均名义杠杆", "平均净敞口", "做多时间", "做空时间", "风险占比", "每倍杠杆年化净贡献"]
    f = {"年化净贡献": pct, "平均名义杠杆": lambda x: num(x, 2), "平均净敞口": lambda x: f"{x:+.2f}",
         "做多时间": lambda x: pct(x, 0), "做空时间": lambda x: pct(x, 0), "风险占比": lambda x: pct(x, 1),
         "每倍杠杆年化净贡献": pct}
    L += ["### 4. 贡献最大的 15 个品种", "", md_table(A[cols].head(15), f, "代码"), "",
          "### 5. 拖累最大的 10 个品种", "", md_table(A[cols].tail(10).iloc[::-1], f, "代码"), "",
          "### 6. 分年度净贡献（算术，按资产组）", "",
          md_table(T["yearly"], {c: pct for c in T["yearly"].columns}, "年份"), ""]
    return L


def plot(tables, path):
    """每个区间一行、三个面板：收益占比、名义杠杆占比、风险占比（同一资产组顺序，单一色相，数值直接标注）。"""
    import matplotlib
    matplotlib.use("Agg")
    import logging
    import matplotlib.pyplot as plt
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    BAR, TEXT, TEXT2, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"
    n = len(tables)
    fig, axes = plt.subplots(n, 3, figsize=(13, 3.9 * n), squeeze=False, sharey="row")
    for row, (label, T) in enumerate(tables):
        G = T["group"].drop(index=[x for x in ("合计", "费用") if x in T["group"].index])
        groups = list(G.index)
        tot_lev = T["group"].loc["合计", "平均名义杠杆"]
        panels = [("收益占比（复利贡献）", G["收益占比"], None),
                  ("名义杠杆占比", G["平均名义杠杆"] / tot_lev, G["平均名义杠杆"]),
                  ("风险占比（Euler）", G["风险占比"], None)]
        y = np.arange(len(groups))[::-1]
        lo = min(0.0, min(float(v.min()) for _, v, _ in panels))
        hi = max(float(v.max()) for _, v, _ in panels)
        for col, (title, v, lev) in enumerate(panels):
            ax = axes[row, col]
            ax.barh(y, v.values, height=0.55, color=BAR, zorder=2)
            ax.axvline(0, color=TEXT2, lw=0.8, zorder=3)
            ax.set_xlim(lo - 0.12 * (hi - lo) if lo < 0 else 0, hi * 1.32)
            ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
            ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
            for sp in ("top", "right", "left"):
                ax.spines[sp].set_visible(False)
            ax.spines["bottom"].set_color(GRID)
            ax.tick_params(colors=TEXT2, length=0, labelsize=9)
            for yi, val, g in zip(y, v.values, groups):
                txt = f"{val:.0%}" + (f"（{lev[g]:.1f}倍）" if lev is not None else "")
                ax.text(val + (0.01 if val >= 0 else -0.01) * (hi - lo), yi, txt, va="center",
                        ha="left" if val >= 0 else "right", fontsize=8.5, color=TEXT)
            ax.set_title(title if row == 0 else "", fontsize=11, color=TEXT, loc="left")
        axes[row, 0].set_yticks(y, groups, fontsize=10, color=TEXT)
        axes[row, 0].set_ylabel(label, fontsize=10, color=TEXT2)
    fig.suptitle("收益来自哪里、用了多少杠杆（按资产组）", fontsize=13, color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=144)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start"); ap.add_argument("--end")
    ap.add_argument("--original", action="store_true")
    ap.add_argument("--hedge", choices=["futures", "put"])
    ap.add_argument("--max-leverage", type=float)
    ap.add_argument("--vol-horizon", type=int)
    ap.add_argument("--window", nargs=2, action="append", metavar=("START", "END"))
    a = ap.parse_args()
    cfg = Config.original() if a.original else Config()
    if a.hedge:
        cfg.d_hedge_instrument = a.hedge
    if a.max_leverage:
        cfg.max_gross_leverage = a.max_leverage
    if a.vol_horizon:
        cfg.vol_feedback_horizon = a.vol_horizon
    md = load_data(a.data, a.start, a.end)
    ctx = Context(md, cfg)
    res = run(md, cfg, ctx, standalone=False)
    gross, cost = per_asset(res, md, cfg)
    nm = names()
    first = res.ret.ne(0).idxmax()
    windows = a.window or [(str(first.date()), str(res.ret.index[-1].date()))]
    os.makedirs(a.out, exist_ok=True)
    L = ["# 收益归因：收益来自哪些资产、各用多少杠杆", "",
         f"- 配置：{'原版' if a.original else '改进版'}；目标波动 {cfg.port_target_vol:.0%}；名义杠杆上限 {cfg.max_gross_leverage:g} 倍；"
         f"波动校准 {cfg.vol_feedback_horizon} 日口径；尾部保护 {cfg.d_hedge_instrument}",
         f"- 数据：`{a.data}`，{md.returns.shape[1]} 个品种；组合有效起点 {first.date()}",
         "- 口径见 `tools/attribution.py` 文件头。逐日逐品种的毛贡献与成本已核对，与组合收益严格一致。", ""]
    figs = []
    for s, e in windows:
        s = max(pd.Timestamp(s), first)
        T = window_tables(res, md, ctx, cfg, gross, cost, s, e, nm)
        L += section(T, s.date(), e)
        figs.append((f"{s.date()} ~ {e}", T))
        T["asset"].sort_values("年化净贡献", ascending=False).to_csv(
            os.path.join(a.out, f"attribution_{s.date()}_{e}.csv"), float_format="%.6f", encoding="utf-8-sig")
    plot(figs, os.path.join(a.out, "attribution.png"))
    L[6:6] = ["![按资产组的收益、杠杆、风险占比](attribution.png)", ""]
    open(os.path.join(a.out, "attribution.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print(f"完成：{os.path.join(a.out, 'attribution.md')}")


if __name__ == "__main__":
    main()
