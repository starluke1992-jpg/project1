"""净值、回撤、全天候权重三联图。"""
import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei", "SimHei", "PingFang SC", "Heiti SC", "Noto Sans CJK SC",
    "Source Han Sans SC", "WenQuanYi Zen Hei", "Arial Unicode MS", "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

# 全天候用红色系强调，对照组合用其他颜色
EMPHASIS = ["#c0392b", "#7b1f16"]
MUTED = ["#2e86c1", "#27ae60", "#8e44ad", "#d68910", "#7f8c8d"]
AREA = ["#1f4e79", "#2e86c1", "#85c1e9", "#7b241c", "#c0392b", "#f1948a",
        "#b9770e", "#f4d03f", "#1e8449", "#82e0aa"]


def plot_results(results: dict, names: dict, path: str, title: str = "", weights_of: str = "全天候"):
    fig, (ax_nav, ax_dd, ax_w) = plt.subplots(
        3, 1, figsize=(12, 11), sharex=True, gridspec_kw={"height_ratios": [3, 1.3, 2]})
    muted, emphasis = iter(MUTED), iter(EMPHASIS)
    for name, res in results.items():
        strong = name.startswith("全天候")
        color = next(emphasis) if strong else next(muted)
        width = 2.0 if strong else 1.2
        ax_nav.plot(res.nav.index, res.nav, color=color, lw=width, label=name)
        ax_dd.plot(res.nav.index, res.nav / res.nav.cummax() - 1, color=color, lw=width * 0.7)
    ax_nav.set_yscale("log")
    ax_nav.set_ylabel("净值（对数坐标）")
    ax_nav.legend(loc="upper left", frameon=False, ncol=2)
    ax_nav.set_title(title, loc="left", fontsize=13)
    ax_dd.set_ylabel("回撤")
    ax_dd.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))

    if weights_of in results:
        res = results[weights_of]
        w = res.weights.reindex(res.nav.index).ffill()
        w = w.loc[:, w.max() > 0]
        labels = [names.get(c, c) for c in w.columns]
        ax_w.stackplot(w.index, w.T.values, labels=labels, colors=AREA[: len(labels)], alpha=0.9)
        ax_w.set_ylim(0, 1)
        ax_w.set_ylabel(f"{weights_of} 权重")
        ax_w.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax_w.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=9)

    for ax in (ax_nav, ax_dd, ax_w):
        ax.grid(alpha=0.3, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


CLASS_COLORS = {"股票": "#2e86c1", "名义国债": "#c0392b", "通胀挂钩债": "#f1948a", "黄金": "#b9770e",
                "商品": "#f4d03f", "现金": "#82e0aa", "残差（选择/择时/费用/噪音）": "#7f8c8d"}


def plot_allw(daily: pd.DataFrame, rolling: pd.DataFrame, contrib: pd.DataFrame, path: str,
              official: pd.DataFrame | None = None):
    """ALLW：累计收益对比、滚动估计的有效敞口（叠加官方公布值）、分年度收益归因。"""
    fig = plt.figure(figsize=(12, 11))
    gs = fig.add_gridspec(3, 1, height_ratios=[2.2, 2, 2])
    ax_cum, ax_exp, ax_att = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])

    colors = iter(["#7b1f16", "#c0392b", "#2e86c1", "#27ae60"])
    for name in daily.columns:
        strong = name == "ALLW"
        ax_cum.plot(daily.index, (1 + daily[name]).cumprod() - 1, color=next(colors),
                    lw=2.2 if strong else 1.3, label=name)
    ax_cum.axhline(0, color="#999", lw=0.6)
    ax_cum.set_title("ALLW 累计收益与同期对照", loc="left", fontsize=12)
    ax_cum.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax_cum.legend(loc="upper left", frameon=False)

    cols = [c for c in rolling.columns if rolling[c].max() > 0]
    ax_exp.stackplot(rolling.index, rolling[cols].T.values, labels=cols,
                     colors=[CLASS_COLORS[c] for c in cols], alpha=0.9)
    if official is not None:
        # 官方公布值按同样的堆叠顺序画成各层上沿的点
        stacked = official.reindex(cols).fillna(0.0).cumsum()
        for c in cols:
            ax_exp.scatter(stacked.columns, stacked.loc[c], color=CLASS_COLORS[c], edgecolor="black",
                           zorder=4, s=36, marker="o")
        ax_exp.scatter([], [], color="white", edgecolor="black", marker="o", label="官方公布（各层上沿）")
    ax_exp.set_title("滚动 126 个交易日估计的有效名义敞口（合计即总杠杆）", loc="left", fontsize=12)
    ax_exp.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax_exp.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False)
    ax_exp.set_xlim(daily.index[0], daily.index[-1])

    periods = list(contrib.columns)
    x = np.arange(len(periods))
    pos_base, neg_base = np.zeros(len(periods)), np.zeros(len(periods))
    for src in contrib.index:
        vals = contrib.loc[src].to_numpy(dtype=float)
        base = np.where(vals >= 0, pos_base, neg_base)
        ax_att.bar(x, vals, 0.5, bottom=base, color=CLASS_COLORS.get(src, "#555"), label=src)
        pos_base += np.where(vals >= 0, vals, 0)
        neg_base += np.where(vals < 0, vals, 0)
    totals = contrib.sum()
    ax_att.scatter(x, totals, color="black", zorder=3, marker="D", s=30, label="ALLW 总收益")
    for xi, t in zip(x, totals):
        ax_att.annotate(f"{t:+.1%}", (xi, t), xytext=(18, 0), textcoords="offset points", va="center")
    ax_att.axhline(0, color="#999", lw=0.6)
    ax_att.set_xticks(x, periods)
    ax_att.set_title("分年度收益归因", loc="left", fontsize=12)
    ax_att.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax_att.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False)

    for ax in (ax_cum, ax_exp, ax_att):
        ax.grid(alpha=0.3, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
