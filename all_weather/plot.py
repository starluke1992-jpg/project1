"""净值、回撤、全天候权重三联图。"""
import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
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
