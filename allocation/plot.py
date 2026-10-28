"""净值和回撤图，灰色区域是股票的大幅下跌段（前高 → 低点）。"""
import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, PercentFormatter  # noqa: E402

plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei", "SimHei", "PingFang SC", "Heiti SC", "Noto Sans CJK SC",
    "Source Han Sans SC", "WenQuanYi Zen Hei", "Arial Unicode MS", "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

SURFACE, GRID, AXIS, BAND = "#fcfcfb", "#e1e0d9", "#c3c2b7", "#efeee9"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
# 三个组合用彩色，股票作为参照用灰色
COLORS = {"风险平价": "#2a78d6", "固定权重": "#eb6834", "股债60/40": "#1baf7a", "股票": MUTED}


def _style(ax, episodes):
    ax.set_facecolor(SURFACE)
    for e in episodes.itertuples():
        ax.axvspan(e.peak, e.trough, color=BAND, linewidth=0, zorder=0)
    ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(colors=AXIS, labelcolor=INK2, labelsize=9, length=0, pad=6)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)


def _end_labels(ax, navs, cols):
    """线尾标注名称和最终净值；数值太近时错开，用细线连回线尾。"""
    last = navs.index[-1]
    y = np.log10(navs[cols].iloc[-1].to_numpy())
    lo, hi = np.log10(ax.get_ylim())
    gap = (hi - lo) * 0.045
    order = np.argsort(y)
    placed = y.copy()
    for k in range(1, len(order)):
        placed[order[k]] = max(placed[order[k]], placed[order[k - 1]] + gap)
    x_text = last + (navs.index[-1] - navs.index[0]) * 0.03
    for i, c in enumerate(cols):
        ax.plot([last], [10 ** y[i]], "o", color=COLORS[c], markersize=4.5,
                markeredgecolor=SURFACE, markeredgewidth=1, zorder=4)
        ax.annotate(f"{c}  {10 ** y[i]:.2f}", xy=(last, 10 ** y[i]), xytext=(x_text, 10 ** placed[i]),
                    textcoords="data", va="center", fontsize=9, color=INK2, annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color=AXIS, linewidth=0.5, shrinkA=0, shrinkB=4))


def plot_allocation(navs, episodes, path, subtitle="", threshold=0.2):
    cols = [c for c in COLORS if c in navs]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7.6), sharex=True, facecolor=SURFACE,
                                   gridspec_kw={"height_ratios": [3, 2], "hspace": 0.12})
    for ax in (ax1, ax2):
        _style(ax, episodes)
    dd = navs[cols] / navs[cols].cummax() - 1
    for c in reversed(cols):  # 股票画在最底下
        style = dict(color=COLORS[c], linewidth=1.0, solid_capstyle="round", solid_joinstyle="round")
        ax1.plot(navs.index, navs[c], label=c, **style)
        ax2.plot(dd.index, dd[c], **style)

    ax1.set_yscale("log")
    lo, hi = navs[cols].min().min(), navs[cols].max().max()
    ticks = [t for t in (0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8, 12, 16) if lo / 1.1 <= t <= hi * 1.1]
    ax1.yaxis.set_major_locator(FixedLocator(ticks))
    ax1.yaxis.set_minor_locator(FixedLocator([]))
    ax1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax1.set_ylim(lo / 1.1, hi * 1.1)
    ax1.set_xlim(navs.index[0], navs.index[-1] + (navs.index[-1] - navs.index[0]) * 0.16)
    _end_labels(ax1, navs, cols)
    ax1.legend(*[list(reversed(x)) for x in ax1.get_legend_handles_labels()], loc="lower right",
               bbox_to_anchor=(1, 1), ncol=len(cols), frameon=False, fontsize=9, labelcolor=INK2,
               handlelength=1.6, borderaxespad=0.3)
    ax1.set_title("净值（对数坐标，起点为 1）" + (f"　{subtitle}" if subtitle else ""),
                  loc="left", fontsize=11, color=INK, pad=10)

    ax2.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax2.set_title(f"回撤（灰色区域：沪深300 从前高下跌超过 {threshold:.0%} 的区间）", loc="left", fontsize=11, color=INK, pad=8)
    fig.savefig(path, dpi=144, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
