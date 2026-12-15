"""画图：上面是净值，下面是各资产名义仓位。"""
import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from .engine import ASSETS, LABELS, BacktestResult  # noqa: E402

plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei", "SimHei", "PingFang SC", "Heiti SC", "Noto Sans CJK SC",
    "Source Han Sans SC", "WenQuanYi Zen Hei", "Arial Unicode MS", "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

TEXT, TEXT2, GRID, AXIS, NAV = "#191919", "#666666", "#e6e6e6", "#bdbdbd", "#3d3d3d"
COLORS = {"CN_EQ": "#257de0", "BOND": "#f47230", "CN_COMM": "#00b894", "GOLD": "#f2a600"}


def _style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=TEXT2, length=0)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def _spread(values, gap):
    """把行末标签的纵坐标拉开至少 gap，避免重叠。"""
    order = sorted(range(len(values)), key=lambda i: values[i])
    pos = list(values)
    for a, b in zip(order, order[1:]):
        if pos[b] - pos[a] < gap:
            pos[b] = pos[a] + gap
    return pos


def plot_backtest(res: BacktestResult, path: str, title: str = None):
    p = res.params
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 7.8), sharex=True, gridspec_kw={"height_ratios": [1.5, 1]})
    fig.subplots_adjust(left=0.07, right=0.84, top=0.85, bottom=0.07, hspace=0.25)
    fig.text(0.07, 0.95, title or "中国四资产风险平价（V1）回测", fontsize=14, color=TEXT, weight="bold")
    bond = "30年国债期货" if p.bond == "30y" else "10年国债期货"
    cov = f"指数加权协方差（半衰期 {p.halflife:g} 周）" if p.cov_method == "ewma" else f"{p.cov_window} 周等权协方差"
    fig.text(0.07, 0.905,
             f"A股 / {bond} / 商品篮子 / 黄金，{'等风险贡献' if p.weighting == 'erc' else '反波动率'}，"
             f"目标波动 {p.target_vol:.0%}，{cov}，每周调仓，成本 {p.cost_bps:g}bp/换手，"
             f"现金 {p.cash_rate:.1%}；未计管理费",
             fontsize=8.8, color=TEXT2)
    for ax in (a1, a2):
        _style(ax)

    nav = res.nav
    a1.plot(nav.index, nav.values, color=NAV, lw=2)
    a1.annotate(f"{nav.iloc[-1]:.2f}", (nav.index[-1], nav.iloc[-1]), xytext=(6, 0),
                textcoords="offset points", va="center", color=TEXT, fontsize=10)
    a1.set_title("净值（建仓日 = 1）", loc="left", color=TEXT, fontsize=11, pad=8)

    w = res.weights
    for a in ASSETS:
        a2.plot(w.index, w[a].values, color=COLORS[a], lw=2, label=LABELS[a])
    lo, hi = w.min().min(), w.max().max()
    ends = _spread([w[a].iloc[-1] for a in ASSETS], (hi - lo) * 0.09)
    dx = (w.index[-1] - w.index[0]) * 0.012
    for a, y in zip(ASSETS, ends):
        a2.text(w.index[-1] + dx, y, f"{LABELS[a]} {w[a].iloc[-1]:.2f}", va="center", color=TEXT,
                fontsize=9.5, clip_on=False)
    a2.set_title("名义仓位（占净值，倍）", loc="left", color=TEXT, fontsize=11, pad=8)
    a2.legend(frameon=False, loc="upper left", ncol=4, fontsize=9, labelcolor=TEXT)
    a2.set_ylim(min(0, lo) - 0.05, hi * 1.25)
    a2.xaxis.set_major_locator(mdates.YearLocator())
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
