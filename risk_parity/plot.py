"""画图：上面是净值，下面是名义仓位（V1 按资产；V2 按资产类别，另加一张趋势部分的仓位）。"""
import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from .engine import CLASS_ORDER, CLASSES, BacktestResult  # noqa: E402

plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei", "SimHei", "PingFang SC", "Heiti SC", "Noto Sans CJK SC",
    "Source Han Sans SC", "WenQuanYi Zen Hei", "Arial Unicode MS", "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

TEXT, TEXT2, GRID, AXIS, NAV = "#191919", "#666666", "#e6e6e6", "#bdbdbd", "#3d3d3d"
COLORS = {"CN_EQ": "#257de0", "BOND": "#f47230", "CN_COMM": "#00b894", "GOLD": "#f2a600"}
CLASS_COLORS = {"股票": "#257de0", "债券": "#f47230", "商品": "#00b894", "黄金": "#f2a600"}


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


def _subtitle(res: BacktestResult) -> str:
    p = res.params
    cov = f"指数加权协方差（半衰期 {p.halflife:g} 周）" if p.cov_method == "ewma" else f"{p.cov_window} 周等权协方差"
    tail = (f"目标波动 {p.target_vol:.0%}，{cov}，每周调仓，成本 {p.cost_bps:g}bp/换手，"
            f"现金 {p.cash_rate:.1%}；未计管理费")
    wt = "等风险贡献" if p.weighting == "erc" else "反波动率"
    if p.strategy == "v1":
        bond = "30年国债期货" if p.bond == "30y" else "10年国债期货"
        head = f"A股 / {bond} / 商品篮子 / 黄金，{wt}，"
        if p.trend_weight > 0:
            head += f"趋势权重 {p.trend_weight:g}，"
        return head + tail
    bond = "中美长期国债" if p.bond == "30y" else "中美10年国债"
    rule = f"风险平价（四类资产各 25% 风险预算，{wt}）"
    if p.trend_weight > 0:
        rule += f" + 趋势跟踪（{'/'.join(map(str, p.trend_lookbacks))} 周，权重 {p.trend_weight:g}）"
    return f"A股 / 美股 / 日股 / 印度股，{bond}，中国 / 全球商品，黄金\n{rule}\n{tail}"


def _lines(ax, frame, colors, labels, lw=2.0, gap=0.09):
    """画几条仓位线，行末标注最新值。gap：行末标签之间的最小间距（占纵轴范围的比例）。"""
    for c in frame.columns:
        ax.plot(frame.index, frame[c].values, color=colors[c], lw=lw, label=labels[c])
    lo, hi = frame.min().min(), frame.max().max()
    ends = _spread([frame[c].iloc[-1] for c in frame.columns], (hi - lo) * gap)
    dx = (frame.index[-1] - frame.index[0]) * 0.012
    for c, y in zip(frame.columns, ends):
        ax.text(frame.index[-1] + dx, y, f"{labels[c]} {frame[c].iloc[-1]:.2f}", va="center", color=TEXT,
                fontsize=9.5, clip_on=False)
    ax.legend(frameon=False, loc="upper left", ncol=len(frame.columns), fontsize=9, labelcolor=TEXT)
    if lo >= 0:
        ax.set_ylim(-0.05, hi * 1.25)
    else:
        span = hi - lo
        ax.set_ylim(lo - span * 0.05, hi + span * 0.3)
        ax.axhline(0, color=AXIS, lw=0.8)


def plot_backtest(res: BacktestResult, path: str, title: str = None):
    p = res.params
    v2 = p.strategy == "v2"
    panels = 3 if (v2 and p.trend_weight > 0) else 2
    ratios = [1.5, 1, 1][:panels]
    fig, axes = plt.subplots(panels, 1, figsize=(10, 7.8 if panels == 2 else 10), sharex=True,
                             gridspec_kw={"height_ratios": ratios})
    if v2:  # 说明文字有三行
        fig.subplots_adjust(left=0.07, right=0.84, top=0.80 if panels == 2 else 0.835, bottom=0.06, hspace=0.3)
        fig.text(0.07, 0.955, title or "风险平价回测", fontsize=14, color=TEXT, weight="bold")
        fig.text(0.07, 0.94, _subtitle(res), fontsize=8.8, color=TEXT2, va="top", linespacing=1.6)
    else:
        fig.subplots_adjust(left=0.07, right=0.84, top=0.85, bottom=0.07, hspace=0.25)
        fig.text(0.07, 0.95, title or "风险平价回测", fontsize=14, color=TEXT, weight="bold")
        fig.text(0.07, 0.905, _subtitle(res), fontsize=8.8, color=TEXT2)
    for ax in axes:
        _style(ax)

    a1 = axes[0]
    nav = res.nav
    a1.plot(nav.index, nav.values, color=NAV, lw=2)
    a1.annotate(f"{nav.iloc[-1]:.2f}", (nav.index[-1], nav.iloc[-1]), xytext=(6, 0),
                textcoords="offset points", va="center", color=TEXT, fontsize=10)
    a1.set_title("净值（建仓日 = 1）", loc="left", color=TEXT, fontsize=11, pad=8)

    if v2:
        def by_class(w):
            g = w.T.groupby(lambda a: CLASSES[a]).sum().T
            return g[[c for c in CLASS_ORDER if c in g]]
        names = {c: c for c in CLASS_ORDER}
        _lines(axes[1], by_class(res.weights), CLASS_COLORS, names, gap=0.11)
        axes[1].set_title("名义仓位·按资产类别加总（占净值，倍）", loc="left", color=TEXT, fontsize=11, pad=8)
        if panels == 3:
            _lines(axes[2], by_class(res.trend_weights), CLASS_COLORS, names, lw=1.4, gap=0.12)
            axes[2].set_title("其中趋势部分的仓位（可多可空，倍）", loc="left", color=TEXT, fontsize=11, pad=8)
    else:
        _lines(axes[1], res.weights, COLORS, res.labels)
        axes[1].set_title("名义仓位（占净值，倍）", loc="left", color=TEXT, fontsize=11, pad=8)
    axes[-1].xaxis.set_major_locator(mdates.YearLocator())
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
