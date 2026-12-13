"""方案 A 的评估模块 1–5，组装成一份 Markdown 报告。

  1. 趋势过滤检验：有无过滤对比、空仓期收益、交易统计（胜率/赔率/盈亏比）、随机择时基准
  2. 捕获率与市场环境
  3. 收益归因：逐步叠加 + 按资产拆
  4. 压力情景：历史危机窗口、集中度、假设冲击
  5. 复制度检验：和一条外部目标净值比较（需要提供目标文件）

研究纪律：所有统计只用评估区间（默认开发期 2011–2018）内的数据；历史情景只取落在区间内的窗口；
目标净值不在区间内时，复制度检验跳过，等规则冻结后和留出期一起运行。
"""
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from allocation.backtest import month_ends, run_backtest
from allocation.strategies import RPConfig, plan_a_strategies, risk_parity

from . import attribution, capture, replication, stress, trend_eval
from .metrics import comparison_table, period_slice
from .report import md_table

EW, SF, STATIC = "等权", "股六债四", "静态风险平价"
V1, NEG = "方案A v1（均线+动量过滤）", "挑战者：负向趋势因子（近似）"
PURE, PURE_NC, STATIC_NC, V1_NC = ("纯两层风险平价", "纯两层风险平价（不计成本）",
                                   "静态风险平价（不计成本）", "方案A v1（不计成本）")
PERIOD_NAMES = {"dev": "开发期", "holdout": "留出期", "full": "全样本"}


# ---------- 格式化 ----------

def _pct(v, digits=2):
    return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{digits}%}"


def _num(v, digits=2):
    return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{digits}f}"


def _fmt(df: pd.DataFrame, pct=(), num=(), integer=()) -> pd.DataFrame:
    out = df.copy().astype(object)
    for c in out.columns:
        if c in pct:
            out[c] = df[c].map(_pct)
        elif c in num:
            out[c] = df[c].map(_num)
        elif c in integer:
            out[c] = df[c].map(lambda v: "—" if pd.isna(v) else f"{int(v)}")
    return out


# ---------- 回测 ----------

def run_variants(panel, costs: pd.Series) -> dict:
    """方案 A 的全部策略，加上归因要用的几个诊断版本（不参与策略选择，不登记试验）。"""
    dates = month_ends(panel.total.index)
    specs = {name: (fn, costs) for name, (fn, _) in plan_a_strategies(panel.classes, panel.assets).items()}
    pure = RPConfig(target_vol=10.0, asset_cap=1.0)        # 不设上限、不做波动率缩放
    specs[PURE] = (risk_parity(panel.classes, pure), costs)
    specs[PURE_NC] = (risk_parity(panel.classes, pure), 0.0)
    specs[STATIC_NC] = (risk_parity(panel.classes, RPConfig()), 0.0)
    specs[V1_NC] = (risk_parity(panel.classes, RPConfig(trend="ma_mom")), 0.0)
    return {name: run_backtest(panel.excess, panel.cash, fn, dates, name=name, cost_bps=c,
                               band_abs=0.01, funded=True)
            for name, (fn, c) in specs.items()}


# ---------- 各节 ----------

TRADE_PCT = ("胜率", "每笔期望")
TRADE_NUM = ("赔率", "盈亏比", "盈利笔持有天数", "亏损笔持有天数")


def _trade_rows(trades_by_asset: dict, classes: dict, col: str) -> pd.DataFrame:
    rows = {a: trend_eval.trade_stats(t, col) for a, t in trades_by_asset.items()}
    nonempty = [t for t in trades_by_asset.values() if len(t)]
    for cls in sorted({classes[a] for a in trades_by_asset}):
        ts = [t for a, t in trades_by_asset.items() if classes[a] == cls and len(t)]
        if ts:
            rows[f"【{cls}】合计"] = trend_eval.trade_stats(pd.concat(ts, ignore_index=True), col)
    if nonempty:
        rows["【全部】"] = trend_eval.trade_stats(pd.concat(nonempty, ignore_index=True), col)
    return pd.DataFrame(rows).T


def section_trend(panel, results, period, rows_mask, n_random, seed) -> list:
    idx = panel.total.index
    dates = month_ends(idx)
    static = results[STATIC]
    base_daily = trend_eval.to_daily(static.targets, idx).fillna(0.0)
    eligible = base_daily > 0
    lines = ["## 1. 趋势过滤检验", "",
             "### 1.1 有、无过滤的组合对比", "",
             md_table(comparison_table([static, results[V1], results[NEG]], period)
                      [["年化收益", "年化波动", "夏普", "最大回撤", "卡玛", "年换手"]], "策略"), ""]
    sub = {V1: ("1.2", RPConfig(trend="ma_mom")), NEG: ("1.3", RPConfig(trend="neg_trend"))}
    for name, (no, cfg) in sub.items():
        res = results[name]
        exp_daily = trend_eval.to_daily(trend_eval.exposure_history(panel.total, panel.cash, dates, cfg), idx)
        exp_daily = exp_daily.where(eligible)
        exp_p, ex_p = exp_daily[rows_mask], panel.excess[rows_mask]
        w0 = res.weights.shift(1)[rows_mask]
        before = exp_daily.shift(1).fillna(0.0)[rows_mask].iloc[0]       # 区间开始前一天的暴露
        trades = {a: trend_eval.extract_trades(exp_p[a], ex_p[a], w0[a], held_before=bool(before[a] > 0))
                  for a in panel.assets}
        null = trend_eval.timing_null(base_daily, exp_daily, panel.excess, rows_mask, n_random, seed)
        io = trend_eval.in_out_returns(exp_p, ex_p).join(null["spread"][["随机中位数", "p值（随机不差于真实的比例）"]])
        nonempty = [t for t in trades.values() if len(t)]
        all_trades = pd.concat(nonempty, ignore_index=True) if nonempty else trend_eval.extract_trades(
            pd.Series(dtype=float), pd.Series(dtype=float))
        decomp = trend_eval.payoff_decomposition(all_trades)
        q = null["null"].quantile([0.05, 0.5, 0.95]) if len(null["null"]) else None
        null_tbl = pd.DataFrame({"真实信号": null["actual"], "不过滤（暴露恒为 1）": null["unfiltered"]}).T
        if q is not None:
            null_tbl.loc["随机平移·5% 分位"] = q.loc[0.05]
            null_tbl.loc["随机平移·中位数"] = q.loc[0.5]
            null_tbl.loc["随机平移·95% 分位"] = q.loc[0.95]
        lines += [f"### {no} {name}", "",
                  "**空仓期收益**：被过滤掉的时间里，资产的年化超额收益是不是更差。"
                  "\"空仓减满仓\"为负才说明过滤有用；p 值是随机平移里不比真实差的比例，越小越可信。", "",
                  md_table(_fmt(io, pct=("在场时间", "满仓期年化超额", "半仓期年化超额", "空仓期年化超额",
                                         "空仓减满仓", "随机中位数"), num=("p值（随机不差于真实的比例）",)), "资产"), "",
                  "**交易统计（裸收益，口径同作者 11/5 一文）**：连续持有的一段算一笔；"
                  "区间开始前已开仓、或到区间结束还没平仓的不计。", "",
                  md_table(_fmt(_trade_rows(trades, panel.classes, "裸收益"), pct=TRADE_PCT, num=TRADE_NUM,
                                integer=("笔数",)), "资产"), "",
                  "**按组合贡献统计（口径同作者 12/1 一文）**：加权赔率 = 开仓权重比 × 裸赔率 × 修正项 C。", "",
                  md_table(_fmt(pd.DataFrame({"【全部】": trend_eval.trade_stats(all_trades, "组合贡献")}).T,
                                pct=TRADE_PCT, num=TRADE_NUM, integer=("笔数",)), ""), ""]
        if decomp:
            lines += [md_table(_fmt(pd.DataFrame({"拆解": decomp}).T, pct=("盈利笔平均开仓权重", "亏损笔平均开仓权重"),
                                    num=("加权赔率", "开仓权重比", "裸赔率", "修正项C")), ""), ""]
        lines += [f"**随机择时基准（组合层面，{null['n']} 次随机平移，近似计算）**", "",
                  md_table(_fmt(null_tbl, pct=("年化超额", "最大回撤"), num=("夏普",)), ""), "",
                  f"真实信号的夏普在随机平移中的 p 值：{_num(null['sharpe_p'], 3)}（随机平移的夏普不低于真实信号的比例；"
                  "越小说明择时越不像碰运气）。", ""]
    return lines


def section_capture(panel, results, period) -> list:
    sl = {k: period_slice(results[k].returns, period) for k in (EW, SF, STATIC, V1, NEG) if k in results}
    strategies = {k: sl[k] for k in (STATIC, V1, NEG) if k in sl}
    benchmarks = {k: sl[k] for k in (EW, SF, STATIC) if k in sl}
    cap = capture.capture_table(strategies, benchmarks, "W")
    labels = capture.regime_labels(period_slice(panel.total, period), panel.classes)
    reg = capture.regime_table(sl, labels)
    avg_cols = ["月数"] + [c for c in reg.columns if c.endswith("平均月收益")]
    reg = reg[avg_cols].rename(columns=lambda c: c.replace("·平均月收益", ""))
    lines = ["## 2. 捕获率与市场环境", "",
             "**捕获率（周收益）**：下行捕获明显低于上行捕获，就是\"涨时跟得上、跌时少亏\"。", ""]
    if len(cap):
        cap = cap.set_index(["策略", "基准"])
        cap.index = [f"{a} 对 {b}" for a, b in cap.index]
        lines += [md_table(_fmt(cap, pct=("上行捕获", "下行捕获", "跟踪误差", "跑赢期数占比"),
                                num=("相关性", "贝塔"), integer=("期数",)), ""), ""]
    lines += ["**市场环境（月度，股票、债券各取大类等权平均）**：各策略在每种环境里的平均月收益。"
              "\"股跌债跌\"是风险平价最怕的环境。", "",
              md_table(_fmt(reg, pct=[c for c in reg.columns if c != "月数"], integer=("月数",)), "环境"), ""]
    return lines


def section_attribution(panel, results, period) -> list:
    steps = [("纯两层风险平价（不设上限、不缩放、不过滤）", results[PURE_NC]),
             ("+ 单资产上限与波动率上限（= 静态风险平价）", results[STATIC_NC]),
             ("+ 趋势过滤", results[V1_NC]),
             ("− 交易成本（= 方案A v1）", results[V1])]
    lad = attribution.ladder(steps, period)
    contrib = attribution.asset_contributions(results[V1], panel.excess, period)
    by_class = attribution.class_contributions(contrib, panel.classes)
    r = period_slice(results[V1].returns, period)
    total_arith = float(r.mean() * attribution.TRADING_DAYS)
    return ["## 3. 收益归因", "",
            "**逐步叠加**：每一步带来的算术年化超额收益（相对现金）。顺序固定，换顺序数值会变。", "",
            md_table(_fmt(lad, pct=("算术年化超额", "年化收益", "最大回撤", "这一步带来的超额"), num=("夏普",)), "步骤"),
            "",
            "**方案 A v1 按资产拆**（算术年化，日初权重 × 资产超额收益；加上现金、减去交易成本后，"
            f"合计 {_pct(contrib.sum())}，组合实际算术年化 {_pct(total_arith)}）：", "",
            md_table(_fmt(pd.DataFrame({"年化贡献": contrib}), pct=("年化贡献",)), "资产"), "",
            md_table(_fmt(pd.DataFrame({"年化贡献": by_class}), pct=("年化贡献",)), "大类"), ""]


def section_stress(panel, results, period) -> list:
    strategies = {k: results[k].returns for k in (SF, STATIC, V1, NEG) if k in results}
    tbl, skipped = stress.scenario_table(strategies, panel.total, panel.classes, period)
    lines = ["## 4. 压力情景与集中度", ""]
    if len(tbl):
        ret_cols = [c for c in tbl.columns if c.endswith("·收益")]
        dd_cols = [c for c in tbl.columns if c.endswith("·区间回撤")]
        cls_cols = [c for c in tbl.columns if c.endswith("（大类平均）")]
        lines += ["**历史情景：区间收益**", "",
                  md_table(_fmt(tbl[["区间"] + ret_cols].rename(columns=lambda c: c.replace("·收益", "")),
                                pct=[c.replace("·收益", "") for c in ret_cols]), "情景"), "",
                  "**历史情景：区间内最大回撤**", "",
                  md_table(_fmt(tbl[dd_cols].rename(columns=lambda c: c.replace("·区间回撤", "")),
                                pct=[c.replace("·区间回撤", "") for c in dd_cols]), "情景"), "",
                  "**同期各大类资产（大类内等权平均）**", "",
                  md_table(_fmt(tbl[cls_cols], pct=cls_cols), "情景"), ""]
    if skipped:
        lines += ["未统计的情景：" + "；".join(skipped), ""]
    conc = {k: stress.concentration(results[k], panel.classes, period) for k in (STATIC, V1) if k in results}
    conc_df = pd.DataFrame(conc).T
    if len(conc_df):
        for c in ("对应日期", "债券最高权重日期"):
            if c in conc_df.columns:
                conc_df[c] = conc_df[c].map(lambda d: f"{pd.Timestamp(d):%Y-%m-%d}" if pd.notna(d) else "—")
        lines += ["**集中度**：作者的基金 2026 年 8 月底 30 年国债一度占 84.6%。", "",
                  md_table(_fmt(conc_df, pct=("单一资产最高权重", "债券最高权重", "债券平均权重")), "策略"), ""]
    shocks = []
    for k in (STATIC, V1):
        st = stress.shock_table(results[k], panel.classes, period)
        if len(st):
            st.index = [f"{k}·{i}" for i in st.index]
            shocks.append(st)
    if shocks:
        sh = pd.concat(shocks)
        pct_cols = [c for c in sh.columns if c != "日期"]
        lines += ["**假设冲击**：把冲击作用在当天持仓上估算的单日损失（各大类冲击幅度见 research/stress.py）。", "",
                  md_table(_fmt(sh, pct=pct_cols), ""), ""]
    return lines


def synthetic_target(results, period, seed: int = 1) -> tuple:
    """合成数据模式下造一条"目标净值"：方案 A v1 的周度净值加噪声，基准用等权。只为测通流程。"""
    r = period_slice(results[V1].returns, period)
    rng = np.random.default_rng(seed)
    noisy = pd.Series(0.8 * r.to_numpy() + rng.normal(0, 0.002, len(r)), index=r.index)
    return _weekly_nav(noisy), _weekly_nav(period_slice(results[EW].returns, period))


def _weekly_nav(daily: pd.Series) -> pd.Series:
    """日收益 → 周度净值，日期用每周最后一个交易日（不用周五标签，免得最后半周落到区间外）。"""
    nav = (1 + daily.dropna()).cumprod()
    return nav.groupby(nav.index.to_period("W-FRI")).tail(1)


MIN_TARGET_POINTS = 8


def section_replication(results, period, target, benchmark, index) -> list:
    lines = ["## 5. 复制度检验", ""]
    if target is None:
        return lines + ["没有提供目标净值文件，跳过。用 `--target 文件路径` 指定（建议放在 data/private/，不进 git）。", ""]
    lo, hi = stress.period_range(period, index)
    t = target.loc[lo:hi]
    if len(t) < MIN_TARGET_POINTS:
        return lines + [f"目标净值区间 {target.index[0]:%Y-%m-%d} ~ {target.index[-1]:%Y-%m-%d} 和评估区间 "
                        f"{lo:%Y-%m-%d} ~ {hi:%Y-%m-%d} 重叠不到 {MIN_TARGET_POINTS} 期，跳过。"
                        "如果目标在留出期，等规则冻结后用 `--period holdout --confirm-holdout` 运行。", ""]
    if len(t) < len(target):
        lines += [f"目标净值只取和评估区间重叠的部分：{t.index[0]:%Y-%m-%d} ~ {t.index[-1]:%Y-%m-%d}。", ""]
    b = benchmark.loc[lo:hi] if benchmark is not None else None
    rows = {k: replication.replication_stats(results[k].returns, t, b) for k in (STATIC, V1, NEG) if k in results}
    df = pd.DataFrame(rows).T
    pct = [c for c in df.columns if any(s in c for s in ("收益", "回撤", "捕获", "跟踪误差"))]
    return lines + ["把策略和目标放在目标净值的日期上比较。上行/下行捕获是相对目标文件里的基准列计算的。", "",
                    md_table(_fmt(df, pct=pct, num=("相关性", "策略对目标的贝塔"), integer=("期数",)), "策略"), ""]


# ---------- 报告 ----------

def evaluate_plan_a(panel, costs: pd.Series, period: str = "dev", n_random: int = 500, seed: int = 0,
                    target=None, benchmark=None, synthetic: bool = False) -> tuple:
    """返回 (Markdown 文本, 回测结果字典)。"""
    results = run_variants(panel, costs)
    idx = panel.total.index
    lo, hi = stress.period_range(period, idx)
    rows_mask = pd.Series((idx >= lo) & (idx <= hi), index=idx)
    if synthetic and target is None:
        target, benchmark = synthetic_target(results, period)
    title = f"方案 A 评估 · {PERIOD_NAMES[period]}" + ("（合成数据）" if synthetic else "")
    lines = [f"# {title}", ""]
    if synthetic:
        lines += ["> **这是合成数据的运行结果，只用来验证评估代码能跑通，不代表任何真实市场表现，不能据此做任何判断。**", ""]
    lines += [f"生成时间：{datetime.now():%Y-%m-%d %H:%M}　评估区间：{lo:%Y-%m-%d} ~ {hi:%Y-%m-%d}", ""]
    lines += section_trend(panel, results, period, rows_mask, n_random, seed)
    lines += section_capture(panel, results, period)
    lines += section_attribution(panel, results, period)
    lines += section_stress(panel, results, period)
    lines += section_replication(results, period, target, benchmark, idx)
    lines += ["## 说明", "",
              "- 随机择时基准和空仓期 p 值用的是近似组合：不过滤时的权重 × 暴露 × 资产超额收益，"
              "不重算波动率缩放和缓冲带；真实信号和随机平移用同一套近似，所以可以相互比较。",
              "- 交易统计以趋势信号的\"持有/空仓\"划分交易，组合贡献用回测里的实际权重。",
              "- 归因里的\"纯两层风险平价\"和各\"不计成本\"版本只用于诊断，不参与策略选择，不登记试验。",
              "- 历史情景只统计完全落在评估区间内的窗口。", ""]
    lines += [f"- {n}" for n in panel.notes]
    return "\n".join(lines), results


def write_evaluation(text: str, out_dir: Path, period: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"A_evaluation_{period}.md"
    path.write_text(text, encoding="utf-8")
    return path
