"""复制模型（作者"量化全天候 2.0"的公开近似）的命令行。

  python -m replica fetch [--refresh]      # 下载 / 更新行情到 data/cache/replica/
  python -m replica run                    # 跑复制模型：当前持仓和下一步动作、最近进出、和作者披露的对照
  python -m replica calibrate              # 用作者披露的满负荷权重和进出场操作挑参数

和作者有关的文件都在 data/private/（不进 git）：
  target_nav.csv      作者净值（date, fund, peers_avg），对照净值用
  author_events.csv   文章里披露的进出场（格式见 replica/events.py）
  author_weights.csv  文章里披露的满负荷权重（格式见 replica/calibrate.py）
报告写到 reports/private/（不进 git）。这些文件缺了，对应的部分会跳过。
"""
import argparse
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

from research.replication import load_target
from research.report import md_table

from . import calibrate as cal
from . import report
from .build import build_panel, load_raw
from .events import load_events
from .model import ReplicaConfig, run_replica
from .universe import names

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / "data" / "private"
OUT_DIR = ROOT / "reports" / "private"


def _pct(v, digits=1):
    return "—" if v is None or pd.isna(v) else f"{v:.{digits}%}"


def _num(v, digits=2):
    return "—" if v is None or pd.isna(v) else f"{v:.{digits}f}"


def _fmt(df: pd.DataFrame, pct=(), num=(), integer=(), digits=1) -> pd.DataFrame:
    out = df.copy().astype(object)
    for c in out.columns:
        if c in pct:
            out[c] = df[c].map(lambda v: _pct(v, digits))
        elif c in num:
            out[c] = df[c].map(_num)
        elif c in integer:
            out[c] = df[c].map(lambda v: "—" if pd.isna(v) else f"{int(v)}")
    return out


def _panel(refresh: bool = False):
    return build_panel(load_raw(refresh=refresh))


def _config(args) -> ReplicaConfig:
    cfg = ReplicaConfig()
    over = {k: getattr(args, k) for k in ("method", "cov_window", "target_vol", "trend_window", "threshold")
            if getattr(args, k, None) is not None}
    if getattr(args, "bond_window", None) is not None:
        over["class_windows"] = (("bond", args.bond_window),) if args.bond_window > 0 else ()
    return replace(cfg, **over)


def _write(text: str, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return out


def cmd_fetch(args) -> int:
    raw = load_raw(refresh=args.refresh)
    rows = {a: {"名称": names()[a], "起": f"{df['ret'].dropna().index[0]:%Y-%m-%d}",
                "止": f"{df['ret'].dropna().index[-1]:%Y-%m-%d}", "天数": int(df["ret"].notna().sum())}
            for a, df in raw.items() if df["ret"].notna().any()}
    print(md_table(pd.DataFrame(rows).T, "资产"))
    missing = [a for a, df in raw.items() if not df["ret"].notna().any()]
    if missing:
        print("没有数据：", ", ".join(missing))
        return 1
    return 0


def cmd_run(args) -> int:
    panel = _panel(args.refresh)
    cfg = _config(args)
    res, gate, full, scores = run_replica(panel, cfg, start=args.start)
    d = panel.excess.index[-1]
    lines = [f"# 复制模型运行结果（数据截至 {d:%Y-%m-%d}）", "",
             "公开数据近似作者描述的做法，不是作者的原模型。参数：" +
             "，".join(f"{k}={v}" for k, v in cfg.to_dict().items()), ""]

    st = report.current_state(panel, res, gate, scores, full, cfg)
    lines += ["## 当前持仓和下一交易日的动作", "",
              (f"{d:%Y-%m-%d} 是周末前最后一个交易日：下一交易日按到这天为止的数据重算满负荷权重，整体调到 满负荷 × 开关。"
               if st.attrs["weekly"] else
               f"满负荷权重是 {st.attrs['full_date']:%Y-%m-%d} 那次周度调整算的；下一交易日只动开关变了的资产。"),
              "开关 1 = 可以持有，0 = 因子触发、空仓持有现金。", "",
              md_table(_fmt(st, pct=("满负荷权重", "当前持仓", "下一交易日目标"), num=("因子得分", "开关")), "资产"), "",
              f"当前杠杆 {st['当前持仓'].sum():.2f} 倍，下一交易日目标 {st['下一交易日目标'].sum():.2f} 倍，"
              f"满负荷 {st['满负荷权重'].sum():.2f} 倍。", ""]

    since = panel.excess.index[max(0, len(panel.excess) - args.recent_days)]
    sw = report.recent_switches(res, since)
    sw["日期"] = sw["日期"].dt.strftime("%Y-%m-%d")
    lines += [f"## 最近 {args.recent_days} 个交易日的进出（收盘成交）", "",
              md_table(sw.set_index("日期")) if len(sw) else "没有进出。", ""]

    wk = report.weekly_class_weights(res, panel.classes, args.weeks)
    wk.index = wk.index.strftime("%Y-%m-%d")
    lines += ["## 每周大类权重（周末收盘后）", "", md_table(_fmt(wk, pct=wk.columns.drop("合计杠杆"),
                                                                num=("合计杠杆",)), "周"), ""]

    events_path = Path(args.events)
    if events_path.exists():
        summ, matched = report.event_check(load_events(events_path), gate)
        m = matched.copy()
        for c in ("date", "replica_date"):
            m[c] = m[c].dt.strftime("%Y-%m-%d")
        lines += ["## 和作者披露的进出场对照", "",
                  "持仓状态按因子开关算（T 日信号、T+1 日收盘成交）；calib 组参与过挑参数，valid 组没有。", "",
                  md_table(_fmt(summ, pct=summ.columns.drop("事件数"))), "",
                  md_table(_fmt(m.set_index("date"), num=("score",))), ""]
    else:
        lines += [f"（没有 {events_path}，跳过和作者操作的对照）", ""]

    target_path = Path(args.target)
    if target_path.exists():
        target, peers = load_target(target_path)
        nv = report.nav_check(res, target, peers)
        pct_cols = [c for c in nv.columns if c not in ("区间", "期数", "相关性", "策略对目标的贝塔")]
        wk_nav = report.weekly_nav_table(res, target, args.weeks)
        wk_nav.index = wk_nav.index.strftime("%Y-%m-%d")
        lines += ["## 和作者净值对照（作者净值的日期上）", "",
                  md_table(_fmt(nv, pct=pct_cols, num=("相关性", "策略对目标的贝塔"), integer=("期数",))), "",
                  md_table(_fmt(wk_nav, pct=("模型周收益", "作者周收益"), digits=2), "日期"), ""]
    else:
        lines += [f"（没有 {target_path}，跳过和作者净值的对照）", ""]

    text = "\n".join(lines)
    out = _write(text, Path(args.out) if args.out else OUT_DIR / f"replica_{d:%Y%m%d}.md")
    print(text)
    print(f"\n报告：{out}")
    return 0


def cmd_calibrate(args) -> int:
    panel = _panel(args.refresh)
    lines = ["# 复制模型参数校准", ""]
    wpath, epath = Path(args.weights), Path(args.events)
    if wpath.exists():
        disclosed = cal.load_weight_disclosures(wpath)
        fit = cal.allocation_fit(panel, disclosed)
        fit.index = [f"{m}，{n} 天" for m, n in zip(fit.pop("方法"), fit.pop("风险窗口"))]
        shown = pd.concat([pd.DataFrame([cal.disclosed_row(disclosed)], index=["作者披露"]), fit])
        lev = [c for c in shown.columns if c.startswith("杠杆")]
        lines += ["## 满负荷权重：分配方法和风险窗口", "", "误差 = |模型 / 披露 − 1| 的平均。", "",
                  md_table(_fmt(shown, pct=shown.columns.drop(lev), num=lev), "方法"), ""]
    else:
        lines += [f"（没有 {wpath}，跳过满负荷权重的校准）", ""]
    if epath.exists():
        grid = cal.gate_grid(panel, load_events(epath))
        score_cols = [c for c in grid.columns if "·" in c]
        # 阈值为 0 时波动放大不起作用，不同倍数的结果完全一样，只留一行
        grid = grid.drop_duplicates(subset=[c for c in grid.columns if c != "波动放大倍数"], ignore_index=True)
        grid.index = range(1, len(grid) + 1)
        lines += ["## 负向趋势因子：窗口和阈值", "",
                  "按 calib 组综合得分排序（valid 组不参与挑选）。阈值为 0 时波动放大倍数不起作用，只列一行。"
                  "国债窗口和趋势窗口相同，表示国债不单独设窗口。", "",
                  md_table(_fmt(grid.head(args.top), pct=score_cols, num=("阈值", "波动放大倍数"),
                                integer=("趋势窗口", "国债窗口")), "名次"), ""]
    else:
        lines += [f"（没有 {epath}，跳过因子参数的校准）", ""]
    text = "\n".join(lines)
    out = _write(text, Path(args.out) if args.out else OUT_DIR / "replica_calibration.md")
    print(text)
    print(f"\n报告：{out}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m replica", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch", help="下载 / 更新行情")
    f.add_argument("--refresh", action="store_true", help="重新下载 ETF 和还没到期的期货合约")
    f.set_defaults(fn=cmd_fetch)

    r = sub.add_parser("run", help="跑复制模型")
    r.add_argument("--start", default="2025-01-02", help="回测起点（之前的数据只用来估计风险和因子）")
    r.add_argument("--refresh", action="store_true")
    r.add_argument("--recent-days", type=int, default=60)
    r.add_argument("--weeks", type=int, default=16)
    r.add_argument("--events", default=str(PRIVATE / "author_events.csv"))
    r.add_argument("--target", default=str(PRIVATE / "target_nav.csv"))
    r.add_argument("--out", default=None)
    r.add_argument("--method", choices=("hrp", "herc", "class_rp"))
    r.add_argument("--cov-window", type=int)
    r.add_argument("--target-vol", type=float)
    r.add_argument("--trend-window", type=int)
    r.add_argument("--bond-window", type=int, help="国债单独的趋势窗口，0 表示和其他资产一样")
    r.add_argument("--threshold", type=float)
    r.set_defaults(fn=cmd_run)

    c = sub.add_parser("calibrate", help="用作者披露的数字挑参数")
    c.add_argument("--refresh", action="store_true")
    c.add_argument("--weights", default=str(PRIVATE / "author_weights.csv"))
    c.add_argument("--events", default=str(PRIVATE / "author_events.csv"))
    c.add_argument("--top", type=int, default=12)
    c.add_argument("--out", default=None)
    c.set_defaults(fn=cmd_calibrate)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
