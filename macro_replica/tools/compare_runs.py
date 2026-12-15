"""把几次回测（run_backtest.py 的输出目录）放在同一张表里比较，可指定区间。

用法：
    python tools/compare_runs.py 改进版=output_real/improved 原版=output_real/original \\
        --window 2020-07-31 2026-12-04 --window 2009-01-01 2020-07-30

每个窗口输出主组合和各引擎的 CAGR、波动、夏普、最大回撤，以及原文对应数字（仅主样本窗口）。
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mrep.metrics import perf  # noqa: E402

ARTICLE = {"主组合": dict(CAGR=0.4101, 夏普=2.16, 最大回撤=-0.1325)}
COLS = {"portfolio": "主组合", "engine_A": "引擎A", "engine_B": "引擎B", "engine_C": "引擎C",
        "engine_D": "引擎D", "engine_D_leadlag": "引擎D_leadlag"}


def load(path):
    df = pd.read_csv(os.path.join(path, "daily_returns.csv"), parse_dates=["date"], index_col="date")
    return df[[c for c in COLS if c in df.columns]]


def table(runs: dict, a: str, b: str, ann=252) -> pd.DataFrame:
    rows = {}
    for name, df in runs.items():
        for c, label in COLS.items():
            if c not in df:
                continue
            r = df[c].loc[a:b]
            r = r.loc[r.ne(0).idxmax():] if r.ne(0).any() else r
            p = perf(r, ann)
            if p:
                rows[(label, name)] = {"CAGR": p["年化收益CAGR"], "波动": p["年化波动"], "夏普": p["夏普(rf=0)"],
                                       "最大回撤": p["最大回撤"], "年数": p["样本年数"]}
    out = pd.DataFrame(rows).T
    return out.sort_index(level=0, sort_remaining=False)


def fmt(df: pd.DataFrame) -> str:
    lines = ["| | | CAGR | 波动 | 夏普 | 最大回撤 | 年数 |", "|---|---|---|---|---|---|---|"]
    for (eng, run), r in df.iterrows():
        lines.append(f"| {eng} | {run} | {r.CAGR:.1%} | {r['波动']:.1%} | {r['夏普']:.2f} | {r['最大回撤']:.1%} | {r['年数']:.1f} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="名称=输出目录")
    ap.add_argument("--window", nargs=2, action="append", metavar=("START", "END"))
    a = ap.parse_args()
    runs = {k: load(v) for k, v in (x.split("=", 1) for x in a.runs)}
    for s, e in a.window or [("1900-01-01", "2100-01-01")]:
        print(f"### {s} ~ {e}\n")
        df = table(runs, s, e)
        order = [l for l in COLS.values() if l in df.index.get_level_values(0)]
        print(fmt(df.reindex(order, level=0)))
        if s == "2020-07-31":
            x = ARTICLE["主组合"]
            print(f"\n原文主组合：CAGR {x['CAGR']:.1%}，夏普 {x['夏普']:.2f}，最大回撤 {x['最大回撤']:.1%}")
        print()


if __name__ == "__main__":
    main()
