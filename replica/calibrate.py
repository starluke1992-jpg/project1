"""校准：用作者披露的数字挑分配方法、风险窗口和负向趋势因子的参数。

两类披露都放 data/private/（不进 git）：
  满负荷权重（CSV 列：date, item, assets, weight, source, note）：某天一组资产的满负荷权重合计，
    assets 用 + 连接，比如 "cgb30" 或 "a500+csi1000+star50+dividend+spx+ndx"；weight 写小数（0.846）。
  进出场操作：事件文件，格式见 replica/events.py。
挑选规则：分配方法和窗口取"相对误差的平均值"最小的；因子参数取 calib 组综合得分最高的，
valid 组不参与挑选，只用来检验挑出来的参数在别的时段是否还成立。
"""
import itertools
from dataclasses import replace

import numpy as np
import pandas as pd

from .events import match_events, summarize
from .hrp import METHODS, full_load_weights
from .model import ReplicaConfig, gate_from_scores, held_from_gate, score_history


def load_weight_disclosures(path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"note": str, "source": str, "item": str, "assets": str})
    df["date"] = pd.to_datetime(df["date"])
    return df


def full_load_at(panel, date, cfg: ReplicaConfig) -> pd.Series:
    """date 当天收盘按 cfg 算出的满负荷权重（与 make_strategy 每周调整时的口径相同）。"""
    assets = [a for a in panel.assets if a not in cfg.exclude]
    hist = panel.excess.loc[:date, assets].iloc[-cfg.cov_window:]
    w, _ = full_load_weights(hist, cfg.target_vol, cfg.max_gross, min_history=int(cfg.cov_window * 0.8),
                             denoise=cfg.denoise, method=cfg.method, classes=panel.classes)
    return w


def allocation_fit(panel, disclosed: pd.DataFrame, methods=METHODS, windows=(60, 120, 250),
                   base: ReplicaConfig = ReplicaConfig()) -> pd.DataFrame:
    """每种 (方法, 窗口) 在披露日的满负荷权重 vs 披露值。误差 = |模型 / 披露 − 1| 的平均，按误差从小到大排。"""
    rows = []
    for m, n in itertools.product(methods, windows):
        cfg = replace(base, method=m, cov_window=n)
        row, errs = {"方法": m, "风险窗口": n}, []
        for d, g in disclosed.groupby("date"):
            w = full_load_at(panel, d, cfg)
            for _, r in g.iterrows():
                v = float(w.reindex(r["assets"].split("+")).fillna(0.0).sum())
                row[f"{r['item']} {d:%m-%d}"] = v
                errs.append(abs(v / r["weight"] - 1))
            row[f"杠杆 {d:%m-%d}"] = float(w.sum())
        row["平均相对误差"] = float(np.mean(errs))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("平均相对误差", ignore_index=True)


def disclosed_row(disclosed: pd.DataFrame) -> dict:
    """披露值排成和 allocation_fit 一样的列，方便放在表格第一行对照。"""
    return {f"{r['item']} {r['date']:%m-%d}": r["weight"] for _, r in disclosed.iterrows()}


def gate_grid(panel, events: pd.DataFrame, windows=(10, 15, 20, 30, 40, 60), bond_windows=(None, 30, 60, 120),
              thresholds=(0.0, -0.5, -1.0, -1.5, -2.0, -3.0), vol_mults=(1.2, 1.5),
              base: ReplicaConfig = ReplicaConfig(), tol: int = 3, slow_class: str = "bond") -> pd.DataFrame:
    """每组因子参数下，复制模型的持仓开关和披露操作的吻合程度。按 calib 组综合得分从高到低排。

    bond_windows：slow_class 这个大类单独用的窗口，None 表示和其他资产一样。
    持仓开关用因子本身（T 日信号、T+1 日收盘成交），不跑回测，所以不受分配方法影响。
    """
    prices, act = panel.prices(), panel.activity
    slow = [a for a in prices.columns if panel.classes.get(a) == slow_class]
    need = set(windows) | {b for b in bond_windows if b is not None}
    cache = {(n, vm): score_history(prices, act, replace(base, trend_window=n, vol_mult=vm))
             for n, vm in itertools.product(sorted(need), vol_mults)}
    rows = []
    for n, b, vm in itertools.product(windows, bond_windows, vol_mults):
        if b == n:
            continue                                         # 和 None 重复
        scores = cache[(n, vm)].copy()
        if b is not None:
            scores[slow] = cache[(b, vm)][slow]
        for th in thresholds:
            held = held_from_gate(gate_from_scores(scores, th))
            s = summarize(match_events(events, held, tol))
            row = {"趋势窗口": n, "国债窗口": n if b is None else b, "阈值": th, "波动放大倍数": vm}
            for name in s.index:
                for col in ("进出日期对上的比例", "持仓状态一致比例", "综合得分"):
                    row[f"{name}·{col}"] = s.loc[name, col]
            rows.append(row)
    df = pd.DataFrame(rows)
    key = "calib·综合得分"
    if key in df:
        df = df.sort_values([key, "趋势窗口", "国债窗口"], ascending=[False, True, True], ignore_index=True)
    return df
