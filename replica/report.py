"""复制模型的运行结果整理成表：当前持仓和下一步动作、最近的进出、每周大类权重、和作者披露的对照。"""
import numpy as np
import pandas as pd

from research.replication import replication_stats

from .calibrate import full_load_at
from .events import match_events, summarize, switches
from .model import held_from_gate
from .universe import CLASS_NAMES, names

EPS = 1e-9


def is_week_end(d: pd.Timestamp) -> bool:
    """数据最后一天是不是周末前最后一个交易日（按周五近似；历史上用真实交易日历）。"""
    return pd.Timestamp(d).weekday() == 4


def current_state(panel, res, gate, scores, full, cfg) -> pd.DataFrame:
    """最后一个交易日收盘后：满负荷权重、因子得分和开关、实际持仓，以及下一交易日的目标和动作。

    下一交易日的目标按 make_strategy 的规则：最后一天是周末前最后一个交易日，就用到当天为止的数据重算满负荷权重，
    整体调到 满负荷 × 开关；否则只动开关变了的资产（关掉的清仓，打开的按上一次的满负荷权重加回），其余不动。
    full：run_replica 返回的每周满负荷权重。
    """
    d = panel.excess.index[-1]
    prev = panel.excess.index[-2]
    held = res.weights.iloc[-1]
    weekly = is_week_end(d)
    full_now = (full_load_at(panel, d, cfg) if weekly else full.iloc[-1]).reindex(panel.assets)
    g, g_prev = gate.loc[d], gate.loc[prev]
    rows = []
    for a in panel.assets:
        if a in cfg.exclude:
            continue
        on, was_on = g.get(a), g_prev.get(a)
        if weekly:
            tgt = 0.0 if pd.isna(on) else float(np.nan_to_num(full_now.get(a)) * on)
        elif pd.notna(on) and on == 0:
            tgt = 0.0
        elif pd.notna(on) and on == 1 and was_on == 0:
            tgt = float(np.nan_to_num(full_now.get(a)))
        else:
            tgt = float(held[a])
        if held[a] > EPS and tgt <= EPS:
            action = "清仓"
        elif held[a] <= EPS and tgt > EPS:
            action = "加回"
        elif weekly and abs(tgt - held[a]) >= cfg.band_abs:
            action = "周度调整"
        else:
            action = ""
        rows.append({"资产": a, "名称": names().get(a, a), "大类": CLASS_NAMES.get(panel.classes.get(a), ""),
                     "满负荷权重": full_now.get(a), "因子得分": scores.loc[d, a], "开关": on,
                     "当前持仓": float(held[a]), "下一交易日目标": tgt, "动作": action})
    out = pd.DataFrame(rows).set_index("资产")
    out.attrs.update(date=d, weekly=weekly, full_date=d if weekly else full.index[-1])
    return out


def recent_switches(res, since) -> pd.DataFrame:
    held = (res.weights.loc[since:] > EPS).astype(float)
    sw = switches(held)
    sw["名称"] = sw["asset"].map(names())
    sw["动作"] = sw["kind"].map({"exit": "清仓", "entry": "加回"})
    return sw[["date", "asset", "名称", "动作"]].rename(columns={"date": "日期", "asset": "资产"})


def weekly_class_weights(res, classes: dict, weeks: int = 16) -> pd.DataFrame:
    w = res.weights
    cw = w.T.groupby(lambda a: CLASS_NAMES.get(classes.get(a), a)).sum().T
    cw["合计杠杆"] = w.abs().sum(axis=1)
    wk = cw.groupby(cw.index.to_period("W-FRI")).tail(1)
    return wk.iloc[-weeks:]


def event_check(events: pd.DataFrame, gate: pd.DataFrame, tol: int = 3) -> tuple:
    """(按组汇总, 逐条对照)。持仓状态用因子开关（T 日信号、T+1 日成交），和 calibrate 的口径一致。"""
    matched = match_events(events, held_from_gate(gate), tol)
    return summarize(matched), matched


def nav_check(res, target: pd.Series, peers: pd.Series = None, recent_points: int = 13) -> pd.DataFrame:
    """在作者净值的日期上比较：整个重叠区间，以及最近 recent_points 个点。"""
    r = res.returns
    target = target[(target.index >= r.index[0]) & (target.index <= r.index[-1])]
    spans = {"整个重叠区间": target}
    if len(target) > recent_points + 1:
        spans[f"最近 {recent_points} 期"] = target.iloc[-(recent_points + 1):]
    rows = {}
    for name, t in spans.items():
        if len(t) < 3:
            continue
        b = peers.loc[t.index[0]:t.index[-1]] if peers is not None else None
        rows[name] = replication_stats(r, t, b)
    return pd.DataFrame(rows).T


def weekly_nav_table(res, target: pd.Series, weeks: int = 16) -> pd.DataFrame:
    """最近若干周：模型周收益和作者周收益（作者净值的日期上）。"""
    nav = (1 + res.returns.fillna(0)).cumprod()
    t = target[(target.index >= nav.index[0]) & (target.index <= nav.index[-1])].iloc[-(weeks + 1):]
    m = nav.reindex(nav.index.union(t.index)).ffill().reindex(t.index)
    return pd.DataFrame({"模型周收益": m.pct_change(), "作者周收益": t.pct_change()}).iloc[1:]
