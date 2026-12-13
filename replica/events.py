"""把复制模型的进出场和作者文章里披露的操作对照。

事件文件（CSV，放 data/private/，不进 git）列：
  date, end, asset, kind, set, tol, source, note
  kind：exit / entry（某天清仓 / 加回），in / out（date 到 end 之间一直持有 / 一直空仓）
  set：calib（用来挑因子参数）/ valid（留作检验，不参与挑选）
  tol：日期允许的误差（交易日），空着用默认值
"""
import numpy as np
import pandas as pd

COLUMNS = ["date", "end", "asset", "kind", "set", "tol", "source", "note"]


def load_events(path) -> pd.DataFrame:
    ev = pd.read_csv(path, dtype={"note": str, "source": str})
    for c in ("date", "end"):
        ev[c] = pd.to_datetime(ev[c])
    for c in COLUMNS:
        if c not in ev.columns:
            ev[c] = np.nan
    return ev[COLUMNS]


def switches(held: pd.DataFrame) -> pd.DataFrame:
    """持仓状态从 1 变 0（exit）或 0 变 1（entry）的日子。NaN（数据不够）到有值的变化不算。"""
    rows = []
    for a in held.columns:
        h = held[a]
        prev = h.shift(1)
        ok = h.notna() & prev.notna()
        for d in h.index[ok & (prev > 0) & (h <= 0)]:
            rows.append((d, a, "exit"))
        for d in h.index[ok & (prev <= 0) & (h > 0)]:
            rows.append((d, a, "entry"))
    return pd.DataFrame(rows, columns=["date", "asset", "kind"]).sort_values("date", ignore_index=True)


def match_events(events: pd.DataFrame, held: pd.DataFrame, default_tol: int = 3) -> pd.DataFrame:
    """逐条对照。exit/entry：找同一资产、同方向、离披露日期最近的一次进出，误差在 tol 个交易日内算对上；
    in/out：区间内持仓状态和披露一致的天数比例。"""
    idx = held.index
    sw = switches(held)
    out = []
    for _, e in events.iterrows():
        row = {"date": e["date"], "asset": e["asset"], "kind": e["kind"], "set": e["set"],
               "replica_date": pd.NaT, "lag": np.nan, "score": np.nan}
        if e["asset"] not in held.columns:
            out.append(row)
            continue
        if e["kind"] in ("exit", "entry"):
            tol = int(e["tol"]) if pd.notna(e["tol"]) else default_tol
            cand = sw[(sw["asset"] == e["asset"]) & (sw["kind"] == e["kind"])]
            pos_e = idx.searchsorted(e["date"])
            if len(cand):
                lags = idx.get_indexer(cand["date"]) - pos_e
                k = int(np.argmin(np.abs(lags)))
                row.update(replica_date=cand["date"].iloc[k], lag=int(lags[k]))
            row["score"] = float(pd.notna(row["lag"]) and abs(row["lag"]) <= tol)
        else:
            h = held[e["asset"]].loc[e["date"]:e["end"]].dropna()
            want = 1.0 if e["kind"] == "in" else 0.0
            row["score"] = float(((h > 0).astype(float) == want).mean()) if len(h) else np.nan
        out.append(row)
    return pd.DataFrame(out)


def summarize(matched: pd.DataFrame) -> pd.DataFrame:
    """按 set 汇总：日期类事件对上的比例、状态类事件的一致比例、综合得分（逐条平均）。"""
    rows = {}
    for s, g in matched.groupby("set"):
        dated = g[g["kind"].isin(["exit", "entry"])]
        state = g[g["kind"].isin(["in", "out"])]
        rows[s] = {"事件数": len(g),
                   "进出日期对上的比例": float(dated["score"].mean()) if len(dated) else np.nan,
                   "持仓状态一致比例": float(state["score"].mean()) if len(state) else np.nan,
                   "综合得分": float(g["score"].mean())}
    return pd.DataFrame(rows).T
