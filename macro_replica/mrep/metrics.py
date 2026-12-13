"""评估指标，口径与原文一致（rf=0、算术夏普），并补充原文没给的过拟合检验。"""
import numpy as np
import pandas as pd
from scipy import stats as st


def perf(r: pd.Series, ann: int) -> dict:
    r = r.dropna()
    if len(r) < 20 or r.std() == 0:
        return {}
    nav = (1 + r).cumprod()
    years = len(r) / ann
    cagr = nav.iloc[-1] ** (1 / years) - 1
    vol = r.std() * np.sqrt(ann)
    sharpe = r.mean() / r.std() * np.sqrt(ann)
    down = r[r < 0].std() * np.sqrt(ann)
    dd = nav / nav.cummax() - 1
    mdd = dd.min()
    under = (dd < 0).astype(int)
    longest = under.groupby((under == 0).cumsum()).sum().max()
    m = (1 + r).resample("ME").prod() - 1
    roll12 = nav.pct_change(ann).dropna()
    return {
        "年化收益CAGR": cagr, "年化波动": vol, "夏普(rf=0)": sharpe,
        "索提诺": r.mean() * ann / down if down > 0 else np.nan,
        "最大回撤": mdd, "卡玛": cagr / abs(mdd) if mdd < 0 else np.nan,
        "最长水下(交易日)": int(longest), "日收益偏度": st.skew(r), "月收益偏度": st.skew(m),
        "t统计量": sharpe * np.sqrt(years), "月度胜率": (m > 0).mean(),
        "滚动12月胜率": (roll12 > 0).mean() if len(roll12) else np.nan,
        "滚动12月最差": roll12.min() if len(roll12) else np.nan,
        "样本年数": years,
    }


def yearly(r: pd.Series) -> pd.Series:
    return (1 + r).groupby(r.index.year).prod() - 1


def corr_structure(engine_ret: pd.DataFrame, ann: int) -> dict:
    """引擎相关矩阵、特征值、Meucci 有效独立押注数、等波动分散化比率。"""
    er = engine_ret.loc[:, engine_ret.std() > 0]
    c = er.corr()
    ev = np.clip(np.linalg.eigvalsh(c.values)[::-1], 1e-12, None)
    p = ev / ev.sum()
    n_eff = float(np.exp(-(p * np.log(p)).sum()))
    z = er / er.std()                       # 等波动标准化
    dr = float(z.std().mean() / z.mean(axis=1).std()) if len(er.columns) > 1 else 1.0
    off = c.values[np.triu_indices(len(c), 1)]
    return {"corr": c, "eigen": ev, "N_eff": n_eff, "DR": dr,
            "avg_corr": float(off.mean()) if len(off) else np.nan}


def deflated_sharpe(r: pd.Series, n_trials: int, trial_sr_std_ann: float, ann: int) -> dict:
    """Bailey & López de Prado (2014) Deflated Sharpe Ratio。

    n_trials：一共试过多少种设计（参数、引擎组合、权重……），原文没有披露。
    trial_sr_std_ann：这些尝试的年化夏普标准差。
    返回"真实夏普 > 0"的概率；< 0.95 说明结果可能只是多次尝试中的幸运者。
    """
    r = r.dropna()
    T = len(r)
    sr = r.mean() / r.std()
    g3 = st.skew(r)
    g4 = st.kurtosis(r, fisher=False)
    v = (trial_sr_std_ann / np.sqrt(ann)) ** 2
    emc = 0.5772156649
    N = max(n_trials, 2)
    sr0 = np.sqrt(v) * ((1 - emc) * st.norm.ppf(1 - 1 / N) + emc * st.norm.ppf(1 - 1 / (N * np.e)))
    z = (sr - sr0) * np.sqrt(T - 1) / np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2)
    return {"年化夏普": sr * np.sqrt(ann), "多重检验门槛夏普(年化)": sr0 * np.sqrt(ann),
            "DSR(真实夏普>0的概率)": float(st.norm.cdf(z)), "尝试次数": N}


def smile(port: pd.Series, bench: pd.Series, q: int = 5) -> pd.DataFrame:
    """按基准月收益分五档，看组合在各档的平均月收益（原文的"微笑曲线"）。"""
    pm = (1 + port).resample("ME").prod() - 1
    bm = (1 + bench).resample("ME").prod() - 1
    df = pd.DataFrame({"bench": bm, "port": pm}).dropna()
    df = df[df["bench"] != 0]
    df["档位"] = pd.qcut(df["bench"], q, labels=[f"Q{i + 1}" for i in range(q)])
    return df.groupby("档位", observed=True).mean()


def split_perf(r: pd.Series, dates, ann: int) -> pd.DataFrame:
    edges = [r.index[0]] + [pd.Timestamp(d) for d in dates] + [r.index[-1] + pd.Timedelta(days=1)]
    rows = {}
    for a, b in zip(edges[:-1], edges[1:]):
        seg = r[(r.index >= a) & (r.index < b)]
        if len(seg) > ann // 2:
            p = perf(seg, ann)
            rows[f"{a.date()} ~ {(b - pd.Timedelta(days=1)).date()}"] = {
                k: p[k] for k in ("年化收益CAGR", "年化波动", "夏普(rf=0)", "最大回撤", "样本年数")}
    return pd.DataFrame(rows).T
