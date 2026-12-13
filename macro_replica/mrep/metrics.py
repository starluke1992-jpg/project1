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


# ============================================================================ 新增：检验原文论断用
def carino(contrib: pd.DataFrame, total: pd.Series) -> pd.Series:
    """Carino (1999) 几何链接归因：各项链接后贡献之和严格等于全期复利收益。

    contrib：逐日各项贡献（每行之和应等于 total）；返回各项对全期复利收益的贡献（小数）。
    """
    r = total.reindex(contrib.index).fillna(0.0)
    R = float((1 + r).prod() - 1)
    k = np.where(np.abs(r) > 1e-12, np.log1p(r) / np.where(np.abs(r) > 1e-12, r, 1.0), 1.0)
    K = np.log1p(R) / R if abs(R) > 1e-12 else 1.0
    return contrib.mul(k, axis=0).sum() / K


def var_es(r: pd.Series, levels=(0.95, 0.99)) -> dict:
    r = r.dropna()
    out = {}
    for a in levels:
        q = r.quantile(1 - a)
        out[f"日VaR{int(a * 100)}"] = -q
        out[f"日ES{int(a * 100)}"] = -r[r <= q].mean()
    return out


def smile_test(port: pd.Series, bench: pd.Series, q: int = 5) -> pd.DataFrame:
    """微笑曲线 + 显著性：每档的组合月均收益、标准误、相对全样本均值的 t、相对线性 beta 预测的 t。

    "危机阿尔法"要求最差档的收益显著高于线性 beta 能解释的部分；只是"为正"不够。
    """
    pm = (1 + port).resample("ME").prod() - 1
    bm = (1 + bench).resample("ME").prod() - 1
    df = pd.DataFrame({"bench": bm, "port": pm}).dropna()
    df = df[df["bench"] != 0]
    if len(df) < 2 * q:
        return pd.DataFrame()
    beta = np.cov(df["port"], df["bench"])[0, 1] / df["bench"].var()
    mp, mb = df["port"].mean(), df["bench"].mean()
    df["档位"] = pd.qcut(df["bench"], q, labels=[f"Q{i + 1}" for i in range(q)])
    rows = {}
    for g, d in df.groupby("档位", observed=True):
        se = d["port"].std() / np.sqrt(len(d))
        lin = mp + beta * (d["bench"].mean() - mb)
        rows[g] = {"基准月均": d["bench"].mean(), "组合月均": d["port"].mean(), "月数": len(d),
                   "标准误": se, "t(相对均值)": (d["port"].mean() - mp) / se if se > 0 else np.nan,
                   "线性beta预测": lin, "t(相对线性)": (d["port"].mean() - lin) / se if se > 0 else np.nan}
    out = pd.DataFrame(rows).T
    out.attrs["beta"] = beta
    return out


DEFAULT_STRESS = {
    "2014-06~2015-12 油价腰斩": ("2014-06-01", "2015-12-31"),
    "2018Q4 缩表急跌": ("2018-09-01", "2018-12-31"),
    "2020 新冠熔断": ("2020-02-19", "2020-03-23"),
    "2022 加息股债双杀": ("2022-01-01", "2022-10-31"),
    "2023~2024-02 A股回调": ("2023-01-01", "2024-02-05"),
    "2024-08 日元套息逆转": ("2024-07-16", "2024-08-05"),
    "2025 关税冲击": ("2025-02-19", "2025-04-08"),
    "2026 高波动轮动": ("2026-01-01", "2026-12-04"),
}


def stress_windows(series: dict, windows: dict = None) -> pd.DataFrame:
    """各序列在指定历史区间的累计收益（区间不在数据范围内则跳过）。"""
    windows = windows or DEFAULT_STRESS
    rows = {}
    for name, (a, b) in windows.items():
        row = {}
        for k, r in series.items():
            seg = r.loc[a:b]
            if len(seg) >= 3 and seg.ne(0).any():
                row[k] = (1 + seg).prod() - 1
        if row:
            rows[name] = row
    return pd.DataFrame(rows).T


def mix_frontier(port: pd.Series, bench: pd.Series, ann: int,
                 weights=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0)) -> pd.DataFrame:
    """资金切分：w 投组合、1-w 投基准，每日再平衡。"""
    df = pd.concat([port, bench], axis=1, keys=["p", "b"]).dropna()
    rows = {}
    for w in weights:
        p = perf(w * df["p"] + (1 - w) * df["b"], ann)
        if p:
            rows[f"{1 - w:.0%} 基准 + {w:.0%} 组合"] = {k: p[k] for k in ("年化收益CAGR", "年化波动",
                                                                     "夏普(rf=0)", "最大回撤", "卡玛")}
    out = pd.DataFrame(rows).T
    out.attrs["corr"] = float(df["p"].corr(df["b"]))
    return out


def return_stack(port: pd.Series, bench: pd.Series, ann: int, funding: float,
                 overlays=(0.1, 0.2)) -> pd.DataFrame:
    """收益叠加：100% 组合 + s 倍基准，扣除 s × funding 的资金成本（基准是需要出资的现货/全收益指数时）。"""
    df = pd.concat([port, bench], axis=1, keys=["p", "b"]).dropna()
    rows = {}
    for s in (0.0,) + tuple(overlays):
        r = df["p"] + s * (df["b"] - funding / ann)
        p = perf(r, ann)
        rows[f"100% 组合 + {s:.0%} 基准"] = {k: p[k] for k in ("年化收益CAGR", "年化波动", "夏普(rf=0)",
                                                             "最大回撤", "卡玛")}
    return pd.DataFrame(rows).T


def sharpe_inference(r: pd.Series, ann: int, prior_mean: float, prior_std: float,
                     targets=(0.0, 0.5, 1.0)) -> dict:
    """夏普的统计推断：标准误（含偏度峰度修正）、PSR、最短样本长度 MinTRL、贝叶斯收缩后验。

    PSR/MinTRL：Bailey & López de Prado (2012)。贝叶斯：正态-正态共轭，先验为同类策略的夏普分布。
    """
    r = r.dropna()
    T = len(r)
    sr = r.mean() / r.std()
    g3, g4 = st.skew(r), st.kurtosis(r, fisher=False)
    v = (1 - g3 * sr + (g4 - 1) / 4 * sr ** 2) / (T - 1)
    se_ann = np.sqrt(v) * np.sqrt(ann)
    out = {"年化夏普": sr * np.sqrt(ann), "标准误(年化)": se_ann,
           "95%区间下限": sr * np.sqrt(ann) - 1.96 * se_ann, "95%区间上限": sr * np.sqrt(ann) + 1.96 * se_ann}
    for s in targets:
        s_p = s / np.sqrt(ann)
        out[f"PSR(夏普>{s})"] = float(st.norm.cdf((sr - s_p) / np.sqrt(v)))
        if sr > s_p:
            n = 1 + (1 - g3 * sr + (g4 - 1) / 4 * sr ** 2) * (st.norm.ppf(0.95) / (sr - s_p)) ** 2
            out[f"MinTRL(夏普>{s},95%,年)"] = n / ann
        else:
            out[f"MinTRL(夏普>{s},95%,年)"] = np.inf
    prec = 1 / prior_std ** 2 + 1 / se_ann ** 2
    out["后验夏普"] = (prior_mean / prior_std ** 2 + sr * np.sqrt(ann) / se_ann ** 2) / prec
    out["后验标准差"] = np.sqrt(1 / prec)
    return out


def sharpe_matrix(n: int, srs=(0.4, 0.6, 0.8, 1.0, 1.2, 1.4), rhos=(0.0, 0.1, 0.16, 0.25, 0.35, 0.5)) -> pd.DataFrame:
    """组合理论夏普 = 单引擎夏普 × √(N / (1+(N-1)ρ))（原文图 9B）。"""
    return pd.DataFrame({f"ρ={r}": [s * np.sqrt(n / (1 + (n - 1) * r)) for s in srs] for r in rhos},
                        index=[f"单引擎夏普 {s}" for s in srs])


def pbo_cscv(M: pd.DataFrame, S: int = 16) -> dict:
    """过拟合概率 PBO（Bailey, Borwein, López de Prado & Zhu 2017，CSCV 组合对称交叉验证）。

    M：日期 × 候选设计 的日收益矩阵。把样本切成 S 段，任取一半做"样本内"、另一半做"样本外"，
    看样本内最优的设计在样本外排第几。PBO = 样本内冠军在样本外跌到中位数以下的概率。
    """
    from itertools import combinations
    M = M.dropna(how="all").fillna(0.0)
    T, N = M.shape
    if N < 2 or T < S * 20:
        return {}
    L = T // S
    X = M.values[:L * S].reshape(S, L, N)
    sums, sq = X.sum(axis=1), (X ** 2).sum(axis=1)
    combos = np.array([[1 if i in c else 0 for i in range(S)] for c in combinations(range(S), S // 2)], float)
    n = L * S / 2

    def sr(C):
        m = C @ sums / n
        var = C @ sq / n - m ** 2
        return m / np.sqrt(np.maximum(var, 1e-18))

    sr_is, sr_oos = sr(combos), sr(1 - combos)
    best = sr_is.argmax(axis=1)
    rows = np.arange(len(combos))
    oos_best = sr_oos[rows, best]
    rank = (sr_oos < oos_best[:, None]).sum(axis=1) + 1          # 1 = 最差，N = 最好
    omega = rank / (N + 1)
    lam = np.log(omega / (1 - omega))
    slope = np.polyfit(sr_is[rows, best], oos_best, 1)[0] if len(rows) > 2 else np.nan
    return {"PBO": float((lam < 0).mean() + 0.5 * (lam == 0).mean()), "组合数": len(combos),
            "样本内冠军样本外夏普<0的概率": float((oos_best < 0).mean()),
            "样本内冠军样本外夏普中位数(年化)": float(np.median(oos_best) * np.sqrt(252)),
            "样本内→样本外衰减斜率": float(slope)}


def rolling_vol_stats(r: pd.Series, ann: int, windows=(60, 252)) -> pd.DataFrame:
    rows = {}
    for w in windows:
        rv = (r.rolling(w).std() * np.sqrt(ann)).dropna()
        rows[f"滚动{w}日"] = {"均值": rv.mean(), "中位数": rv.median(), "标准差": rv.std(),
                            "25%": rv.quantile(0.25), "75%": rv.quantile(0.75), "最小": rv.min(), "最大": rv.max()}
    lr = np.log1p(r)
    rows["周收益口径(全样本)"] = {"均值": lr.resample("W-FRI").sum().std() * np.sqrt(52)}
    rows["月收益口径(全样本)"] = {"均值": lr.resample("ME").sum().std() * np.sqrt(12)}
    return pd.DataFrame(rows).T


def rolling_pair_corr(engine_ret: pd.DataFrame, window: int) -> dict:
    """引擎两两滚动相关的平均值（原文图 2B）：均值、范围、落在 [-0.05, 0.35] 的时间占比。"""
    er = engine_ret.loc[:, engine_ret.std() > 0]
    cols = list(er.columns)
    pairs = [(a, b) for i, a in enumerate(cols) for b in cols[i + 1:]]
    if not pairs:
        return {}
    avg = pd.concat([er[a].rolling(window).corr(er[b]) for a, b in pairs], axis=1).mean(axis=1).dropna()
    return {"均值": avg.mean(), "最小": avg.min(), "最大": avg.max(),
            "落在[-0.05,0.35]的时间占比": ((avg >= -0.05) & (avg <= 0.35)).mean()}
