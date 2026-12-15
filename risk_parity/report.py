"""绩效统计、年度表、与其他净值序列的对比、按账户规模折算仓位。"""
import numpy as np
import pandas as pd

from .engine import ASSETS, LABELS, WEEKS, BacktestResult

# 合约乘数：国债期货面值 100 万元、按每百元面值报价 → 每点 1 万元；IF 每点 300 元；黄金每手 1000 克
CONTRACTS = {"TL": 10000, "T": 10000, "IF": 300, "AU": 1000}


def perf_stats(res: BacktestResult) -> dict:
    nav, ex = res.nav, res.excess
    years = len(res.returns) / WEEKS
    cagr = nav.iloc[-1] ** (1 / years) - 1
    dd = nav / nav.cummax() - 1
    trough = dd.idxmin()
    peak = nav.loc[:trough].idxmax()
    return {
        "区间": f"{nav.index[0]:%Y-%m-%d} ~ {nav.index[-1]:%Y-%m-%d}（{years:.1f} 年）",
        "期末净值": nav.iloc[-1],
        "年化收益": cagr,
        "年化超额收益（相对现金）": ex.mean() * WEEKS,
        "年化波动": ex.std() * np.sqrt(WEEKS),
        "夏普比率": ex.mean() / ex.std() * np.sqrt(WEEKS),
        "最大回撤": dd.min(),
        "最大回撤区间": f"{peak:%Y-%m-%d} ~ {trough:%Y-%m-%d}",
        "卡玛比率": cagr / abs(dd.min()) if dd.min() < 0 else np.nan,
        "平均总杠杆": res.weights.abs().sum(axis=1).mean(),
        "年化换手": res.turnover.sum() / years,
        "单周最大仓位变化": res.weights.diff().abs().max().max(),
        "年化交易成本": res.cost.sum() / years,
    }


def format_stats(stats: dict) -> str:
    pct = {"年化收益", "年化超额收益（相对现金）", "年化波动", "最大回撤", "年化交易成本"}
    lines = []
    for k, v in stats.items():
        if k in pct:
            v = f"{v:+.2%}" if k != "年化波动" else f"{v:.2%}"
        elif k in ("年化换手", "平均总杠杆", "单周最大仓位变化"):
            v = f"{v:.2f} 倍"
        elif isinstance(v, float):
            v = f"{v:.2f}"
        lines.append(f"  {k}：{v}")
    return "\n".join(lines)


def calendar_returns(res: BacktestResult) -> pd.Series:
    r = res.returns
    return ((1 + r).groupby(r.index.year).prod() - 1).rename("收益")


def yearly_table(res: BacktestResult) -> pd.DataFrame:
    """每年：收益、平均名义仓位、各资产收益贡献（周度贡献加总，百分点）。"""
    y = res.weights.index.year
    w = res.weights.groupby(y).mean().rename(columns=lambda c: f"仓位·{LABELS[c]}")
    c = (res.contrib.groupby(y).sum() * 100).rename(columns=lambda c: f"贡献·{LABELS[c]}")
    out = pd.concat([calendar_returns(res) * 100, w, c], axis=1)
    out.index.name = "年份"
    return out.rename(columns={"收益": "收益%"})


def load_nav_csv(path) -> pd.Series:
    """读取净值 CSV：列名 date/nav 或 日期/净值；否则取前两列。UTF-8 / GBK 都可以。"""
    try:
        df = pd.read_csv(path, encoding="utf-8-sig")
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="gbk")
    cols = {str(c).strip().lower(): c for c in df.columns}
    dcol = next((cols[k] for k in ("date", "日期", "净值日期") if k in cols), df.columns[0])
    vcol = next((cols[k] for k in ("nav", "净值", "单位净值", "累计净值") if k in cols), df.columns[1])
    s = pd.Series(df[vcol].astype(float).values, index=pd.to_datetime(df[dcol]), name="nav").sort_index()
    return s[~s.index.duplicated(keep="last")].dropna()


def compare_nav(res: BacktestResult, nav: pd.Series):
    """把任意净值序列转成周度超额收益，与策略对比。返回 (统计 dict, 半年度收益表)。"""
    cash_w = res.params.cash_rate / WEEKS
    other = (nav.resample("W-FRI").last().dropna().pct_change() - cash_w).dropna()
    j = pd.concat([res.excess.rename("策略"), other.rename("对比")], axis=1, join="inner").dropna()
    if len(j) < 20:
        raise ValueError(f"重叠的周数只有 {len(j)} 周，太少")
    blocks = np.arange(len(j)) // 4
    j4 = (1 + j).groupby(blocks).prod() - 1
    X = np.column_stack([np.ones(len(j)), j["策略"].values])
    y = j["对比"].values
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    se = np.sqrt(resid @ resid / (len(y) - 2) * np.linalg.inv(X.T @ X)[0, 0])
    stats = {
        "重叠区间": f"{j.index[0]:%Y-%m-%d} ~ {j.index[-1]:%Y-%m-%d}（{len(j)} 周）",
        "周度相关系数": j.corr().iloc[0, 1],
        "4周相关系数": j4.corr().iloc[0, 1],
        "对比序列对策略的 beta": coef[1],
        "年化 alpha": coef[0] * WEEKS,
        "alpha 的 t 值": coef[0] / se if se > 0 else np.nan,
        "跟踪误差（年化）": resid.std() * np.sqrt(WEEKS),
        "R²": 1 - resid.var() / y.var(),
        "策略夏普": j["策略"].mean() / j["策略"].std() * np.sqrt(WEEKS),
        "对比序列夏普": j["对比"].mean() / j["对比"].std() * np.sqrt(WEEKS),
    }
    tot = j + cash_w
    half = np.where(tot.index.month <= 6, "H1", "H2")
    hy = (1 + tot).groupby([tot.index.year, half]).prod() - 1
    hy["差值（对比−策略）"] = hy["对比"] - hy["策略"]
    hy.index.names = ["年份", "半年"]
    return stats, hy * 100


def position_sizing(res: BacktestResult, capital: float, prices: dict) -> pd.DataFrame:
    """按最新目标仓位把账户规模折算成名义金额，并给出期货的参考手数。

    prices：各合约最新价，键为 TL/T/IF/AU。
    """
    bond = "TL" if res.params.bond == "30y" else "T"
    rows = []
    for a in ASSETS:
        w = res.next_weights[a]
        notional = w * capital
        if a == "BOND":
            per_lot = prices[bond] * CONTRACTS[bond]
            ref = f"{bond} 约 {notional / per_lot:.1f} 手（每手名义约 {per_lot:,.0f} 元）"
        elif a == "CN_EQ":
            per_lot = prices["IF"] * CONTRACTS["IF"]
            ref = f"510300 ETF，或 IF 约 {notional / per_lot:.1f} 手（每手名义约 {per_lot:,.0f} 元）"
        elif a == "GOLD":
            per_lot = prices["AU"] * CONTRACTS["AU"]
            ref = f"518880 ETF，或 AU 约 {notional / per_lot:.1f} 手（每手名义约 {per_lot:,.0f} 元）"
        else:
            ref = f"159980 / 159981 / 159985 各约 {notional / 3:,.0f} 元"
        rows.append({"资产": LABELS[a], "目标仓位（倍）": round(w, 3), "名义金额（元）": f"{notional:,.0f}", "参考实现": ref})
    return pd.DataFrame(rows)
