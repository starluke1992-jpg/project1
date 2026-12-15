"""绩效统计、年度表、与其他净值序列的对比、按账户规模折算仓位。"""
import numpy as np
import pandas as pd

from .engine import CLASS_ORDER, CLASSES, WEEKS, BacktestResult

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
    """每年：收益（%）和各资产的平均名义仓位（倍）。各资产贡献了多少收益见 attribution()。"""
    y = res.weights.index.year
    w = res.weights.groupby(y).mean().rename(columns=lambda c: f"仓位·{res.labels[c]}")
    out = pd.concat([calendar_returns(res) * 100, w], axis=1)
    out.index.name = "年份"
    return out.rename(columns={"收益": "收益%"})


def attribution(res: BacktestResult):
    """按净值加权的收益归因，各项加起来正好等于总收益。

    每周把组合收益拆成：各资产（仓位 × 该资产超额收益）、现金收益、−交易成本，
    每一项乘以上周末净值，就是这一项这周赚的钱（以期初 1 元计）。

    返回 (汇总表, 逐年表)：
    - 汇总表：累计贡献（百分点，以期初 1 元计，各项加总 = 总收益）、占总收益、平均仓位、
      资产本身的年化超额收益（未加杠杆）、实际风险占比（周度贡献对组合波动的分解），
      以及累计贡献里“按平均仓位持有”和“仓位变动”各占多少
    - 逐年表：每年各项赚的钱 ÷ 年初净值（%），加总 = 当年收益
    """
    assets, labels = list(res.assets), res.labels
    names = [labels[a] for a in assets]
    contrib = res.contrib[assets]
    comp = contrib.rename(columns=labels)
    comp["现金"] = res.params.cash_rate / WEEKS
    comp["成本"] = -res.cost
    nav_prev = res.nav.shift(1).reindex(comp.index)
    pnl = comp.mul(nav_prev, axis=0)
    total = res.nav.iloc[-1] - 1

    R = res.asset_returns[assets]
    gross = contrib.sum(axis=1)
    static = (R * res.weights.mean()).mul(nav_prev, axis=0).sum()
    rows = {}
    for a, nm in zip(assets, names):
        rows[nm] = {
            "累计贡献": pnl[nm].sum() * 100,
            "占总收益%": pnl[nm].sum() / total * 100 if total else np.nan,
            "平均仓位(倍)": res.weights[a].mean(),
            "资产年化超额%": ((1 + R[a]).prod() ** (WEEKS / len(R)) - 1) * 100,
            "风险占比%": np.cov(contrib[a], gross)[0, 1] / gross.var() * 100,
            "其中·按平均仓位": static[a] * 100,
            "其中·仓位变动": (pnl[nm].sum() - static[a]) * 100,
        }
    for nm, label in (("现金", "现金收益"), ("成本", "交易成本")):
        rows[label] = {"累计贡献": pnl[nm].sum() * 100, "占总收益%": pnl[nm].sum() / total * 100 if total else np.nan}
    rows["合计"] = {"累计贡献": total * 100, "占总收益%": 100.0, "风险占比%": 100.0}
    summary = pd.DataFrame(rows).T[["累计贡献", "占总收益%", "平均仓位(倍)", "资产年化超额%", "风险占比%",
                                    "其中·按平均仓位", "其中·仓位变动"]]
    summary.index.name = "项目"

    y = comp.index.year
    yearly = pnl.groupby(y).sum().div(nav_prev.groupby(y).first(), axis=0) * 100
    yearly["合计"] = yearly.sum(axis=1)
    yearly.index.name = "年份"
    return summary, yearly


def grouped_attribution(res: BacktestResult, by: str = "class") -> pd.DataFrame:
    """把各资产的贡献加总成几组，口径同 attribution()。

    by="class"：按资产类别（股票 / 债券 / 商品 / 黄金）
    by="sleeve"：按策略的两部分（风险平价 / 趋势）。每周的仓位拆成两部分（见 BacktestResult.trend_weights），
                 各自乘以资产收益

    返回的表：每年各项赚的钱 ÷ 年初净值（%），加总 = 当年收益；最后一行“全程”是累计贡献
    （百分点，以期初 1 元计，加总 = 总收益）。
    """
    R = res.asset_returns[list(res.assets)]
    if by == "class":
        comp = res.contrib.T.groupby(lambda a: CLASSES[a]).sum().T
        comp = comp[[c for c in CLASS_ORDER if c in comp]]
    elif by == "sleeve":
        tw = res.trend_weights if res.trend_weights is not None else res.weights * 0
        comp = pd.DataFrame({"风险平价": ((res.weights - tw) * R).sum(axis=1), "趋势": (tw * R).sum(axis=1)})
    else:
        raise ValueError(f"未知的 by：{by}")
    comp["现金"] = res.params.cash_rate / WEEKS
    comp["成本"] = -res.cost
    nav_prev = res.nav.shift(1).reindex(comp.index)
    pnl = comp.mul(nav_prev, axis=0)
    y = comp.index.year
    out = pnl.groupby(y).sum().div(nav_prev.groupby(y).first(), axis=0) * 100
    out.index = out.index.astype(str)
    out.loc["全程"] = pnl.sum() * 100
    out["合计"] = out.sum(axis=1)
    out.index.name = "年份"
    return out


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
    """把任意净值序列转成周度超额收益，与策略对比。返回 (统计 dict, 半年度收益表)。

    净值按周五归周（一周取最后一个净值）。对比序列缺了某几周（比如长假那周没有公布净值）时，
    缺口后的那个收益跨了几周，策略这边也把同样几周的收益复利起来再比。
    """
    cash_w = res.params.cash_rate / WEEKS
    o = nav.resample("W-FRI").last().dropna()
    o = o[(o.index >= res.nav.index[0]) & (o.index <= res.nav.index[-1])]
    ex_idx = (1 + res.excess).cumprod()
    ex_idx = pd.concat([pd.Series([1.0], index=[res.nav.index[0]]), ex_idx])
    s_at = ex_idx.reindex(o.index)
    n = pd.Series(np.searchsorted(ex_idx.index, o.index), index=o.index).diff()  # 每个区间跨了几周
    other = o / o.shift(1) - 1 - cash_w * n
    strat = s_at / s_at.shift(1) - 1
    j = pd.concat([strat.rename("策略"), other.rename("对比")], axis=1).dropna()
    n = n.reindex(j.index)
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
        "重叠区间": f"{j.index[0]:%Y-%m-%d} ~ {j.index[-1]:%Y-%m-%d}（{int(n.sum())} 周）",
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
    tot = j.add(cash_w * n, axis=0)
    half = np.where(tot.index.month <= 6, "H1", "H2")
    hy = (1 + tot).groupby([tot.index.year, half]).prod() - 1
    hy["差值（对比−策略）"] = hy["对比"] - hy["策略"]
    hy.index.names = ["年份", "半年"]
    return stats, hy * 100


FOREIGN_REF = {
    "US_EQ": "SPY，或标普500股指期货",
    "JP_EQ": "日经225股指期货",
    "IN_EQ": "INDA，或印度 Nifty 股指期货",
    "US_BOND": {"30y": "TLT，或美国长期国债期货", "10y": "IEF，或10年美国国债期货"},
    "GL_COMM": "DBC，或能源、金属、农产品期货",
}


def position_sizing(res: BacktestResult, capital: float, prices: dict) -> pd.DataFrame:
    """按最新目标仓位把账户规模折算成名义金额，并给出国内期货的参考手数。

    prices：各合约最新价，键为 TL/T/IF/AU。海外资产只给名义金额和参考品种。
    """
    bond = "TL" if res.params.bond == "30y" else "T"
    rows = []
    for a in res.assets:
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
        elif a == "CN_COMM":
            ref = f"159980 / 159981 / 159985 各约 {notional / 3:,.0f} 元"
        else:
            ref = FOREIGN_REF[a][res.params.bond] if a == "US_BOND" else FOREIGN_REF[a]
        rows.append({"资产": res.labels[a], "目标仓位（倍）": round(w, 3), "名义金额（元）": f"{notional:,.0f}",
                     "参考实现": ref})
    return pd.DataFrame(rows)
