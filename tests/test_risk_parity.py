import json

import numpy as np
import pandas as pd
import pytest

from risk_parity import Params, erc_weights, risk_contributions, run_backtest, target_weights
from risk_parity.engine import estimate_cov, ewma_cov
from risk_parity.data import daily_excess_returns, parse_sina, parse_yahoo, weekly_returns
from risk_parity.engine import ASSETS, LABELS
from risk_parity.report import attribution, calendar_returns, compare_nav, load_nav_csv, perf_stats


def random_cov(n, seed):
    """随机的正定协方差矩阵（相关性可正可负，波动 3%~30%）。"""
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, n))
    c = a @ a.T + 0.5 * n * np.eye(n)
    d = 1 / np.sqrt(np.diag(c))
    corr = c * np.outer(d, d)
    vols = rng.uniform(0.03, 0.30, size=n)
    return corr * np.outer(vols, vols)


def make_weekly(n=200, seed=0):
    """合成的周度超额收益面板：股票、债券负相关，波动量级接近真实资产。"""
    rng = np.random.default_rng(seed)
    vols = np.array([0.18, 0.06, 0.025, 0.15, 0.16]) / np.sqrt(52)
    corr = np.array([
        [1.0, -0.3, -0.3, 0.3, 0.1],
        [-0.3, 1.0, 0.95, -0.1, 0.1],
        [-0.3, 0.95, 1.0, -0.1, 0.1],
        [0.3, -0.1, -0.1, 1.0, 0.2],
        [0.1, 0.1, 0.1, 0.2, 1.0],
    ])
    x = rng.multivariate_normal(np.full(5, 0.001), corr * np.outer(vols, vols), size=n)
    idx = pd.date_range("2019-01-04", periods=n, freq="W-FRI")
    return pd.DataFrame(x, index=idx, columns=["CN_EQ", "CN_30Y", "CN_10Y", "CN_COMM", "GOLD"])


@pytest.mark.parametrize("seed", range(6))
def test_erc_equal_risk_contributions(seed):
    S = random_cov(4, seed)
    w = erc_weights(S)
    assert (w > 0).all() and np.isclose(w.sum(), 1.0)
    assert np.allclose(risk_contributions(w, S), 0.25, atol=1e-8)


def test_erc_custom_budgets():
    S = random_cov(4, 42)
    b = np.array([0.4, 0.3, 0.2, 0.1])
    assert np.allclose(risk_contributions(erc_weights(S, b), S), b, atol=1e-8)


def test_erc_diagonal_is_inverse_vol():
    vols = np.array([0.18, 0.06, 0.15, 0.16])
    w = erc_weights(np.diag(vols ** 2))
    assert np.allclose(w, (1 / vols) / (1 / vols).sum())


@pytest.mark.parametrize("method", ["ewma", "window"])
def test_vol_target_and_leverage_cap(method):
    hist = make_weekly(52)[["CN_EQ", "CN_30Y", "CN_COMM", "GOLD"]]
    p = Params(target_vol=0.16, max_leverage=100, cov_method=method)
    S = estimate_cov(hist, p)
    w = target_weights(hist, p)
    assert np.isclose(np.sqrt(w @ S @ w), 0.16)
    capped = target_weights(hist, Params(target_vol=0.16, max_leverage=1.0, cov_method=method))
    assert np.isclose(np.abs(capped).sum(), 1.0)


def test_ewma_cov_matches_pandas():
    X = make_weekly(150)[["CN_EQ", "CN_30Y", "CN_COMM", "GOLD"]]
    ours = ewma_cov(X.values, halflife=18)
    ref = X.ewm(halflife=18, adjust=True).cov(bias=False).loc[X.index[-1]].values
    assert np.allclose(ours, ref, rtol=1e-10, atol=1e-14)


def test_ewma_cov_limits_and_recency():
    X = make_weekly(80)[["CN_EQ", "CN_30Y", "CN_COMM", "GOLD"]].values
    # 半衰期极长时退化为普通样本协方差
    assert np.allclose(ewma_cov(X, halflife=1e9), np.cov(X, rowvar=False), rtol=1e-6)
    # 同样大小的冲击，离现在越近，估出来的波动越大
    early, late = X.copy(), X.copy()
    early[5, 0] += 0.2
    late[-5, 0] += 0.2
    assert ewma_cov(late, 18)[0, 0] > 2 * ewma_cov(early, 18)[0, 0]
    assert np.linalg.eigvalsh(ewma_cov(X, 18)).min() > 0


def test_ewma_has_no_window_cliff():
    """等权窗口里大冲击移出窗口的那一周仓位会跳，指数加权不会。"""
    weekly = make_weekly(260)
    t = weekly.index[100]
    weekly.loc[t, "CN_30Y"] = -0.08  # 一次很大的债券冲击
    jump = {}
    for method in ("window", "ewma"):
        w = run_backtest(weekly, Params(cov_method=method)).weights["BOND"]
        exit_week = weekly.index[100 + 53]  # 等权 52 周窗口里，这一周开始不再包含冲击
        jump[method] = abs(w.loc[exit_week] - w.shift(1).loc[exit_week])
    assert jump["ewma"] < jump["window"] / 3


@pytest.mark.parametrize("method", ["ewma", "window"])
def test_no_lookahead(method):
    weekly = make_weekly()
    shocked = weekly.copy()
    t = weekly.index[120]
    shocked.loc[t] = shocked.loc[t] * 40  # 只改第 120 周的收益
    p = Params(cov_method=method)
    a, b = run_backtest(weekly, p), run_backtest(shocked, p)
    # 第 120 周持有的仓位在这一周开始前就定了，不应该受这一周收益的影响
    pd.testing.assert_frame_equal(a.weights.loc[:t], b.weights.loc[:t])
    nxt = weekly.index[121]
    assert not np.allclose(a.weights.loc[nxt], b.weights.loc[nxt])


def test_start_end_and_nav():
    weekly = make_weekly()
    start, end = weekly.index[70], weekly.index[150]
    res = run_backtest(weekly, Params(), start=start, end=end)
    assert res.nav.index[0] == start and res.nav.iloc[0] == 1.0
    assert res.returns.index[0] == weekly.index[71] and res.returns.index[-1] == end
    assert np.allclose(res.nav.iloc[1:].values, np.cumprod(1 + res.returns.values))
    assert np.allclose(res.returns, res.excess + res.params.cash_rate / 52)


def test_costs():
    weekly = make_weekly()
    free, paid = run_backtest(weekly, Params(cost_bps=0)), run_backtest(weekly, Params(cost_bps=5))
    assert np.allclose(free.excess - paid.excess, 5e-4 * paid.turnover)
    # 第一周从空仓建仓：换手 = 总杠杆
    assert np.isclose(paid.turnover.iloc[0], paid.weights.iloc[0].abs().sum())


def test_bond_choice():
    weekly = make_weekly()
    r30, r10 = run_backtest(weekly, Params(bond="30y")), run_backtest(weekly, Params(bond="10y"))
    # 10年期波动更低，等风险时名义仓位更大
    assert r10.weights["BOND"].mean() > r30.weights["BOND"].mean() * 1.5


def test_parse_yahoo():
    raw = json.dumps({"chart": {"result": [{
        "meta": {"gmtoffset": 28800},
        "timestamp": [1704159000, 1704245400],  # 2024-01-02 / 01-03 09:30 北京时间
        "indicators": {"quote": [{"close": [3.5, 3.6]}], "adjclose": [{"adjclose": [3.4, 3.5]}]},
    }]}}).encode()
    s = parse_yahoo(raw)
    assert list(s.index) == [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")]
    assert list(s) == [3.4, 3.5]


def test_parse_sina():
    raw = ('/*<script>location.href="//sina.com";</script>*/\nvar _TL0=(['
           '{"d":"2024-01-02","o":"110","h":"111","l":"109","c":"110.5","v":"1"},'
           '{"d":"2024-01-03","o":"110","h":"112","l":"110","c":"111.2","v":"1"}]);').encode()
    s = parse_sina(raw)
    assert s.loc["2024-01-03"] == 111.2 and len(s) == 2


def test_tl_proxy_and_listing_gaps():
    idx = pd.bdate_range("2023-03-01", periods=60)
    rng = np.random.default_rng(1)
    px = pd.DataFrame({c: 100 * np.cumprod(1 + rng.normal(0, 0.01, 60)) for c in
                       ("CN_EQ", "GOLD", "COMM_NF", "COMM_EC", "COMM_SM", "T", "TL")}, index=idx)
    px.loc[idx[:30], "TL"] = np.nan        # TL 第 31 天才上市
    px.loc[idx[:10], "COMM_EC"] = np.nan   # 一只商品ETF晚上市
    d = daily_excess_returns(px, cash_rate=0.0, tl_proxy_mult=2.3)
    t = px["T"].pct_change()
    assert np.allclose(d["CN_30Y"].iloc[1:31], 2.3 * t.iloc[1:31])
    assert np.allclose(d["CN_30Y"].iloc[31:], px["TL"].pct_change().iloc[31:])
    early = px[["COMM_NF", "COMM_SM"]].pct_change().mean(axis=1)
    assert np.allclose(d["CN_COMM"].iloc[1:10], early.iloc[1:10])
    w = weekly_returns(d)
    assert w.index.freqstr.startswith("W-FRI")


def test_weekly_marks_pre_listing_as_missing():
    idx = pd.bdate_range("2024-01-01", periods=40)
    d = pd.DataFrame({"A": 0.001, "B": np.nan}, index=idx)
    d.loc[idx[20]:, "B"] = 0.002
    w = weekly_returns(d)
    assert w["B"].iloc[0] != w["B"].iloc[0]  # NaN
    assert w["B"].notna().sum() >= 3 and w["A"].notna().all()


def test_compare_and_stats(tmp_path):
    weekly = make_weekly()
    res = run_backtest(weekly)
    nav = res.nav * 1.0  # 和自己比：相关系数应为 1
    path = tmp_path / "nav.csv"
    nav.rename("nav").to_csv(path, index_label="date")
    stats, hy = compare_nav(res, load_nav_csv(path))
    assert np.isclose(stats["周度相关系数"], 1.0) and np.isclose(stats["对比序列对策略的 beta"], 1.0)
    assert np.allclose(hy["差值（对比−策略）"], 0, atol=1e-9)
    s = perf_stats(res)
    assert s["最大回撤"] <= 0 and s["平均总杠杆"] > 0


@pytest.mark.parametrize("method", ["ewma", "window"])
def test_attribution_adds_up(method):
    weekly = make_weekly(260)
    res = run_backtest(weekly, Params(cov_method=method, cost_bps=5))
    summary, yearly = attribution(res)
    total = (res.nav.iloc[-1] - 1) * 100
    # 各项（四类资产 + 现金 − 成本）加总正好等于总收益
    assert np.isclose(summary.drop(index="合计")["累计贡献"].sum(), total)
    assert np.isclose(summary.loc["合计", "累计贡献"], total)
    # 逐年：各项加总等于当年收益（复利口径）
    assert np.allclose(yearly.drop(columns="合计").sum(axis=1), yearly["合计"])
    assert np.allclose(yearly["合计"].values, calendar_returns(res).values * 100)
    # 逐年各项按年初净值加权后，再加回去等于累计贡献
    start_nav = res.nav.shift(1).reindex(res.returns.index).groupby(res.returns.index.year).first()
    assets = summary.loc[[LABELS[a] for a in ASSETS]]
    for a in ASSETS:
        assert np.isclose((yearly[LABELS[a]] * start_nav).sum(), assets.loc[LABELS[a], "累计贡献"])
    assert np.isclose(assets["风险占比%"].sum(), 100)
    assert np.allclose(assets["其中·按平均仓位"] + assets["其中·仓位变动"], assets["累计贡献"])
    assert (summary.loc["交易成本", "累计贡献"] < 0) and (summary.loc["现金收益", "累计贡献"] > 0)
