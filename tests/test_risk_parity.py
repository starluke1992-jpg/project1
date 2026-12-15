import json

import numpy as np
import pandas as pd
import pytest

from risk_parity import Params, erc_weights, risk_contributions, run_backtest, target_weights
from risk_parity.engine import estimate_cov, ewma_cov
from risk_parity.data import daily_excess_returns, parse_sina, parse_yahoo, weekly_returns
from risk_parity.engine import (ASSETS, LABELS, V1_ASSETS, V2_ASSETS, asset_returns, class_budgets,
                                target_positions, trend_signal)
from risk_parity.report import (attribution, calendar_returns, compare_nav, grouped_attribution, load_nav_csv,
                                perf_stats, position_sizing)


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


def test_parse_yahoo_summer_time():
    # 外汇日线的时间戳是伦敦零点：夏天是前一天 23:00 UTC，meta 里的 gmtoffset 却是冬令时的 0
    raw = json.dumps({"chart": {"result": [{
        "meta": {"gmtoffset": 0, "exchangeTimezoneName": "Europe/London"},
        "timestamp": [1719788400, 1719874800, 1704153600],  # 2024-07-01、07-02（夏令时）、2024-01-02 伦敦零点
        "indicators": {"quote": [{"close": [1.07, 1.08, 1.10]}]},
    }]}}).encode()
    s = parse_yahoo(raw)
    assert list(s.index) == [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-07-01"), pd.Timestamp("2024-07-02")]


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


# ---------------- V2：全球风险平价 + 趋势跟踪 ----------------

def make_weekly_v2(n=260, seed=0):
    """合成的 V2 周度面板：股票、债券、商品各有一个共同因子，黄金独立。"""
    rng = np.random.default_rng(seed)
    f = rng.normal(size=(n, 3))
    spec = {  # 列名: (因子, 因子载荷, 个别波动)，年化
        "CN_EQ": (0, 0.12, 0.13), "US_EQ": (0, 0.12, 0.09), "JP_EQ": (0, 0.12, 0.11), "IN_EQ": (0, 0.10, 0.11),
        "CN_30Y": (1, 0.05, 0.03), "CN_10Y": (1, 0.02, 0.012), "US_30Y": (1, 0.08, 0.11),
        "US_10Y": (1, 0.04, 0.055), "CN_COMM": (2, 0.10, 0.11), "GL_COMM": (2, 0.12, 0.13), "GOLD": (None, 0, 0.15),
    }
    out = {}
    for c, (k, b, sd) in spec.items():
        x = rng.normal(size=n) * sd + (b * f[:, k] if k is not None else 0)
        out[c] = x / np.sqrt(52) + 0.0005
    return pd.DataFrame(out, index=pd.date_range("2019-01-04", periods=n, freq="W-FRI"))


def test_class_budgets():
    assert np.allclose(class_budgets(V1_ASSETS), 0.25)
    b = dict(zip(V2_ASSETS, class_budgets(V2_ASSETS)))
    assert np.isclose(sum(b.values()), 1.0)
    assert np.isclose(b["CN_EQ"], 1 / 16) and np.isclose(b["IN_EQ"], 1 / 16)
    assert np.isclose(b["BOND"], 1 / 8) and np.isclose(b["US_BOND"], 1 / 8) and np.isclose(b["GL_COMM"], 1 / 8)
    assert np.isclose(b["GOLD"], 1 / 4)


def test_params_defaults_and_validation():
    assert Params().trend_weight == 0.0 and Params(strategy="v2").trend_weight == 0.25
    assert Params(strategy="v2", trend_weight=0.0).trend_weight == 0.0
    assert np.allclose(Params().risk_budgets(), 0.25)
    with pytest.raises(ValueError):
        Params(strategy="v3")
    with pytest.raises(ValueError):
        Params(trend_weight=1.5)
    with pytest.raises(ValueError):
        Params(strategy="v2", budgets=(0.25, 0.25, 0.25, 0.25))


def test_trend_signal():
    X = np.zeros((60, 3))
    X[:, 0] = 0.01                  # 一直涨
    X[:, 1] = -0.01                 # 一直跌
    X[:, 2] = -0.01
    X[-4:, 2] = 0.05                # 长期跌、最近 4 周大涨：4 周和 13 周看涨，26 周和 52 周看跌
    assert np.allclose(trend_signal(X, (4, 13, 26, 52)), [1.0, -1.0, 0.0])
    assert np.allclose(trend_signal(X, (4, 13, 26)), [1.0, -1.0, 1 / 3])
    with pytest.raises(ValueError):
        trend_signal(X[:40], (4, 13, 26, 52))


def test_v2_risk_parity_part_matches_class_budgets():
    hist = asset_returns(make_weekly_v2(), "30y", "v2").iloc[:150]
    p = Params(strategy="v2", trend_weight=0.0, max_leverage=100)
    w, tw = target_positions(hist, p)
    S = estimate_cov(hist, p)
    assert np.allclose(tw, 0)
    assert np.isclose(np.sqrt(w @ S @ w), 0.16)
    assert np.allclose(risk_contributions(w, S), class_budgets(V2_ASSETS), atol=1e-6)


def test_trend_part_follows_signal():
    hist = asset_returns(make_weekly_v2(seed=3), "30y", "v2").iloc[:150]
    p = Params(strategy="v2", trend_weight=0.5, max_leverage=100)
    w, tw = target_positions(hist, p)
    S = estimate_cov(hist, p)
    sig = trend_signal(hist.values, p.trend_lookbacks)
    on = sig != 0
    assert on.any() and np.all(np.sign(tw[on]) == np.sign(sig[on])) and np.allclose(tw[~on], 0)
    # 趋势仓位 ∝ 信号 × √预算 / 波动
    ratio = tw[on] / (sig[on] * np.sqrt(class_budgets(V2_ASSETS)[on]) / np.sqrt(np.diag(S))[on])
    assert np.allclose(ratio, ratio[0])
    assert np.isclose(np.sqrt(w @ S @ w), 0.16)  # 混合之后整体仍按目标波动缩放


def test_pure_trend_without_signal_is_flat():
    rng = np.random.default_rng(5)
    X = pd.DataFrame(rng.normal(0, 0.02, size=(60, 9)), columns=V2_ASSETS)
    X.iloc[-2] = -0.02
    X.iloc[-1] = 0.01               # 1 周看涨、2 周看跌：信号全是 0
    p = Params(strategy="v2", trend_weight=1.0, trend_lookbacks=(1, 2))
    w, tw = target_positions(X, p)
    assert np.allclose(w, 0) and np.allclose(tw, 0)


def test_v2_no_lookahead():
    weekly = make_weekly_v2()
    shocked = weekly.copy()
    t = weekly.index[150]
    shocked.loc[t] = shocked.loc[t] * 40
    p = Params(strategy="v2")
    a, b = run_backtest(weekly, p), run_backtest(shocked, p)
    pd.testing.assert_frame_equal(a.weights.loc[:t], b.weights.loc[:t])
    pd.testing.assert_frame_equal(a.trend_weights.loc[:t], b.trend_weights.loc[:t])
    assert not np.allclose(a.weights.loc[weekly.index[151]], b.weights.loc[weekly.index[151]])


def test_v2_backtest_basics():
    weekly = make_weekly_v2()
    res = run_backtest(weekly, Params(strategy="v2"))
    assert res.assets == V2_ASSETS and list(res.next_weights.index) == list(V2_ASSETS)
    assert res.weights.index[0] == weekly.index[52]   # 最长回看 52 周
    assert np.allclose(res.nav.iloc[1:].values, np.cumprod(1 + res.returns.values))
    assert (res.weights.abs().sum(axis=1) <= 6.0 + 1e-9).all()
    r10 = asset_returns(weekly, "10y", "v2")
    assert np.allclose(r10["US_BOND"], weekly["US_10Y"]) and np.allclose(r10["BOND"], weekly["CN_10Y"])
    with pytest.raises(KeyError):
        run_backtest(make_weekly(), Params(strategy="v2"))  # V1 的面板里没有海外资产


def test_foreign_lag_and_usd_cash():
    idx = pd.bdate_range("2024-01-01", periods=30)     # 2024-01-01 是周一
    rng = np.random.default_rng(7)
    cols = ("CN_EQ", "GOLD", "COMM_NF", "COMM_EC", "COMM_SM", "T", "TL",
            "US_EQ", "JP_EQ", "IN_EQ", "US_30Y", "US_10Y", "GL_COMM")
    px = pd.DataFrame({c: 100 * np.cumprod(1 + rng.normal(0, 0.01, 30)) for c in cols}, index=idx)
    px["USD_CASH"] = 5.04                               # 年化 5.04%
    cash = 0.0504 / 252
    d0 = daily_excess_returns(px, cash_rate=0.0, foreign_lag=0)
    d1 = daily_excess_returns(px, cash_rate=0.0, foreign_lag=1)
    r = px["US_EQ"].pct_change() - cash
    assert np.allclose(d0["US_EQ"].reindex(idx).iloc[1:], r.iloc[1:])
    thu, fri, mon = idx[3], idx[4], idx[5]
    assert thu.dayofweek == 3 and mon.dayofweek == 0
    assert np.isclose(d1.loc[fri, "US_EQ"], r.loc[thu])  # 周四的收盘算到周五
    assert np.isclose(d1.loc[mon, "US_EQ"], r.loc[fri])  # 周五的收盘算到下周一
    # 日经在 A股收盘前就收盘了：不挪日期，也不减美元现金
    assert np.allclose(d1["JP_EQ"].reindex(idx).iloc[1:], px["JP_EQ"].pct_change().iloc[1:])
    # 只下载 V1 数据时不出现海外列
    assert "US_EQ" not in daily_excess_returns(px.drop(columns="USD_CASH"))


def test_v2_attribution_adds_up():
    res = run_backtest(make_weekly_v2(), Params(strategy="v2"))
    total = (res.nav.iloc[-1] - 1) * 100
    summary, _ = attribution(res)
    assert np.isclose(summary.loc["合计", "累计贡献"], total)
    assert np.isclose(summary.drop(index="合计")["累计贡献"].sum(), total)
    by_class, by_sleeve = grouped_attribution(res, "class"), grouped_attribution(res, "sleeve")
    assert list(by_class.columns) == ["股票", "债券", "商品", "黄金", "现金", "成本", "合计"]
    for g in (by_class, by_sleeve):
        assert np.isclose(g.loc["全程", "合计"], total)
        assert np.allclose(g.drop(index="全程")["合计"].values, calendar_returns(res).values * 100)
        assert np.allclose(g.drop(columns="合计").sum(axis=1), g["合计"])
    # 风险平价部分 + 趋势部分 = 各类资产合计
    assert np.allclose(by_sleeve["风险平价"] + by_sleeve["趋势"], by_class[["股票", "债券", "商品", "黄金"]].sum(axis=1))
    assert np.isclose(by_class.loc["全程", "股票"],
                      summary.loc[["A股", "美股", "日股", "印度股"], "累计贡献"].sum())
    # V1 没有趋势部分
    assert np.allclose(grouped_attribution(run_backtest(make_weekly()), "sleeve")["趋势"], 0)


def test_compare_nav_handles_missing_week():
    res = run_backtest(make_weekly())
    nav = res.nav.drop(res.nav.index[60])  # 对比序列缺了一周
    stats, hy = compare_nav(res, nav)
    assert stats["重叠区间"].endswith(f"（{len(res.returns)} 周）")
    assert np.isclose(stats["周度相关系数"], 1.0) and np.isclose(stats["对比序列对策略的 beta"], 1.0, atol=1e-4)
    assert abs(stats["年化 alpha"]) < 1e-4
    assert np.allclose(hy["差值（对比−策略）"], 0, atol=1e-2)


def test_position_sizing_v2():
    res = run_backtest(make_weekly_v2(), Params(strategy="v2"))
    t = position_sizing(res, 5_000_000, {"TL": 115.0, "T": 108.0, "IF": 3900.0, "AU": 600.0})
    assert list(t["资产"]) == [res.labels[a] for a in V2_ASSETS]
    assert t.loc[t["资产"] == "美国国债", "参考实现"].item().startswith("TLT")


@pytest.mark.parametrize("strategy", ["v1", "v2"])
def test_plot_smoke(tmp_path, strategy):
    from risk_parity.plot import plot_backtest

    weekly = make_weekly() if strategy == "v1" else make_weekly_v2()
    out = tmp_path / f"{strategy}.png"
    plot_backtest(run_backtest(weekly, Params(strategy=strategy)), str(out))
    assert out.stat().st_size > 10_000
