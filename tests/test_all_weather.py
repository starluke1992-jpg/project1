import numpy as np
import pandas as pd
import pytest

from all_weather import AllWeather, Config, EqualWeight, FixedWeights, RiskParity, risk_budget, risk_contributions, run
from all_weather.backtest import rebalance_dates
from all_weather.data import clean_prices
from all_weather.universe import MARKETS, QUADRANTS
from all_weather.weights import portfolio_vol


def random_cov(n, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, n))
    corr = a @ a.T
    d = np.sqrt(np.diag(corr))
    corr = corr / np.outer(d, d)
    vols = rng.uniform(0.02, 0.30, n)
    return corr * np.outer(vols, vols)


QMAP = {"增长↑": ["EQ", "CMD"], "增长↓": ["BOND", "ILB"], "通胀↑": ["ILB", "CMD", "GOLD"], "通胀↓": ["EQ", "BOND"]}
ASSETS = ["EQ", "BOND", "ILB", "CMD", "GOLD"]


def random_prices(n=900, seed=3):
    rng = np.random.default_rng(seed)
    vols = np.array([0.18, 0.06, 0.05, 0.20, 0.15]) / np.sqrt(252)
    rets = rng.normal(0.0002, 1, size=(n, len(ASSETS))) * vols
    idx = pd.bdate_range("2015-01-01", periods=n)
    return pd.DataFrame(100 * np.cumprod(1 + rets, axis=0), index=idx, columns=ASSETS)


# ---------- 风险预算求解器 ----------

def test_risk_budget_equalizes_contributions():
    cov = random_cov(7)
    w = risk_budget(cov)
    assert w.sum() == pytest.approx(1) and (w > 0).all()
    np.testing.assert_allclose(risk_contributions(w, cov), np.full(7, 1 / 7), atol=1e-8)


def test_risk_budget_custom_budget():
    cov = random_cov(5, seed=1)
    budget = np.array([0.4, 0.3, 0.1, 0.1, 0.1])
    np.testing.assert_allclose(risk_contributions(risk_budget(cov, budget), cov), budget, atol=1e-8)


def test_uncorrelated_assets_get_inverse_vol_weights():
    cov = np.diag([0.1, 0.2]) ** 2
    np.testing.assert_allclose(risk_budget(cov), [2 / 3, 1 / 3], atol=1e-10)


# ---------- 全天候 ----------

def test_all_weather_equal_quadrant_risk():
    cov = pd.DataFrame(random_cov(5, seed=2), index=ASSETS, columns=ASSETS)
    aw = AllWeather("aw", QMAP)
    w = aw.weights(cov)
    assert w.sum() == pytest.approx(1) and (w >= 0).all()
    assert set(aw.last_quadrant_risk) == set(QUADRANTS)
    for v in aw.last_quadrant_risk.values():
        assert v == pytest.approx(0.25, abs=1e-8)


def test_all_weather_skips_unavailable_assets_and_empty_quadrants():
    cov = pd.DataFrame(random_cov(3, seed=4), index=["EQ", "BOND", "GOLD"], columns=["EQ", "BOND", "GOLD"])
    aw = AllWeather("aw", QMAP)
    assert not aw.ready(["EQ", "BOND"])          # 通胀↑ 没有资产
    assert aw.ready(["EQ", "BOND", "GOLD"])
    w = aw.weights(cov)
    assert list(w.index) == ["EQ", "BOND", "GOLD"]
    assert sum(aw.last_quadrant_risk.values()) == pytest.approx(1)


def test_vol_target_and_leverage_cap():
    cov = pd.DataFrame(random_cov(5, seed=5), index=ASSETS, columns=ASSETS)
    w = AllWeather("aw", QMAP, target_vol=0.10, max_leverage=100).weights(cov)
    assert portfolio_vol(w.values, cov.loc[w.index, w.index].values) == pytest.approx(0.10)
    capped = AllWeather("aw", QMAP, target_vol=5.0, max_leverage=2.0).weights(cov)
    assert capped.sum() == pytest.approx(2.0)
    rp = RiskParity("rp", tuple(ASSETS), target_vol=0.08, max_leverage=100).weights(cov)
    assert portfolio_vol(rp.values, cov.loc[rp.index, rp.index].values) == pytest.approx(0.08)


# ---------- 回测引擎 ----------

def test_rebalance_dates_are_period_ends():
    idx = pd.bdate_range("2024-01-01", "2024-04-15")
    got = rebalance_dates(idx, "M")
    assert list(got.strftime("%Y-%m-%d")) == ["2024-01-31", "2024-02-29", "2024-03-29", "2024-04-15"]


def test_levered_fixed_weight_accounting():
    """单一资产 2 倍杠杆、每天固定收益：净值 = 2·资产增长 − 负债增长，并扣掉建仓成本。"""
    r, cash, spread, cost_bps = 0.001, 0.0365, 0.0365, 10
    idx = pd.date_range("2024-01-01", "2024-02-20", freq="D")   # 自然日，每天计息 1 天
    prices = pd.DataFrame({"A": (1 + r) ** np.arange(len(idx))}, index=idx)
    cfg = Config(lookback=5, cost_bps=cost_bps, financing_spread=spread)
    res = run(prices, pd.Series(cash, index=idx), [FixedWeights("2x", {"A": 2.0})], cfg)["2x"]
    assert res.nav.index[0] == pd.Timestamp("2024-01-31")       # 只有一次调仓（1 月末）
    k = np.arange(len(res.nav))
    borrow = (cash + spread) / 365
    expected = (1 - 2.0 * cost_bps / 1e4) * (2 * (1 + r) ** k - (1 + borrow) ** k)
    np.testing.assert_allclose(res.nav.values, expected, rtol=1e-12)
    assert res.turnover.iloc[0] == pytest.approx(2.0)


def test_unlevered_portfolio_earns_cash_on_idle_weight():
    idx = pd.date_range("2024-01-01", "2024-02-20", freq="D")
    prices = pd.DataFrame({"A": np.ones(len(idx))}, index=idx)   # 价格不变
    res = run(prices, pd.Series(0.0365, index=idx), [FixedWeights("half", {"A": 0.5})],
              Config(lookback=5, cost_bps=0))["half"]
    k = np.arange(len(res.nav))
    np.testing.assert_allclose(res.nav.values, 0.5 + 0.5 * (1 + 0.0001) ** k, rtol=1e-12)


def test_no_lookahead():
    """截掉后面的数据，前面的净值必须完全不变。"""
    prices = random_prices()
    cash = pd.Series(0.02, index=prices.index)
    strategies = lambda: [AllWeather("aw", QMAP), AllWeather("aw10", QMAP, 0.10, 3.0),
                          RiskParity("rp", tuple(ASSETS)), EqualWeight("ew", tuple(ASSETS))]
    cfg = Config(lookback=120)
    full = run(prices, cash, strategies(), cfg)
    cut = run(prices.iloc[:650], cash.iloc[:650], strategies(), cfg)
    for name, res in cut.items():
        pd.testing.assert_series_equal(res.nav, full[name].nav.loc[res.nav.index])


def test_assets_join_after_lookback():
    prices = random_prices()
    prices.loc[: prices.index[400], "GOLD"] = np.nan              # 黄金晚上市
    res = run(prices, pd.Series(0.02, index=prices.index), [RiskParity("rp", tuple(ASSETS))],
              Config(lookback=120))["rp"]
    first_gold = res.weights.index[res.weights["GOLD"] > 0][0]
    assert prices.index.get_loc(first_gold) - 401 >= 120
    assert (res.weights.loc[: first_gold, "GOLD"].iloc[:-1] == 0).all()


# ---------- 数据清洗 ----------

def test_clean_prices_drops_zero_volume_and_split_spike():
    idx = pd.bdate_range("2022-08-01", periods=8)
    adj = [3.4, 3.5, 6.30, 6.32, 7.22, 6.30, 6.29, 6.35]   # 前两天上市前假价格；第 5 天拆分日期标错
    vol = [0, 0, 1e6, 1e6, 1e6, 1e6, 1e6, 1e6]
    out = clean_prices(pd.DataFrame({"adjclose": adj, "volume": vol}, index=idx), max_daily_move=0.105)
    assert out.index[0] == idx[2]
    assert out.loc[idx[4]] == 6.32
    assert out.pct_change().abs().max() < 0.02


def test_clean_prices_keeps_genuine_limit_moves():
    idx = pd.bdate_range("2015-07-06", periods=5)
    adj = [4.0, 3.6, 3.96, 4.0, 4.1]   # 跌停后涨停，都在 ±10% 以内，是真实行情
    out = clean_prices(pd.DataFrame({"adjclose": adj, "volume": [1e6] * 5}, index=idx), max_daily_move=0.105)
    np.testing.assert_allclose(out.values, adj)


# ---------- 资产池 ----------

@pytest.mark.parametrize("key", sorted(MARKETS))
def test_every_quadrant_has_assets(key):
    market = MARKETS[key]
    for q, tickers in market.quadrant_map.items():
        assert tickers, f"{key} {q} 没有资产"
    for a in market.assets:
        assert a.quadrants and set(a.quadrants) <= set(QUADRANTS)
    for weights in market.benchmarks.values():
        assert sum(weights.values()) == pytest.approx(1)
        assert set(weights) <= set(market.tickers) and set(weights) <= set(market.names)
