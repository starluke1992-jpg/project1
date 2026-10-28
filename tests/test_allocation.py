import numpy as np
import pandas as pd
import pytest

from allocation import (backtest, declines, during, erc_weights, fixed, load_assets, metrics, risk_parity, run,
                        sleeve_returns, trend_returns, yearly)
from allocation.__main__ import main
from allocation.backtest import rebalance_dates
from trend_signals import generate_signals, trades


def synthetic_assets(n=1200, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=n)
    close = 3000 * np.exp(np.cumsum(rng.normal(0, 0.015, n)))
    open_ = close * (1 + rng.normal(0, 0.003, n))
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.01, n))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.01, n))
    return pd.DataFrame({
        "open": open_, "high": high, "low": low, "close": close,
        "stock": close * np.exp(np.arange(n) * 0.02 / 243),
        "bond": 100 * np.exp(np.cumsum(rng.normal(0.0001, 0.001, n))),
        "gold": 300 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, n))),
    }, index=idx)


@pytest.fixture(scope="module")
def assets():
    return synthetic_assets()


@pytest.fixture(scope="module")
def rets(assets):
    return sleeve_returns(assets)


def test_trend_sleeve_follows_trades(assets):
    ohlc = assets[["open", "high", "low", "close"]]
    tr = trades(generate_signals(ohlc))
    r = trend_returns(ohlc, cost=0)
    ret = ohlc["close"].pct_change()
    assert set(tr["side"]) == {"long", "short"}
    held = pd.Series(False, index=ohlc.index)
    for t in tr.itertuples():
        seg = r.loc[t.entry_date:t.exit_date].iloc[1:]  # 开仓当天按收盘价成交，收益从下一天算起
        held[seg.index] = True
        if t.side == "long":
            assert (1 + seg).prod() == pytest.approx(t.exit_price / t.entry_price)
        else:
            np.testing.assert_allclose(seg, -ret[seg.index])
    assert (r[~held] == 0).all()


def test_trend_cost_per_unit_of_position_change(assets):
    ohlc = assets[["open", "high", "low", "close"]]
    pos = generate_signals(ohlc)["position"]
    paid = trend_returns(ohlc, cost=0) - trend_returns(ohlc, cost=0.001)
    assert paid.sum() == pytest.approx(0.001 * pos.diff().abs().sum())


def test_cash_is_added_to_trend_sleeve(assets):
    with_cash = assets.assign(cash=1000 * 1.0001 ** np.arange(len(assets)))
    diff = sleeve_returns(with_cash)["trend"] - sleeve_returns(assets)["trend"]
    np.testing.assert_allclose(diff, 0.0001)
    # 货币基金指数开始得晚，不推迟回测起点，之前的日子不计现金收益
    late = with_cash.assign(cash=with_cash["cash"].where(with_cash.index >= "2016-01-01"))
    diff = sleeve_returns(late)["trend"] - sleeve_returns(assets)["trend"]
    assert len(diff) == len(sleeve_returns(assets))
    np.testing.assert_allclose(diff[:"2016-01-01"], 0)
    np.testing.assert_allclose(diff["2016-01-02":], 0.0001)


def test_daily_rebalanced_fixed_weights_earn_weighted_returns(rets):
    bt = backtest(rets, fixed({"stock": 5, "bond": 3, "gold": 2}), rebalance="D", cost=0)
    expected = rets[["stock", "bond", "gold"]] @ np.array([0.5, 0.3, 0.2])
    np.testing.assert_allclose(bt["nav"].pct_change().iloc[1:], expected.iloc[1:])
    assert (bt["trend"] == 0).all()


def test_weights_drift_between_rebalances(rets):
    w = {"stock": 0.4, "bond": 0.4, "gold": 0.1, "trend": 0.1}
    bt = backtest(rets, fixed(w), rebalance="Y", cost=0)
    t0, t1 = rebalance_dates(rets.index, "Y")[:2]
    growth = (1 + rets.loc[t0:t1].iloc[1:]).prod()
    assert bt.index[0] == t0
    assert bt.loc[t1, "nav"] == pytest.approx(sum(w[k] * growth[k] for k in w))


def test_rebalance_cost_scales_nav_by_turnover(rets):
    free = backtest(rets, fixed({"stock": 0.6, "bond": 0.4}), cost=0)
    paid = backtest(rets, fixed({"stock": 0.6, "bond": 0.4}), cost=0.002)
    np.testing.assert_allclose(paid["turnover"], free["turnover"])
    np.testing.assert_allclose(paid["nav"], free["nav"] * np.cumprod(1 - 0.002 * free["turnover"]))
    assert free["turnover"].iloc[0] == pytest.approx(1)


def test_weights_must_match_columns(rets):
    with pytest.raises(ValueError, match="之和应为 1"):
        backtest(rets[["stock", "bond"]], fixed({"stock": 0.5, "gold": 0.5}))


def test_erc_weights_have_equal_risk_contributions():
    rng = np.random.default_rng(5)
    a = rng.normal(size=(4, 4)) * [0.2, 0.02, 0.15, 0.18]
    cov = a.T @ a + np.diag([1e-4, 1e-6, 1e-4, 1e-4])
    w = erc_weights(cov)
    contrib = w * (cov @ w)
    assert (w > 0).all() and w.sum() == pytest.approx(1)
    np.testing.assert_allclose(contrib, contrib.mean(), rtol=1e-6)


def test_erc_weights_are_inverse_vol_without_correlation():
    vol = np.array([0.25, 0.02, 0.15, 0.1])
    w = erc_weights(np.diag(vol ** 2))
    np.testing.assert_allclose(w, (1 / vol) / (1 / vol).sum())


def test_risk_parity_waits_for_lookback(rets):
    target = risk_parity(lookback=250)
    assert target(rets.iloc[:249]) is None
    bt = backtest(rets, target)
    first = [d for d in rebalance_dates(rets.index) if rets.index.get_loc(d) >= 249][0]
    assert bt.index[0] == first
    w = bt.drop(columns=["nav", "turnover"])
    np.testing.assert_allclose(w.sum(axis=1), 1)


def test_no_lookahead(assets):
    cut = pd.Timestamp("2018-06-14")  # 月中，不是调仓日
    full, full_w = run(sleeve_returns(assets))
    part, part_w = run(sleeve_returns(assets.loc[:cut]))
    pd.testing.assert_frame_equal(part, full.loc[:cut])
    pd.testing.assert_frame_equal(part_w, full_w.loc[:cut])


def test_run_aligns_all_columns(rets):
    navs, w = run(rets, lookback=120)
    assert list(navs.columns) == ["股票", "债券", "黄金", "趋势", "股债60/40", "固定权重", "风险平价"]
    assert (navs.iloc[0] == 1).all()
    assert navs.index[0] == w.index[0]
    assert navs.notna().all().all()


def test_declines():
    p = pd.Series([100, 90, 80, 75, 85, 92, 88, 70, 72, 100, 85, 82, 90, 110, 120, 60, 70, 65.0],
                  index=pd.bdate_range("2020-01-01", periods=18))
    ep = declines(p)
    # 100 → 75 跌 25%，反弹到 92（+22.7%）这段就结束，虽然没回到前高；
    # 92 → 70 是新的一段；100 → 82 只跌 18%，不算；120 → 60 还没反弹到位
    assert list(ep["peak"]) == [p.index[0], p.index[5], p.index[14]]
    assert list(ep["trough"]) == [p.index[3], p.index[7], p.index[15]]
    np.testing.assert_allclose(ep["depth"], [-0.25, 70 / 92 - 1, -0.5])
    assert list(ep["ended"]) == [True, True, False]


def test_during_and_yearly():
    idx = pd.to_datetime(["2020-12-31", "2021-06-30", "2021-12-31", "2022-06-30", "2022-12-30"])
    navs = pd.DataFrame({"a": [1, 1.2, 1.5, 1.2, 1.8], "b": [1, 1, 1.1, 1.21, 1.1]}, index=idx)
    ep = pd.DataFrame({"peak": [idx[2]], "trough": [idx[3]], "depth": [-0.2], "ended": [True]})
    np.testing.assert_allclose(during(navs, ep).iloc[0], [-0.2, 0.1])
    y = yearly(navs)  # 起点是 2020 年最后一个交易日，2020 年略去
    assert list(y.index) == [2021, 2022]
    np.testing.assert_allclose(y["a"], [0.5, 0.2])
    np.testing.assert_allclose(y["b"], [0.1, 0.0])


def test_metrics():
    idx = pd.to_datetime(["2020-01-01", "2020-07-01", "2021-01-01", "2021-07-02", "2021-12-31"])
    m = metrics(pd.DataFrame({"a": [1, 2, 1, 3, 4.0]}, index=idx))
    assert m.loc["a", "最大回撤"] == pytest.approx(-0.5)
    assert m.loc["a", "年化收益"] == pytest.approx(4 ** (365.25 / (idx[-1] - idx[0]).days) - 1)


def test_load_assets_requires_columns(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"date": ["2020-01-02"], "close": [1.0]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="缺少列"):
        load_assets(path)


def test_cli(tmp_path, capsys, assets):
    prices, png = tmp_path / "assets.csv", tmp_path / "allocation.png"
    assets.to_csv(prices, index_label="date")
    main(["--prices", str(prices), "--plot", str(png), "--lookback", "120"])
    out = capsys.readouterr().out
    for text in ("全区间", "下跌段", "逐年收益", "风险平价的权重", "固定权重：股票 40%"):
        assert text in out
    assert png.stat().st_size > 10_000
