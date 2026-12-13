"""评估模块 1–5：趋势过滤检验、捕获率与市场环境、收益归因、压力情景、复制度检验。"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from allocation.backtest import month_ends, run_backtest
from allocation.strategies import RPConfig, risk_parity
from research import attribution, capture, replication, stress, trend_eval
from research.__main__ import main as research_main
from research.evaluate import _weekly_nav, evaluate_plan_a
from research.synthetic import synthetic_panel

TD = 252


def _random_regimes(n=1500, seed=0):
    """长短随机的上涨/下跌段 + 噪声。返回 (日期, 是否上涨段, 日超额收益)。"""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2010-01-01", periods=n)
    up = np.empty(n, dtype=bool)
    i = 0
    while i < n:
        k = int(rng.integers(60, 250))
        up[i:i + k] = rng.random() < 0.5
        i += k
    x = np.where(up, 0.4, -0.4) / TD + 0.10 / np.sqrt(TD) * rng.standard_normal(n)
    return idx, up, pd.DataFrame({"a": x}, index=idx)


# ---------- 1. 趋势过滤检验 ----------

def test_to_daily_signal_takes_effect_two_days_later():
    idx = pd.bdate_range("2024-01-01", periods=10)
    sig = pd.DataFrame({"a": [1.0, 0.0]}, index=[idx[2], idx[6]])
    d = trend_eval.to_daily(sig, idx)["a"]
    assert d.iloc[:4].isna().all()
    assert (d.iloc[4:8] == 1.0).all() and (d.iloc[8:] == 0.0).all()


def test_extract_trades_returns_and_partial_flags():
    idx = pd.bdate_range("2024-01-01", periods=8)
    e = pd.Series([1, 1, 0, 0.5, 0.5, 0, 1, 1], index=idx, dtype=float)
    x = pd.Series([0.01, 0.02, 0.05, 0.04, -0.02, 0.03, 0.01, -0.01], index=idx)
    w = pd.Series([0.10, 0.12, 0.0, 0.05, 0.06, 0.0, 0.20, 0.20], index=idx)
    t = trend_eval.extract_trades(e, x, w)
    assert list(t["天数"]) == [2, 2, 2]
    assert t["裸收益"].iloc[0] == pytest.approx(1.01 * 1.02 - 1)
    assert t["裸收益"].iloc[1] == pytest.approx(1.02 * 0.99 - 1)          # 半仓：暴露 0.5
    assert t["组合贡献"].iloc[1] == pytest.approx(0.05 * 0.04 - 0.06 * 0.02)
    assert t["开仓权重"].iloc[2] == pytest.approx(0.20)
    assert list(t["完整"]) == [True, True, False]                          # 最后一笔没平仓
    t2 = trend_eval.extract_trades(e, x, w, held_before=True)
    assert list(t2["完整"]) == [False, True, False]                        # 第一笔开在区间之前


def test_trade_stats_and_payoff_decomposition():
    t = pd.DataFrame({
        "开始": pd.bdate_range("2024-01-01", periods=5), "结束": pd.bdate_range("2024-01-01", periods=5),
        "天数": [10, 20, 5, 5, 3],
        "裸收益": [0.10, 0.05, -0.02, -0.04, 0.50],
        "组合贡献": [0.010, 0.004, -0.002, -0.006, 0.05],
        "开仓权重": [0.10, 0.08, 0.10, 0.15, 0.10],
        "完整": [True, True, True, True, False],
    })
    st = trend_eval.trade_stats(t)
    assert st["笔数"] == 4                                                  # 不完整的那笔不计
    assert st["胜率"] == pytest.approx(0.5)
    assert st["赔率"] == pytest.approx(0.075 / 0.03)
    assert st["盈亏比"] == pytest.approx(0.15 / 0.06)
    assert st["每笔期望"] == pytest.approx(0.0225)
    assert st["盈利笔持有天数"] == pytest.approx(15)
    d = trend_eval.payoff_decomposition(t)
    assert d["开仓权重比"] == pytest.approx(0.09 / 0.125)
    assert d["加权赔率"] == pytest.approx(d["开仓权重比"] * d["裸赔率"] * d["修正项C"])


def test_in_out_returns_groups_by_exposure():
    idx = pd.bdate_range("2024-01-01", periods=6)
    e = pd.DataFrame({"a": [1, 1, 0.5, 0.5, 0, 0]}, index=idx, dtype=float)
    x = pd.DataFrame({"a": [0.01, 0.03, 0.0, 0.02, -0.01, -0.03]}, index=idx)
    io = trend_eval.in_out_returns(e, x).loc["a"]
    assert io["在场时间"] == pytest.approx(4 / 6)
    assert io["满仓期年化超额"] == pytest.approx(0.02 * TD)
    assert io["半仓期年化超额"] == pytest.approx(0.01 * TD)
    assert io["空仓期年化超额"] == pytest.approx(-0.02 * TD)
    assert io["空仓减满仓"] == pytest.approx(-0.04 * TD)


def test_circular_shift_keeps_invalid_days_and_exposure_mix():
    col = np.array([1, 1, 0, 0, 0.5, 9, 1, 0], dtype=float)
    valid = np.array([True, True, True, True, True, False, True, True])
    out = trend_eval._shift_valid(col, valid, 3)
    assert out[5] == 9
    assert sorted(out[valid]) == sorted(col[valid])
    assert not np.array_equal(out, col)


def test_timing_null_detects_real_timing():
    idx, up, x = _random_regimes()
    w = pd.DataFrame({"a": 1.0}, index=idx)
    e = pd.DataFrame({"a": up.astype(float)}, index=idx)                   # 完美择时
    res = trend_eval.timing_null(w, e, x, pd.Series(True, index=idx), n=99, seed=1)
    assert res["actual"]["夏普"] > res["unfiltered"]["夏普"]
    assert res["sharpe_p"] <= 0.05
    assert res["spread"].loc["a", "p值（随机不差于真实的比例）"] <= 0.05


def test_timing_null_ignores_signals_outside_window():
    idx, up, x = _random_regimes()
    w = pd.DataFrame({"a": 1.0}, index=idx)
    mask = pd.Series(idx >= idx[500], index=idx)
    e1 = pd.DataFrame({"a": up.astype(float)}, index=idx)
    e2 = e1.copy()
    e2.iloc[:500] = 1.0 - e2.iloc[:500]                                    # 只改区间外的信号
    r1 = trend_eval.timing_null(w, e1, x, mask, n=20, seed=3)
    r2 = trend_eval.timing_null(w, e2, x, mask, n=20, seed=3)
    pd.testing.assert_frame_equal(r1["null"], r2["null"])
    assert r1["actual"] == r2["actual"]


def test_ma_mom_filter_times_long_trends():
    rng = np.random.default_rng(5)
    idx = pd.bdate_range("2008-01-01", "2016-12-30")
    n = len(idx)
    drift = np.repeat(np.resize([1.0, -1.0], n // 500 + 1), 500)[:n] * 0.4 / TD
    total = pd.DataFrame({"a": drift + 0.15 / np.sqrt(TD) * rng.standard_normal(n)}, index=idx)
    cash = pd.Series(0.0, index=idx)
    hist = trend_eval.exposure_history(total, cash, month_ends(idx), RPConfig(trend="ma_mom"))
    io = trend_eval.in_out_returns(trend_eval.to_daily(hist, idx), total).loc["a"]
    assert io["满仓期年化超额"] > 0 > io["空仓期年化超额"]


def test_exposure_history_matches_strategy_targets():
    panel = synthetic_panel(start="2010-01-01", end="2013-12-31")
    dates = month_ends(panel.total.index)
    cfg = RPConfig(trend="ma_mom")
    res = run_backtest(panel.excess, panel.cash, risk_parity(panel.classes, cfg), dates)
    expo = trend_eval.exposure_history(panel.total, panel.cash, dates, cfg)
    tgt = res.targets.reindex(index=expo.index, columns=expo.columns)
    ok = tgt.notna() & expo.notna()
    assert ok.to_numpy().sum() > 100
    assert ((tgt[ok] > 0) == (expo[ok] > 0))[ok].all().all()


# ---------- 2. 捕获率与市场环境 ----------

def test_to_periodic_compounds():
    r = pd.Series(0.01, index=pd.bdate_range("2024-01-01", periods=30))
    assert (1 + capture.to_periodic(r, "W")).prod() == pytest.approx(1.01 ** 30)
    assert len(capture.to_periodic(r, "M")) == 2


def test_capture_stats_known_cases():
    rng = np.random.default_rng(0)
    b = capture.to_periodic(pd.Series(rng.normal(0.0003, 0.01, 600), index=pd.bdate_range("2020-01-01", periods=600)))
    st = capture.capture_stats(0.5 * b, b, 52)
    assert st["上行捕获"] == pytest.approx(0.5) and st["下行捕获"] == pytest.approx(0.5)
    assert st["相关性"] == pytest.approx(1.0) and st["贝塔"] == pytest.approx(0.5)
    asym = pd.Series(np.where(b > 0, 0.8, 0.2), index=b.index) * b
    st2 = capture.capture_stats(asym, b, 52)
    assert st2["上行捕获"] == pytest.approx(0.8) and st2["下行捕获"] == pytest.approx(0.2)
    assert capture.capture_stats(b, b, 52)["跟踪误差"] == pytest.approx(0.0)


def test_regime_labels_and_table():
    idx = pd.bdate_range("2024-01-01", "2024-04-30")
    m = idx.month
    eq = np.select([m == 1, m == 2, m == 3], [0.01, 0.01, -0.01], -0.01)
    bd = np.select([m == 1, m == 2, m == 3], [0.001, -0.001, 0.001], -0.001)
    total = pd.DataFrame({"e1": eq, "e2": eq, "b1": bd}, index=idx)
    labels = capture.regime_labels(total, {"e1": "equity", "e2": "equity", "b1": "bond"})
    assert list(labels) == ["股涨债涨", "股涨债跌", "股跌债涨", "股跌债跌"]
    tbl = capture.regime_table({"s": total["e1"]}, labels)
    assert tbl["月数"].sum() == 4 and tbl.loc["股跌债跌", "s·平均月收益"] < 0


# ---------- 3. 收益归因 ----------

def test_asset_contributions_add_up_to_portfolio_return():
    panel = synthetic_panel(start="2010-01-01", end="2013-12-31")
    res = run_backtest(panel.excess, panel.cash, risk_parity(panel.classes, RPConfig(trend="ma_mom")),
                       month_ends(panel.total.index), cost_bps=5.0, band_abs=0.01)
    c = attribution.asset_contributions(res, panel.excess, "full")
    assert c["交易成本"] < 0
    assert c.sum() == pytest.approx(res.returns.mean() * TD, abs=1e-10)
    by_class = attribution.class_contributions(c, panel.classes)
    assert by_class.sum() == pytest.approx(c.sum())


def test_ladder_steps_add_up():
    idx = pd.bdate_range("2012-01-02", periods=300)
    cash = pd.Series(0.0001, index=idx)
    rng = np.random.default_rng(1)
    steps = [(f"第{i}步", SimpleNamespace(returns=cash + rng.normal(0.0002 * i, 0.003, len(idx)), cash=cash))
             for i in range(3)]
    lad = attribution.ladder(steps, "dev")
    assert np.isnan(lad["这一步带来的超额"].iloc[0])
    total = lad["算术年化超额"].iloc[-1] - lad["算术年化超额"].iloc[0]
    assert lad["这一步带来的超额"].iloc[1:].sum() == pytest.approx(total)


# ---------- 4. 压力情景与集中度 ----------

def test_scenarios_only_inside_period_and_data():
    panel = synthetic_panel(start="2014-01-01", end="2019-12-31")
    tbl, skipped = stress.scenario_table({"x": panel.total["hs300"]}, panel.total, panel.classes, "dev")
    assert "2015 股灾" in tbl.index and "2018 贸易摩擦与 A 股熊市" in tbl.index
    assert any(s.startswith("2013 钱荒") and "没有数据" in s for s in skipped)
    assert any(s.startswith("2020 新冠冲击") and "不在评估区间内" in s for s in skipped)
    assert "股票（大类平均）" in tbl.columns


def test_window_return_and_drawdown():
    idx = pd.bdate_range("2024-01-01", periods=3)
    ret, mdd = stress._window_stats(pd.Series([0.10, -0.20, 0.05], index=idx), idx[0], idx[-1])
    assert ret == pytest.approx(1.1 * 0.8 * 1.05 - 1) and mdd == pytest.approx(-0.20)
    assert stress._window_stats(pd.Series([-0.10], index=idx[:1]), idx[0], idx[0])[1] == pytest.approx(-0.10)


def test_shock_impact_and_concentration():
    classes = {"e": "equity", "b": "bond"}
    shock = stress.SHOCKS["股债同跌"]
    assert stress.shock_impact(pd.Series({"e": 0.2, "b": 0.8}), classes, shock) == pytest.approx(-0.044)
    idx = pd.bdate_range("2012-01-02", periods=4)
    res = SimpleNamespace(weights=pd.DataFrame({"e": [0.3, 0.2, 0.1, 0.2], "b": [0.5, 0.7, 0.9, 0.6]}, index=idx))
    c = stress.concentration(res, classes, "dev")
    assert c["单一资产最高权重"] == pytest.approx(0.9) and c["对应资产"] == "b" and c["对应日期"] == idx[2]
    assert c["债券最高权重"] == pytest.approx(0.9) and c["债券平均权重"] == pytest.approx(0.675)
    st = stress.shock_table(res, classes, "dev")
    assert st.loc["债券权重最高那天", "长债大跌（收益率约 +60bp）"] == pytest.approx(-0.045)


# ---------- 5. 复制度检验 ----------

def test_replication_self_target_and_loader(tmp_path):
    rng = np.random.default_rng(2)
    idx = pd.bdate_range("2024-01-01", periods=300)
    r = pd.Series(rng.normal(0.0004, 0.005, len(idx)), index=idx)
    target, bench = _weekly_nav(r), _weekly_nav(pd.Series(rng.normal(0.0002, 0.008, len(idx)), index=idx))
    assert target.index[-1] == idx[-1]                                     # 用实际最后一个交易日
    st = replication.replication_stats(r, target, bench)
    assert st["相关性"] == pytest.approx(1.0) and st["策略对目标的贝塔"] == pytest.approx(1.0)
    assert st["跟踪误差（年化）"] == pytest.approx(0.0, abs=1e-12)
    assert st["策略累计收益"] == pytest.approx(st["目标累计收益"])
    assert st["策略下行捕获"] == pytest.approx(st["目标下行捕获"])
    p = tmp_path / "target.csv"
    pd.DataFrame({"fund": target, "peers": bench}).rename_axis("date").to_csv(p)
    t2, b2 = replication.load_target(p)
    assert t2.name == "fund" and b2.name == "peers" and len(t2) == len(target)
    t3, b3 = replication.load_target(p, target_col="peers", benchmark_col="fund")
    assert t3.name == "peers" and b3.name == "fund"
    assert "错误" in replication.replication_stats(r.iloc[100:], target)


# ---------- 整体 ----------

def test_evaluate_plan_a_end_to_end_on_synthetic():
    panel = synthetic_panel(start="2009-01-01", end="2019-03-29")
    text, results = evaluate_plan_a(panel, pd.Series(3.0, index=panel.assets), "dev", n_random=5, synthetic=True)
    for h in ("## 1. 趋势过滤检验", "## 2. 捕获率与市场环境", "## 3. 收益归因", "## 4. 压力情景与集中度",
              "## 5. 复制度检验"):
        assert h in text
    assert "nan" not in text.lower()
    replication_part = text.split("## 5. 复制度检验")[1].split("## 说明")[0]
    assert "跳过" not in replication_part and "| 方案A v1（均线+动量过滤） |" in replication_part


def test_evaluate_holdout_guard(capsys):
    assert research_main(["evaluate", "A", "--period", "full"]) == 2
    assert "--confirm-holdout" in capsys.readouterr().out
