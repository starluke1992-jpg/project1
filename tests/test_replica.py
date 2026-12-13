"""复制模型（replica/）：数据解析、主力换月、分配方法、负向趋势因子、引擎的"保持原持仓"、
每周调权 + 每日开关、事件对照和校准，全部用合成数据。"""
import json

import numpy as np
import pandas as pd
import pytest

from allocation.backtest import run_backtest, week_ends
from allocation.filters import negative_trend_score
from replica import calibrate as cal
from replica import report
from replica.build import ReplicaPanel, continuous_future
from replica.events import match_events, summarize, switches
from replica.hrp import (class_rp_weights, denoise_corr, full_load_weights, herc_weights, hrp_weights,
                         linkage_order)
from replica.model import (ReplicaConfig, asset_windows, gate_from_scores, held_from_gate, run_replica,
                           score_history, trend_score_history)
from replica.sources import contract_expiry_key, default_years, parse_sina, parse_yahoo

TD = 252


def synth_panel(n=420, seed=0, end="2026-12-11") -> ReplicaPanel:
    """4 个资产：eq1 稳定上涨，eq2 最后 40 天急跌，bond 低波动，gold 随机。最后一天是周五。"""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end=end, periods=n)
    vols = {"eq1": 0.20, "eq2": 0.25, "bond": 0.05, "gold": 0.15}
    ex = pd.DataFrame({a: rng.normal(0.0002, v / np.sqrt(TD), n) for a, v in vols.items()}, index=idx)
    ex["eq1"] += 0.001
    ex.iloc[-60:-40, ex.columns.get_loc("eq2")] = 0.004 + rng.normal(0, 0.005, 20)    # 急跌前先涨一段
    ex.iloc[-40:, ex.columns.get_loc("eq2")] = -0.01 + rng.normal(0, 0.005, 40)
    classes = {"eq1": "cn_equity", "eq2": "us_equity", "bond": "bond", "gold": "gold"}
    return ReplicaPanel(excess=ex, cash=pd.Series(0.015 / TD, index=idx),
                        activity=pd.DataFrame(1.0, index=idx, columns=ex.columns),
                        rolls=pd.DataFrame(False, index=idx, columns=ex.columns), classes=classes)


def rand_cov(n=6, seed=0, t=400):
    rng = np.random.default_rng(seed)
    common = rng.normal(size=(t, 1))
    r = 0.5 * common + rng.normal(size=(t, n))
    r = r * np.linspace(0.05, 0.3, n) / np.sqrt(TD)
    return np.cov(r, rowvar=False) * TD


# ---------- 数据解析和主力换月 ----------

def test_parse_yahoo_and_sina():
    yahoo = {"chart": {"result": [{
        "meta": {"exchangeTimezoneName": "Asia/Shanghai"},
        "timestamp": [1764811800, 1764898200, 1764898200],        # 2025-12-04、12-05（重复一条）
        "indicators": {"quote": [{"close": [1.0, 1.1, 1.1], "volume": [100, 200, 200]}],
                       "adjclose": [{"adjclose": [0.9, 1.0, 1.0]}]}}]}}
    df = parse_yahoo(json.dumps(yahoo))
    assert list(df.index.strftime("%Y-%m-%d")) == ["2025-12-04", "2025-12-05"]
    assert df["adjclose"].tolist() == [0.9, 1.0]
    sina = 'var _x=([{"d":"2026-01-05","o":"1","h":"1","l":"1","c":"118.5","v":"10","p":"2000"},' \
           '{"d":"2026-01-06","o":"1","h":"1","l":"1","c":"118.9","v":"12","p":"2100"}]);'
    df = parse_sina(sina)
    assert df["close"].tolist() == [118.5, 118.9] and df["oi"].tolist() == [2000, 2100]
    assert parse_sina("var _x=(null);").empty
    assert contract_expiry_key("TL2603") == 2603
    assert default_years(today=pd.Timestamp("2026-12-13")) == range(23, 28)


def test_continuous_future_rolls_forward_without_gaps():
    idx = pd.bdate_range("2026-01-05", periods=8)
    near = pd.DataFrame({"close": [100, 101, 102, 103, 104, 105, 106, 107.0],
                         "oi": [900, 800, 700, 500, 300, 200, 900, 900.0]}, index=idx)
    far = pd.DataFrame({"close": [110, 110.5, 111, 111.5, 112, 112.5, 113, 113.5],   # 比近月高 10%
                        "oi": [100, 300, 600, 600, 700, 800, 100, 100.0]}, index=idx)
    cf = continuous_future({"X2603": near, "X2606": far})
    # 第 3 天（下标 3）用的是第 2 天的持仓量：远月 600 < 近月 700，还是近月；第 4 天远月 600 > 500，换到远月
    assert cf["main"].tolist()[1:] == ["X2603", "X2603", "X2603", "X2606", "X2606", "X2606", "X2606"]
    assert cf["roll"].tolist() == [False, False, False, False, True, False, False, False]
    assert cf["ret"].iloc[4] == pytest.approx(112 / 111.5 - 1)        # 换月当天用新主力自己的涨跌，没有跳空
    assert cf["ret"].iloc[7] == pytest.approx(113.5 / 113 - 1)       # 近月持仓量又变大也不换回去
    assert cf["oi_total"].iloc[0] == 1000


# ---------- 分配方法 ----------

@pytest.mark.parametrize("fn", [hrp_weights, herc_weights,
                                lambda c: class_rp_weights(c, ["a", "a", "b", "b", "c", "c"])])
def test_allocation_weights_positive_and_sum_to_one(fn):
    w = fn(rand_cov())
    assert w.shape == (6,) and (w > 0).all()
    assert w.sum() == pytest.approx(1.0)


def test_class_rp_gives_each_class_equal_risk():
    cov = np.diag([0.2 ** 2] * 4)                   # 4 个不相关、波动相同的资产，第一类 1 个，第二类 3 个
    w = class_rp_weights(cov, ["a", "b", "b", "b"])
    assert w[1:].sum() / w[0] == pytest.approx(np.sqrt(3))
    assert w[1] == pytest.approx(w[2]) == pytest.approx(w[3])


def test_denoise_corr_properties():
    cov = rand_cov(n=8, seed=3)
    d = np.sqrt(np.diag(cov))
    corr = cov / np.outer(d, d)
    c = denoise_corr(corr, n_obs=60)
    assert np.allclose(c, c.T) and np.allclose(np.diag(c), 1.0)
    assert np.linalg.eigvalsh(c).min() > -1e-10
    v_old, v_new = np.linalg.eigh(corr)[1][:, -1], np.linalg.eigh(c)[1][:, -1]
    assert abs(v_old @ v_new) > 0.98                # 共同因子（最大特征值）保留下来
    assert denoise_corr(corr, n_obs=5) is corr       # 样本数不够时不处理


def test_linkage_order_keeps_blocks_together():
    corr = np.full((6, 6), 0.1)
    for block in ([0, 2, 4], [1, 3, 5]):
        corr[np.ix_(block, block)] = 0.8
    np.fill_diagonal(corr, 1.0)
    order = linkage_order(corr)
    assert sorted(order) == list(range(6))
    assert set(order[:3]) in ({0, 2, 4}, {1, 3, 5})


def test_full_load_weights_hit_target_vol_or_gross_cap():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2026-01-01", periods=200)
    hist = pd.DataFrame(rng.normal(0, 0.15 / np.sqrt(TD), (200, 3)), index=idx, columns=list("abc"))
    w, vol = full_load_weights(hist, target_vol=0.10, max_gross=4.0, min_history=100, denoise=False,
                               method="herc")
    cov = hist.cov().to_numpy() * TD
    assert np.sqrt(w.to_numpy() @ cov @ w.to_numpy()) == pytest.approx(0.10)
    calm = hist * 0.02                                # 年化波动只有 0.3%：要放大 30 倍以上，被 4 倍上限卡住
    w, _ = full_load_weights(calm, target_vol=0.10, max_gross=4.0, min_history=100, method="herc")
    assert w.sum() == pytest.approx(4.0)
    short = hist.iloc[:50]
    w, vol = full_load_weights(short, min_history=100)
    assert w.empty and np.isnan(vol)


# ---------- 负向趋势因子 ----------

def test_trend_score_history_matches_filter_function():
    rng = np.random.default_rng(1)
    n = 320
    idx = pd.bdate_range("2025-01-01", periods=n)
    r = np.r_[rng.normal(0.001, 0.01, 220), rng.normal(-0.004, 0.025, 100)]   # 后段下跌、波动放大
    price = pd.Series(100 * np.exp(np.cumsum(r)), index=idx)
    act = pd.Series(np.r_[np.full(220, 1000.0), np.full(100, 1800.0)], index=idx)  # 下跌时量放大
    for window in (15, 60):
        hist = trend_score_history(price, act, window=window)
        assert hist.iloc[:120].isna().all()
        for t in (150, 230, 260, 319):
            want = negative_trend_score(price.iloc[: t + 1], act.iloc[: t + 1], trend_window=window)
            assert hist.iloc[t] == pytest.approx(want)
    assert (trend_score_history(price, act, window=15).iloc[250:] < -1).any()   # 波动和量的惩罚确实触发过


def test_asset_windows_and_gate():
    cfg = ReplicaConfig(trend_window=15, class_windows=(("bond", 60),))
    wins = asset_windows(["eq1", "bond"], cfg, {"eq1": "cn_equity", "bond": "bond"})
    assert wins == {"eq1": 15, "bond": 60}
    assert asset_windows(["bond"], cfg, None) == {"bond": 15}
    scores = pd.DataFrame({"a": [np.nan, -0.5, 0.0, 1.0]})
    g = gate_from_scores(scores, 0.0)
    assert g["a"].tolist()[1:] == [0.0, 1.0, 1.0] and np.isnan(g["a"].iloc[0])
    assert held_from_gate(g)["a"].tolist()[2:] == [0.0, 1.0]


# ---------- 引擎：NaN 目标保持原持仓 ----------

def test_engine_keep_nan_keeps_drifted_position():
    idx = pd.bdate_range("2026-01-05", periods=6)
    ex = pd.DataFrame({"a": [0, 0, 0, 0.1, 0, 0], "b": 0.0}, index=idx, dtype=float)
    cash = pd.Series(0.0, index=idx)
    plan = {idx[0]: pd.Series({"a": 0.5, "b": 0.5}), idx[2]: pd.Series({"a": np.nan, "b": 0.2}),
            idx[4]: pd.Series({"b": 0.3})}

    def fn(ctx):
        return plan.get(ctx.date, pd.Series({"a": np.nan, "b": np.nan}))

    res = run_backtest(ex, cash, fn, idx, keep_nan=True)
    w = res.weights
    assert w.loc[idx[1]].tolist() == [0.5, 0.5]
    assert w.loc[idx[3], "a"] == pytest.approx(0.5 * 1.1 / 1.05)     # 第 3 天的涨幅留在仓位里，没被拉回 0.5
    assert w.loc[idx[3], "b"] == pytest.approx(0.2)
    assert w.loc[idx[5]].tolist() == pytest.approx([0.0, 0.3])        # 没返回的资产按 0 处理
    old = run_backtest(ex, cash, fn, idx)                              # 默认：NaN 当作 0
    assert old.weights.loc[idx[3], "a"] == 0.0


# ---------- 复制模型：每周调权 + 每日开关 ----------

def test_run_replica_reweights_weekly_and_only_switches_gated_assets_daily():
    panel = synth_panel()
    cfg = ReplicaConfig(trend_window=15, class_windows=(("bond", 60),), cov_window=60)
    start = panel.excess.index[200]
    res, gate, full, scores = run_replica(panel, cfg, start=str(start.date()))
    we = set(week_ends(panel.excess.index))
    signal_days = res.targets.index
    assert signal_days[0] == start
    assert set(full.index) == ({d for d in signal_days if d in we} | {start})
    checked_daily = 0
    for k, d in enumerate(signal_days[1:], start=1):
        tgt = res.targets.loc[d]
        g = gate.loc[d].fillna(0.0)
        if d in we:
            assert tgt.to_numpy() == pytest.approx((full.loc[d].fillna(0.0) * g).to_numpy())
            continue
        changed = g != gate.loc[signal_days[k - 1]].fillna(0.0)
        assert tgt[~changed].isna().all()                          # 开关没变的资产：保持原持仓
        last_full = full.loc[:d].iloc[-1]
        assert tgt[changed].to_numpy() == pytest.approx((last_full * g)[changed].to_numpy())
        if not changed.any():
            pos = panel.excess.index.get_loc(d)
            assert res.turnover.iloc[pos + 1] == 0.0               # 没有任何开关变化的第二天不交易
            checked_daily += 1
    assert checked_daily > 50
    # eq2 最后 40 天急跌：因子关掉后第二天清仓，不把它的权重分给别的资产
    off = gate["eq2"].iloc[-41:]
    d_off = off.index[(off == 0) & (off.shift(1) == 1)][0]
    nxt = panel.excess.index[panel.excess.index.get_loc(d_off) + 1]
    assert res.weights.loc[nxt, "eq2"] == 0.0
    assert res.weights.loc[d_off, "eq2"] > 0
    bond60 = trend_score_history(panel.prices()["bond"], panel.activity["bond"], window=60)
    pd.testing.assert_series_equal(scores["bond"], bond60, check_names=False)    # 国债用自己的 60 天窗口
    eq15 = trend_score_history(panel.prices()["eq1"], panel.activity["eq1"], window=15)
    pd.testing.assert_series_equal(scores["eq1"], eq15, check_names=False)


def test_current_state_next_targets_on_week_end():
    panel = synth_panel()
    cfg = ReplicaConfig(cov_window=60)
    res, gate, full, scores = run_replica(panel, cfg, start=str(panel.excess.index[200].date()))
    st = report.current_state(panel, res, gate, scores, full, cfg)
    d = panel.excess.index[-1]
    assert st.attrs["weekly"] and st.attrs["date"] == d
    full_now = cal.full_load_at(panel, d, cfg)
    want = (full_now * gate.loc[d].reindex(full_now.index).fillna(0.0)).reindex(st.index)
    assert st["下一交易日目标"].to_numpy() == pytest.approx(want.to_numpy())
    assert gate.loc[d, "eq2"] == 0 and st.loc["eq2", "下一交易日目标"] == 0.0   # 急跌的资产空仓
    held, tgt = st["当前持仓"], st["下一交易日目标"]
    assert (st.loc[(held > 0) & (tgt == 0), "动作"] == "清仓").all()
    assert (st.loc[(held == 0) & (tgt > 0), "动作"] == "加回").all()
    wk = report.weekly_class_weights(res, panel.classes, weeks=4)
    assert len(wk) == 4 and (wk["合计杠杆"] >= 0).all()
    sw = report.recent_switches(res, panel.excess.index[300])
    assert set(sw["动作"]) <= {"清仓", "加回"}
    nav = (1 + res.returns).cumprod()
    target = nav.groupby(nav.index.to_period("W-FRI")).tail(1).iloc[-30:]
    nv = report.nav_check(res, target, recent_points=10)
    assert nv.loc["整个重叠区间", "相关性"] == pytest.approx(1.0)
    assert len(report.weekly_nav_table(res, target, weeks=5)) == 5


# ---------- 事件对照和校准 ----------

def test_switches_and_event_matching():
    idx = pd.bdate_range("2026-03-02", periods=10)
    held = pd.DataFrame({"a": [1, 1, 1, 0, 0, 0, 0, 1, 1, 1], "b": [np.nan, 0, 0, 0, 1, 1, 1, 1, 0, 0]},
                        index=idx, dtype=float)
    sw = switches(held)
    assert list(zip(sw["date"], sw["asset"], sw["kind"])) == [
        (idx[3], "a", "exit"), (idx[4], "b", "entry"), (idx[7], "a", "entry"), (idx[8], "b", "exit")]
    ev = pd.DataFrame([
        {"date": idx[1], "end": pd.NaT, "asset": "a", "kind": "exit", "set": "calib", "tol": 3},   # 晚 2 天：对上
        {"date": idx[1], "end": pd.NaT, "asset": "b", "kind": "exit", "set": "calib", "tol": 3},   # 晚 7 天：没对上
        {"date": idx[3], "end": idx[6], "asset": "a", "kind": "out", "set": "valid", "tol": np.nan},
        {"date": idx[5], "end": idx[8], "asset": "a", "kind": "out", "set": "valid", "tol": np.nan},
        {"date": idx[0], "end": pd.NaT, "asset": "zz", "kind": "exit", "set": "valid", "tol": np.nan},
    ])
    m = match_events(ev, held)
    assert m["lag"].iloc[0] == 2 and m["score"].iloc[0] == 1.0
    assert m["lag"].iloc[1] == 7 and m["score"].iloc[1] == 0.0
    assert m["score"].iloc[2] == 1.0 and m["score"].iloc[3] == 0.5
    assert np.isnan(m["score"].iloc[4])
    s = summarize(m)
    assert s.loc["calib", "进出日期对上的比例"] == 0.5
    assert s.loc["valid", "持仓状态一致比例"] == 0.75


def test_gate_grid_recovers_parameters_that_generated_the_events():
    panel = synth_panel(seed=4)
    base = ReplicaConfig(class_windows=())
    scores = score_history(panel.prices(), panel.activity, ReplicaConfig(trend_window=20))
    held = held_from_gate(gate_from_scores(scores, 0.0))
    sw = switches(held.iloc[200:])
    assert len(sw) >= 5
    ev = pd.DataFrame({"date": sw["date"], "end": pd.NaT, "asset": sw["asset"], "kind": sw["kind"],
                       "set": "calib", "tol": 0})
    grid = cal.gate_grid(panel, ev, windows=(10, 20, 40), bond_windows=(None, 60), thresholds=(0.0, -1.0),
                         vol_mults=(1.2,), base=base)
    top = grid.iloc[0]
    assert (top["趋势窗口"], top["国债窗口"], top["阈值"]) == (20, 20, 0.0)
    assert top["calib·综合得分"] == 1.0


def test_allocation_fit_ranks_the_generating_method_first():
    panel = synth_panel(seed=5)
    d = panel.excess.index[-30]
    w = cal.full_load_at(panel, d, ReplicaConfig(method="class_rp", cov_window=60))
    disclosed = pd.DataFrame([
        {"date": d, "item": "债", "assets": "bond", "weight": w["bond"]},
        {"date": d, "item": "股", "assets": "eq1+eq2", "weight": w[["eq1", "eq2"]].sum()},
    ])
    fit = cal.allocation_fit(panel, disclosed, methods=("class_rp", "herc", "hrp"), windows=(60, 120))
    assert (fit["方法"].iloc[0], fit["风险窗口"].iloc[0]) == ("class_rp", 60)
    assert fit["平均相对误差"].iloc[0] == pytest.approx(0.0, abs=1e-12)
    assert cal.disclosed_row(disclosed) == {f"债 {d:%m-%d}": w["bond"], f"股 {d:%m-%d}": w[["eq1", "eq2"]].sum()}
