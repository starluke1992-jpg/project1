"""V3（四引擎）的测试：都用合成数据，不联网。"""
import numpy as np
import pandas as pd
import pytest

from risk_parity import v3_data
from risk_parity.v3 import (A_ASSETS, B_ASSETS, CN_COMM_FUT, V3Params, _buffer, _Ctx, _precompute,
                            class_attribution, diversification, engine_a, engine_b, engine_c, engine_d,
                            engine_attribution, engine_stats, ewma_corr, run_v3)
from risk_parity.v3_data import CLASSES_V3, SINA_FUT, shift_bdays

VOL = {"股票": 0.18, "债券": 0.05, "外汇": 0.08, "商品": 0.25, "黄金": 0.15, "波动率": 0.7}


def make_v3(T=170, seed=0, late=40):
    """合成周度面板：所有 V3 资产，国内期货晚 late 周才开始有数据；外加信号用数据。"""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2016-01-01", periods=T, freq="W-FRI")
    common = rng.normal(0, 0.01, T)
    cols = {}
    for a, cls in CLASSES_V3.items():
        v = VOL[cls] / np.sqrt(52)
        if a in ("US_2Y", "CN_2Y"):
            v /= 3
        r = 0.3 * common * (VOL[cls] / 0.18) + rng.normal(0, v, T)
        if a in SINA_FUT:
            r[:late] = np.nan
        cols[a] = r
    weekly = pd.DataFrame(cols, index=idx)
    carry = pd.DataFrame(rng.normal(0.02, 0.05, (T, len(SINA_FUT))), index=idx, columns=list(SINA_FUT))
    carry.iloc[:late] = np.nan
    yields = pd.DataFrame({k: 3 + np.cumsum(rng.normal(0, 0.05, T)) for k in
                           ("USD_CASH", "UST_5Y_YLD", "UST_10Y_YLD", "UST_30Y_YLD")}, index=idx)
    sig = {"carry": carry, "yields": yields,
           "vix": pd.Series(20 + np.cumsum(rng.normal(0, 1, T)), index=idx).clip(lower=9),
           "dxy_ret": pd.Series(rng.normal(0, 0.01, T), index=idx),
           # 引擎 B 的宏观因子：缓慢变化、在 ±1 之间
           "cn_macro": pd.DataFrame({k: np.tanh(np.cumsum(rng.normal(0, 0.2, T)))
                                     for k in ("G", "I", "K", "L", "S_CU", "S_AL", "S_RB", "S_SC")}, index=idx)}
    return weekly, sig


def make_ctx(weekly, sig, p, t=None):
    R = weekly.copy()
    pre = _precompute(R, sig, p)
    R["CN_COMM"] = pre["basket_ret"]
    t = R.index[-1] if t is None else t
    avail = [a for a in weekly.columns if pre["count"].at[t, a] >= p.min_history and np.isfinite(pre["sd_w"].at[t, a])]
    sigma = pre["sd_w"].loc[t, avail] * np.sqrt(52)
    C = ewma_corr(R[avail].loc[:t].iloc[-p.window:].values, p.halflife)
    cov = pd.DataFrame(C * np.outer(sigma, sigma), index=avail, columns=avail)
    return _Ctx(t, set(avail), sigma, cov, pre), R


@pytest.fixture(scope="module")
def data():
    return make_v3()


@pytest.fixture(scope="module")
def result(data):
    weekly, sig = data
    return run_v3(weekly, sig, V3Params())


def test_ewma_corr_matches_pandas_without_gaps():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(120, 4)) @ np.array([[1, 0.5, 0, 0], [0, 1, 0.3, 0], [0, 0, 1, 0.2], [0, 0, 0, 1]])
    C = ewma_corr(X, 18)
    ref = pd.DataFrame(X).ewm(halflife=18).corr().iloc[-4:].values
    assert np.allclose(C, ref, atol=1e-10)


def test_ewma_corr_with_missing_history_is_valid():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(100, 5))
    X[:60, 3] = np.nan            # 第 4 个资产后来才有数据
    C = ewma_corr(X, 18)
    assert np.allclose(np.diag(C), 1)
    assert np.linalg.eigvalsh(C).min() > 0
    assert np.all(np.abs(C) <= 1 + 1e-12)


def test_build_continuous_has_no_roll_jump(monkeypatch, tmp_path):
    """主力从 RB2105 换到 RB2110 时，新合约比老合约便宜 5%：拼出来的收益不应该有 −5% 的跳空。"""
    d = pd.bdate_range("2021-03-01", periods=10)
    old = pd.DataFrame({"close": 100.0 + np.arange(10), "oi": 1000.0}, index=d)
    new = pd.DataFrame({"close": 95.0 + np.arange(10), "oi": 2000.0 + np.arange(10)}, index=d)
    main = pd.concat([old.iloc[:5], new.iloc[5:]])
    frames = {"RB0": main, "RB2105": old, "RB2110": new}
    empty = pd.DataFrame(columns=["close", "oi"], index=pd.DatetimeIndex([]))
    monkeypatch.setattr(v3_data, "_sina", lambda sym, cache, refresh: frames.get(sym, empty))
    out = v3_data.build_continuous("RB", (5, 10), tmp_path, today=pd.Timestamp("2021-04-01"))
    assert list(out["contract"].iloc[4:6]) == ["RB2105", "RB2110"]
    assert out["ret"].iloc[5] == pytest.approx(new["close"].iloc[5] / new["close"].iloc[4] - 1)
    assert out["ret"].min() > 0          # 价格每天都在涨，换月那天也不例外
    # 主力是 RB2105 时，下一个合约 RB2110 更便宜（贴水）：展期收益为正，按 5 个月年化
    assert out["carry"].iloc[0] == pytest.approx(np.log(100 / 95) / (5 / 12))


def test_buffer_rules():
    prev = pd.Series({"a": 1.0, "b": 1.0, "c": 1.0, "d": 1.0})
    target = pd.Series({"a": 1.1, "b": 1.5, "c": -0.5, "e": 0.3})
    out = _buffer(target, prev, 0.2)
    assert out["a"] == 1.0           # 变化 10% < 20%：不交易
    assert out["b"] == 1.5           # 变化 50%：交易
    assert out["c"] == -0.5          # 反向：交易
    assert out["d"] == 0.0           # 平仓：交易
    assert out["e"] == 0.3           # 开仓：交易


def test_engines_are_unit_vol(data):
    weekly, sig = data
    p = V3Params(b_strength="off")
    ctx, R = make_ctx(weekly, sig, p)
    others = {"A": engine_a(ctx, p), "B": engine_b(ctx, p), "C": engine_c(ctx, p, R)}
    d, h = engine_d(ctx, p, others)
    for name, w in {**others, "D": d}.items():
        assert len(w) > 0, name
        assert ctx.vol(w) == pytest.approx(1.0, rel=1e-9), name
    assert 0.0 <= h <= 1.0


def test_engine_b_keeps_signal_strength(data):
    """保留信号强弱：仓位和满风险版本方向相同、只差一个系数；系数 = 实际仓位的波动 ÷ 满分仓位的波动。"""
    weekly, sig = data
    ctx, _ = make_ctx(weekly, sig, V3Params())
    full = engine_b(ctx, V3Params(b_strength="off"))
    w = engine_b(ctx, V3Params(b_strength="absolute"))
    assert w.equals(engine_b(ctx, V3Params()))    # relative 的换算在 run_v3 里做
    assert list(w.index) == list(full.index)
    k = w / full
    assert np.allclose(k, k.iloc[0])
    assert 0 < k.iloc[0] < 1                      # 合成数据里信号不全是满分
    assert ctx.vol(w) == pytest.approx(k.iloc[0], rel=1e-9)
    # 宏观分和自身趋势都是 0
    ctx.pre["cn_macro"] = ctx.pre["cn_macro"] * 0
    ctx.pre["cum"] = {L: df * 0 for L, df in ctx.pre["cum"].items()}
    assert len(engine_b(ctx, V3Params())) == 0    # 没有任何信号：空仓，不会被放大到满风险


def test_engine_b_relative_strength(data):
    """相对强弱：本周强度 ÷ 过去 window 周（含本周）的平均强度。"""
    from risk_parity.v3 import _b_relative
    weekly, sig = data
    ctx, _ = make_ctx(weekly, sig, V3Params())
    w = engine_b(ctx, V3Params(b_strength="absolute"))
    k = ctx.vol(w)
    seen = [0.2, 0.6]
    out = _b_relative(ctx, w, seen, window=2)
    assert seen == [0.2, 0.6, pytest.approx(k)]
    assert np.allclose(out, w / ((0.6 + k) / 2))
    assert _b_relative(ctx, w * 0 + 0, [], window=3).eq(0).all()   # 强度一直是 0：不放大
    assert len(_b_relative(ctx, w.iloc[:0], seen, window=2)) == 0 and len(seen) == 3


def test_v3_b_strength_modes(data):
    """relative 时引擎 B 的平均风险和满风险版本相近，absolute 时明显更低。"""
    weekly, sig = data
    vols = {}
    for mode in ("relative", "absolute", "off"):
        r = run_v3(weekly, sig, V3Params(engines=("B",), b_strength=mode))
        vols[mode] = r.engine_returns["B"].std()      # 引擎 B 单独运行（目标 10%）的实际波动
    assert vols["absolute"] < 0.8 * vols["relative"]
    assert vols["relative"] == pytest.approx(vols["off"], rel=0.25)


def test_v3_explicit_start_matches_default(data, result):
    """指定建仓日 = 默认的建仓日时，结果和默认完全相同（引擎 B 的相对强弱也用建仓日之前的历史）。"""
    weekly, sig = data
    r = run_v3(weekly, sig, V3Params(), start=result.nav.index[0])
    pd.testing.assert_series_equal(r.nav, result.nav)


def test_engine_b_macro_mapping(data):
    """真实宏观数据的映射：增长向上做多股票和工业品、做空国债；资金变松做多国债和黄金。"""
    from risk_parity.v3 import _b_macro_data
    weekly, sig = data
    ctx, _ = make_ctx(weekly, sig, V3Params())
    m = ctx.pre["cn_macro"] = ctx.pre["cn_macro"].copy()
    assets = sorted(a for a in B_ASSETS if a in ctx.avail)
    m.loc[ctx.t] = 0.0
    m.loc[ctx.t, "G"] = 1.0
    g = _b_macro_data(ctx, assets)
    assert g["CN_EQ"] == pytest.approx(0.25) and g["CN_10Y"] == pytest.approx(-0.25)
    assert g["CN_RB"] == pytest.approx(1 / 4)     # 黑色：G、I、K、S 的平均（螺纹钢有仓单）
    assert g["CN_I"] == pytest.approx(1 / 3)      # 铁矿石没有仓单：G、I、K 的平均
    assert g["CN_CU"] == pytest.approx(1 / 3) and g["CN_M"] == pytest.approx(1 / 2)
    assert g["GOLD"] == pytest.approx(-0.5) and g["CNY"] == pytest.approx(0.5)
    m.loc[ctx.t] = 0.0
    m.loc[ctx.t, "L"] = 1.0
    l = _b_macro_data(ctx, assets)
    assert l["CN_10Y"] == pytest.approx(0.25) and l["CN_EQ"] == pytest.approx(0.25)
    assert l["GOLD"] == pytest.approx(0.5) and l["CNY"] == pytest.approx(-0.5)
    m.loc[ctx.t, "S_CU"] = 1.0                    # 沪铜仓单收缩：只影响沪铜
    s = _b_macro_data(ctx, assets)
    assert s["CN_CU"] == pytest.approx(1 / 3) and s["CN_AL"] == 0.0
    m.loc[ctx.t, "K"] = np.nan                    # 缺宏观数据时 B 不运行
    assert _b_macro_data(ctx, assets) is None
    assert len(engine_b(ctx, V3Params())) == 0


def test_engine_b_only_trades_china(data):
    weekly, sig = data
    p = V3Params()
    ctx, _ = make_ctx(weekly, sig, p)
    w = engine_b(ctx, p)
    assert set(w.index) <= set(B_ASSETS)


def test_engine_a_trends_only_overseas(data):
    # 趋势和截面动量只做海外市场；国内只有商品期货，来自展期收益部分
    weekly, sig = data
    p = V3Params()
    ctx, _ = make_ctx(weekly, sig, p)
    w = engine_a(ctx, p)
    assert set(w.index) <= set(A_ASSETS) | set(CN_COMM_FUT)
    assert any(a in w.index for a in CN_COMM_FUT) and any(a in w.index for a in A_ASSETS)
    assert not {"CN_EQ", "CN_EQ500", "CN_10Y", "GOLD"} & set(w.index)


def test_shift_bdays_merges_weekend_sessions():
    # 周五 +1%、周六特别交易日 +2%：挪一个交易日后都落在下周一，复利合并
    r = pd.Series([0.01, 0.02, -0.01], index=pd.to_datetime(["2025-01-31", "2025-02-01", "2025-02-03"]))
    s = shift_bdays(r, 1)
    assert list(s.index) == list(pd.to_datetime(["2025-02-03", "2025-02-04"]))
    assert s.iloc[0] == pytest.approx(1.01 * 1.02 - 1) and s.iloc[1] == pytest.approx(-0.01)


def test_engine_b_breakout_guard(data):
    """某个商品 4 周内暴涨（超过 2 倍标准差）时，引擎 B 不应该持有它的空头。"""
    weekly, sig = data
    w2 = weekly.copy()
    w2.iloc[-4:, w2.columns.get_loc("CN_RB")] = 0.08
    p = V3Params()
    ctx, _ = make_ctx(w2, sig, p)
    assert engine_b(ctx, p).get("CN_RB", 0.0) >= 0.0


def test_engine_c_looks_through_basket(data):
    weekly, sig = data
    p = V3Params()
    ctx, R = make_ctx(weekly, sig, p)
    w = engine_c(ctx, p, R)
    assert "CN_COMM" not in w.index
    fut = [a for a in w.index if a in CN_COMM_FUT]
    assert len(fut) >= 8
    bw = ctx.pre["basket_w"].loc[ctx.t].dropna()
    ratio = w[fut] / bw[fut]
    assert np.allclose(ratio, ratio.iloc[0])       # 各期货的仓位按篮子权重分配
    assert ratio.iloc[0] > 0                       # 风险平价只做多


def test_engine_d_hedge_turns_on_with_equity_risk(data):
    weekly, sig = data
    p = V3Params()
    ctx, _ = make_ctx(weekly, sig, p)
    eq = [a for a in ctx.avail if CLASSES_V3[a] == "股票"]
    heavy = {"X": ctx.unit(pd.Series(1.0, index=eq) / ctx.sigma[eq])}       # 其他引擎全是股票多头
    light = {"X": ctx.unit(pd.Series(1.0, index=["US_10Y"]) / ctx.sigma[["US_10Y"]])}
    w_heavy, h_heavy = engine_d(ctx, p, heavy)
    _, h_light = engine_d(ctx, p, light)
    assert h_heavy > h_light
    assert h_heavy > 0 and w_heavy.get("VIX_FUT", 0) > 0


def test_v3_nav_and_attribution_add_up(result):
    res = result
    assert np.allclose(res.nav.iloc[1:].values, np.cumprod(1 + res.returns.values))
    assert np.allclose(res.contrib.sum(axis=1) - res.cost, res.excess)
    att = class_attribution(res)
    cal = (1 + res.returns).groupby(res.returns.index.year).prod() - 1
    years = [y for y in att.index if y != "全程"]
    assert np.allclose(att.loc[years, "合计"].values, cal.loc[years].values * 100)
    assert att.loc["全程", "合计"] == pytest.approx((res.nav.iloc[-1] - 1) * 100)
    eng = engine_attribution(res)
    assert eng.loc["全程", "合计"] == pytest.approx((res.nav.iloc[-1] - 1) * 100)


def test_v3_engine_contrib_adds_up(result):
    ec = result.engine_contrib
    assert np.allclose(ec.sum(axis=1), result.contrib.sum(axis=1))


def test_v3_no_lookahead(data):
    weekly, sig = data
    p = V3Params()
    base = run_v3(weekly, sig, p)
    cut = weekly.index[-10]
    w2 = weekly.copy()
    w2.loc[w2.index > cut] = w2.loc[w2.index > cut] * -3 + 0.02      # 改掉 cut 之后的收益
    alt = run_v3(w2, sig, p)
    common = base.weights.index[base.weights.index <= cut]
    cols = base.weights.columns.union(alt.weights.columns)   # 之后才开仓的资产只出现在其中一边
    a = base.weights.reindex(columns=cols, fill_value=0.0).loc[common]
    b = alt.weights.reindex(columns=cols, fill_value=0.0).loc[common]
    pd.testing.assert_frame_equal(a, b)


def test_v3_engine_subset_and_stats(data, result):
    weekly, sig = data
    only_c = run_v3(weekly, sig, V3Params(engines=("C",)))
    assert set(only_c.engine_contrib.columns) == {"C", "缓冲偏差"}
    st = engine_stats(result)
    assert len(st) == 4
    div = diversification(result)
    assert 1.0 <= div["有效独立押注数"] <= 4.0 + 1e-9


def test_v3_fixed_scale(data):
    weekly, sig = data
    dyn = run_v3(weekly, sig, V3Params())
    assert dyn.scale.index.equals(dyn.weights.index) and (dyn.scale > 0).all()   # 每周都记了缩放系数
    # 只取 1 周平均的固定缩放就是动态缩放
    one = run_v3(weekly, sig, V3Params(scale="fixed", scale_window=1))
    pd.testing.assert_frame_equal(one.weights, dyn.weights)
    # 缩放前的合并仓位和缩放方式无关：从动态缩放系数倒推每周的事前波动，固定缩放就是它的滚动平均
    fix = run_v3(weekly, sig, V3Params(scale="fixed", scale_window=8))
    exante = 0.16 / dyn.scale
    expected = 0.16 / exante.rolling(8, min_periods=1).mean()
    pd.testing.assert_series_equal(fix.scale, expected, check_names=False)
    assert not np.allclose(fix.scale.values, dyn.scale.values)


def test_v3_engine_weights(data, result, monkeypatch):
    weekly, sig = data
    # 全部写 1 就是等权
    ones = run_v3(weekly, sig, V3Params(engine_weights={"A": 1, "B": 1, "C": 1, "D": 1}))
    pd.testing.assert_frame_equal(ones.weights, result.weights)
    # 只看相对大小
    c3 = run_v3(weekly, sig, V3Params(engine_weights={"C": 3}))
    c6 = run_v3(weekly, sig, V3Params(engine_weights={"A": 2, "B": 2, "C": 6, "D": 2}))
    pd.testing.assert_frame_equal(c3.weights, c6.weights)
    assert not np.allclose(c3.weights.reindex_like(result.weights).fillna(0).values, result.weights.values)
    # 各引擎都是事前波动 1 的仓位，C 的权重是 3，等于把 C 的仓位放大 3 倍再等权合成（尾部保护看到的组合也一样）
    from risk_parity import v3
    orig = v3.engine_c
    monkeypatch.setattr(v3, "engine_c", lambda ctx, p, R: orig(ctx, p, R) * 3)
    big_c = run_v3(weekly, sig, V3Params())
    pd.testing.assert_frame_equal(c3.weights, big_c.weights)
    pd.testing.assert_series_equal(c3.hedge_state, big_c.hedge_state)
    # 引擎贡献仍然加总等于组合
    assert np.allclose(c3.engine_contrib.sum(axis=1), c3.contrib.sum(axis=1))


def test_engine_d_hedge_uses_engine_weights(data):
    weekly, sig = data
    ctx, _ = make_ctx(weekly, sig, V3Params())
    eq = [a for a in ctx.avail if CLASSES_V3[a] == "股票"]
    others = {"C": ctx.unit(pd.Series(1.0, index=eq) / ctx.sigma[eq])}       # C 全是股票多头
    _, h_more = engine_d(ctx, V3Params(engine_weights={"C": 5}), others)
    _, h_less = engine_d(ctx, V3Params(engine_weights={"D": 5}), others)
    assert h_more >= h_less and h_more > 0


def test_v3_params_validation():
    with pytest.raises(ValueError):
        V3Params(engines=("A", "X"))
    with pytest.raises(ValueError):
        V3Params(hedge_band=(0.5, 0.2))
    with pytest.raises(ValueError):
        V3Params(scale="static")
    with pytest.raises(ValueError):
        V3Params(scale="fixed", scale_window=0)
    with pytest.raises(ValueError):
        V3Params(engine_weights={"E": 1})
    with pytest.raises(ValueError):
        V3Params(engine_weights={"C": 0})
    with pytest.raises(ValueError):
        V3Params(engine_weights={"C": float("nan")})
    with pytest.raises(ValueError):
        V3Params(engines=("A", "B"), engine_weights={"C": 2})
    with pytest.raises(ValueError):
        V3Params(b_signal="macro")
    with pytest.raises(ValueError):
        V3Params(b_lags=())
    with pytest.raises(ValueError):
        V3Params(b_lags=(0, -30))
    with pytest.raises(ValueError):
        V3Params(b_strength=True)
    with pytest.raises(ValueError):
        V3Params(b_strength_window=0)


def test_cli_engine_weights():
    import argparse
    from risk_parity.__main__ import _engine_weights, _weights_text
    assert _engine_weights("c=3") == {"C": 3.0}
    assert _engine_weights("A=1, B=0.5,C=2") == {"A": 1.0, "B": 0.5, "C": 2.0}
    for bad in ("C", "C=0", "E=1", "C=x", ""):
        with pytest.raises(argparse.ArgumentTypeError):
            _engine_weights(bad)
    assert _weights_text("ABCD", None) == "等权"
    assert _weights_text("ABCD", {"C": 3.0}) == "1:1:3:1"
    assert _weights_text("C", {"C": 3.0}) == "等权"


def test_cli_b_options():
    import argparse
    from risk_parity.__main__ import _days
    assert _days("0,30,60") == (0, 30, 60)
    assert _days("0") == (0,)
    for bad in ("", "-5", "x"):
        with pytest.raises(argparse.ArgumentTypeError):
            _days(bad)


def test_plot_v3_smoke(result, tmp_path):
    from risk_parity.plot import plot_v3
    out = tmp_path / "v3.png"
    plot_v3(result, str(out))
    assert out.stat().st_size > 10_000
