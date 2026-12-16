"""V3（四引擎）的测试：都用合成数据，不联网。"""
import numpy as np
import pandas as pd
import pytest

from risk_parity import v3_data
from risk_parity.v3 import (A_ASSETS, A_CARRY_GROUPS, B_ASSETS, CN_BOND_DURATION, CN_COMM_FUT, GL_COMM, US_BONDS,
                            V3Params, _a_carry, _a_trend, _buffer, _c_core, _cn_rotate, _Ctx, _precompute,
                            c_budgets, class_attribution, cn_duration_score, cn_split, diversification, engine_a,
                            engine_b, engine_c, engine_d, engine_attribution, engine_stats, ewma_corr, recent_vol,
                            run_v3)
from risk_parity.v3_data import CLASSES_V3, EQ_CARRY, FX_CCY, SINA_FUT, shift_bdays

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
    # 引擎 A 外汇、股指的年化持有收益：缓慢变化
    carry_a = pd.DataFrame({a: 0.02 * np.tanh(np.cumsum(rng.normal(0, 0.3, T))) for a in (*FX_CCY, *EQ_CARRY)},
                           index=idx)
    sig = {"carry": carry, "carry_a": carry_a, "yields": yields,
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
    p = V3Params(b_strength="off", a_caps=None)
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


def test_engine_a_trend_strength(data):
    # 连续强弱：同一板块、同样标准化的两个资产，趋势强的仓位（按风险）大；只看方向时一样大
    weekly, sig = data
    p = V3Params(trend_lookbacks=(52,))
    ctx, _ = make_ctx(weekly, sig, p)
    assets = ["EUR", "GBP", "JPY"]
    sig_ = ctx.sigma[assets]
    ctx.pre["cum"][52] = ctx.pre["cum"][52].copy()
    ctx.pre["cum"][52].loc[ctx.t, assets] = [0.25 * sig_["EUR"], 5.0 * sig_["GBP"], -1.0 * sig_["JPY"]]
    sq = pd.Series(1.0, index=assets)
    risk = lambda w: (w * sig_).abs()
    w = _a_trend(ctx, p, assets, sq, sig_)
    assert ctx.vol(w) == pytest.approx(1.0)
    assert np.sign(w["JPY"]) < 0 < w["EUR"]
    assert risk(w)["GBP"] / risk(w)["EUR"] == pytest.approx(1.0 / 0.125)    # 截断到 1 vs 0.25 / 2
    assert risk(w)["JPY"] / risk(w)["EUR"] == pytest.approx(0.5 / 0.125)
    w0 = _a_trend(ctx, V3Params(trend_lookbacks=(52,), a_trend="sign"), assets, sq, sig_)
    assert risk(w0)["GBP"] / risk(w0)["EUR"] == pytest.approx(1.0)


def test_engine_a_carry(data):
    weekly, sig = data
    p = V3Params()
    ctx, _ = make_ctx(weekly, sig, p)
    c = ctx.pre["carry_a"].loc[ctx.t]
    w = _a_carry(ctx, p)
    assert ctx.vol(w) == pytest.approx(1.0)
    assert (np.sign(w) == np.sign(c[w.index])).all()            # 持有收益为正做多、为负做空
    assert not set(w.index) & set(GL_COMM)                        # 海外商品 ETF 没有期限结构数据
    assert all(any(a in w.index for a in m) for m in A_CARRY_GROUPS.values())
    a = next(x for x in CN_COMM_FUT if x in w.index)               # 国内商品期货：近 4 周的中位数
    assert c[a] == pytest.approx(sig["carry"][a].loc[:ctx.t].iloc[-4:].median())
    y = sig["yields"].loc[ctx.t]                                    # 美国国债：收益率 − 现金利率
    assert c["US_10Y"] == pytest.approx((y["UST_10Y_YLD"] - y["USD_CASH"]) / 100)
    assert c["US_2Y"] == pytest.approx((y["UST_5Y_YLD"] - y["USD_CASH"]) * 1.75 / 4.75 / 100)
    assert c["EUR"] == pytest.approx(sig["carry_a"].loc[ctx.t, "EUR"])
    old = _a_carry(ctx, V3Params(a_carry="cn"))                    # 旧做法只用国内商品期货
    assert set(old.index) <= set(CN_COMM_FUT) and len(old) >= 6


def test_engine_a_caps(data):
    weekly, sig = data
    ctx, _ = make_ctx(weekly, sig, V3Params())
    free = engine_a(ctx, V3Params(a_caps=None))
    ev = 0.1
    for caps in ((0.3, 0.05), (0.6, 0.12), (1.5, 0.5, 4.0), (0.3, 0.05, 3.0)):   # 只有单品种上限；加合计上限
        capped = engine_a(ctx, V3Params(a_caps=caps))
        pos = capped * ev
        lim = pd.Series(np.where(pos.index.isin(US_BONDS), caps[0], caps[1]), index=pos.index)
        gross = caps[2] if len(caps) == 3 else np.inf
        assert ((free * ev).abs() > lim).any() or (free * ev).abs().sum() > gross   # 上限确实起作用
        assert (pos.abs() <= lim + 1e-9).all() and pos.abs().sum() <= gross + 1e-9
        v = ctx.vol(capped)
        assert v <= 1 + 1e-9
        full = bool((pos.abs() >= lim - 1e-9).all())                     # 每个品种都顶到了上限，放不大了
        assert v == pytest.approx(1.0) or full or pos.abs().sum() == pytest.approx(gross)   # 能补回风险就补回
        assert (np.sign(capped) == np.sign(free[capped.index])).all()
    wide = engine_a(ctx, V3Params(a_caps=(100.0, 100.0, 1000.0)))  # 上限够宽时和不设上限一样
    pd.testing.assert_series_equal(wide, free)


def test_parse_bis_and_short_rates():
    raw = b"FREQ,REF_AREA,TIME_PERIOD,OBS_VALUE\nD,US,2020-01-01,1.5\nD,US,2020-01-03,1.75\nD,XM,2020-01-01,0\n"
    bis = v3_data.parse_bis(raw)
    assert bis.loc["2020-01-03", "US"] == pytest.approx(0.0175)
    shibor = pd.Series(2.0, index=pd.bdate_range("2019-10-01", periods=70))
    r = v3_data.short_rates(bis, shibor, end="2020-01-06")
    assert r.loc["2020-01-02", "USD"] == pytest.approx(0.015)       # 按自然日向后填充
    assert r.loc["2020-01-06", "USD"] == pytest.approx(0.0175)
    assert r.loc["2020-01-06", "EUR"] == 0.0
    cny = r["CNY"].dropna()                                          # 一周 Shibor 过去 60 个交易日的平均
    assert cny.index[0] == shibor.index[59] and cny.iloc[0] == pytest.approx(0.02)


def test_dividend_yield_accrual_and_carry_rates():
    d = pd.bdate_range("2015-01-01", "2020-12-31")
    close = pd.Series(100.0, index=d)
    adj = close * np.exp(0.03 * (d - d[0]).days / 365.25)            # 每年 3% 的分红
    y = v3_data.dividend_yield(pd.DataFrame({"close": close, "adjclose": adj}))
    assert y.loc[:"2017-12-29"].isna().all() and y.loc["2018-01-02":].notna().all()
    assert y.iloc[-1] == pytest.approx(0.03, abs=1e-3)
    # 每个区间用区间开始时的利率：1 月 4 日的变化只影响之后开始的区间
    dates = pd.DatetimeIndex(["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"])
    rate = pd.Series([0.0365, 0.073], index=pd.DatetimeIndex(["2020-01-01", "2020-01-04"]))
    a = v3_data.accrual(dates, rate)
    assert list(a.index) == list(dates[1:])
    assert a.values == pytest.approx([0.0001, 0.0003, 0.0002])
    rates = pd.DataFrame({"USD": 0.05, "JPY": 0.0, "EUR": 0.02}, index=pd.date_range("2020-01-01", periods=10))
    c = v3_data.carry_rates(rates, {"EWJ": pd.Series(0.02, index=pd.bdate_range("2019-12-30", periods=3))})
    assert c["JPY"].iloc[0] == pytest.approx(-0.05) and c["EUR"].iloc[0] == pytest.approx(-0.03)
    assert c["JP_EQ"].iloc[-1] == pytest.approx(0.02)                # 股息率 − 日元利率，向后填充
    assert "GBP" not in c and "UK_EQ" not in c and "TW_EQ" not in c


def test_load_v3_weekly_carry_and_exec_delay(monkeypatch, tmp_path):
    """收益加上持有收益、成交晚一天的收益：用假数据检查加载流程，不联网。"""
    d = pd.bdate_range("2014-01-01", "2020-06-30")
    rng = np.random.default_rng(5)
    walk = lambda: pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.005, len(d)))), index=d)
    level = {"USD_CASH": 5.0, "UST_5Y_YLD": 5.5, "UST_10Y_YLD": 6.0, "UST_30Y_YLD": 6.5, "VIX": 20.0}
    prices = {}                       # 每个序列只生成一次，几次加载用同样的行情
    monkeypatch.setattr(v3_data, "_yahoo",
                        lambda name, t, cache, refresh: (pd.Series(level[name], index=d) if name in level
                                                         else prices.setdefault(name, walk())).rename(name))
    frame = pd.DataFrame({"close": 100.0, "adjclose": 100 * np.exp(0.03 * (d - d[0]).days / 365.25)}, index=d)
    monkeypatch.setattr(v3_data, "_yahoo_frame", lambda name, t, cache, refresh: frame)
    bis = pd.DataFrame({a: 0.0 for a in v3_data.BIS_AREAS.values()}, index=pd.date_range("2013-01-01", "2020-06-30"))
    bis["US"] = 0.05
    monkeypatch.setattr(v3_data, "_bis", lambda cache, refresh: bis)
    fut = pd.DataFrame({"ret": rng.normal(0, 0.01, len(d)), "carry": 0.01, "contract": "X"}, index=d)
    monkeypatch.setattr(v3_data, "build_continuous", lambda *a, **k: fut)
    monkeypatch.setattr(v3_data.cn_macro, "load_raw", lambda path: {"shibor": pd.Series(2.0, index=d)})

    w1, s1 = v3_data.load_v3_weekly(tmp_path)
    w0, s0 = v3_data.load_v3_weekly(tmp_path, carry_returns=False)
    span = slice("2016", "2019")
    # 日元：利率 0，美元 5%：做多日元每年少赚约 5%；人民币：2% − 5%
    assert (w1["JPY"] - w0["JPY"]).loc[span].mean() * 52 == pytest.approx(-0.05, abs=0.003)
    assert (w1["CNY"] - w0["CNY"]).loc[span].mean() * 52 == pytest.approx(-0.03, abs=0.003)
    # 日经：股息率 3% − 日元利率 0（3 年平均，2017 年起才有）；台湾没有数据，不变
    assert (w1["JP_EQ"] - w0["JP_EQ"]).loc["2018":"2019"].mean() * 52 == pytest.approx(0.03, abs=0.003)
    for a in ("TW_EQ", "US_EQ", "US_10Y", "WTI"):
        pd.testing.assert_series_equal(w1[a], w0[a])
    assert "carry_a" in s1 and "carry_a" not in s0
    assert s1["carry_a"].loc["2019-06-28", "JPY"] == pytest.approx(-0.05)
    assert s1["carry_a"].loc["2019-06-28", "US_EQ"] == pytest.approx(0.03 - 0.05, abs=1e-3)
    # 晚一天成交：盈亏 = 日收益往前挪一天再按周复利；周度超额收益（信号用）不变
    wd, sd = v3_data.load_v3_weekly(tmp_path, exec_delay=1)
    pd.testing.assert_frame_equal(wd, w1)
    daily = v3_data.load_v3_daily(tmp_path)[0]
    pd.testing.assert_frame_equal(sd["pnl"], v3_data.to_weekly(daily.shift(-1)).reindex(wd.index))
    assert "pnl" not in s1
    # 日度超额收益（引擎 C 的近期波动用）：和算周度收益的是同一份数据
    pd.testing.assert_frame_equal(s1["daily"], daily.loc[:w1.index[-1]])


def test_parse_sina_old():
    raw = (b'[["2010-03-01","1","2","0.5","100.5","1200"],["2010-03-02","1","2","0.5",null,"0"],'
           b'["0000-00-00","1","2","0.5","9","9"],["2010-03-03","1","2","0.5","0","15"],'
           b'["2010-03-03","1","2","0.5","101","16"]]')
    df = v3_data._parse_sina_old(raw)
    assert list(df.columns) == ["close", "volume"]
    assert list(df.index) == list(pd.to_datetime(["2010-03-01", "2010-03-02", "2010-03-03"]))
    assert df["close"].iloc[0] == 100.5 and df["volume"].iloc[0] == 1200
    assert np.isnan(df["close"].iloc[1])            # 收盘价缺失
    assert df["close"].iloc[2] == 101.0             # 同一天两行取后一行
    for empty in (b"null", b"", b"[]", b"<html>"):
        assert v3_data._parse_sina_old(empty).empty
    rows = b'var x=([{"d":"2010-03-01","o":"1","h":"1","l":"1","c":"100","v":"321","p":"55","s":"0"}]);'
    assert v3_data._parse_sina_frame(rows, "volume")["volume"].iloc[0] == 321
    assert v3_data._parse_sina_frame(rows)["oi"].iloc[0] == 55


def test_build_continuous_old_matches_on_volume(monkeypatch, tmp_path):
    """老合约没有持仓量：按收盘价和成交量识别主力。RB1009 收盘价和 RB1010 一样，但成交量对不上，不会被当成主力。
    RB1010 在周六有一条零星记录，主力连续那天没有行情，应该被忽略。"""
    d = pd.bdate_range("2010-03-01", periods=10)
    old = pd.DataFrame({"close": 100.0 + np.arange(10), "volume": 1000.0}, index=d)
    junk = pd.DataFrame({"close": [500.0], "volume": [4.0]}, index=pd.to_datetime(["2010-03-06"]))
    new = pd.DataFrame({"close": 95.0 + np.arange(10), "volume": 2000.0 + np.arange(10)}, index=d)
    twin = pd.DataFrame({"close": 95.0 + np.arange(10), "volume": 7.0}, index=d)
    main = pd.concat([old.iloc[:5], new.iloc[5:]])
    frames = {"RB0": main, "RB1005": old, "RB1009": twin, "RB1010": pd.concat([new, junk]).sort_index()}
    empty = pd.DataFrame(columns=["close", "volume"], index=pd.DatetimeIndex([]))
    monkeypatch.setattr(v3_data, "_sina_old", lambda sym, cache, main=False: frames.get(sym, empty))
    out = v3_data.build_continuous_old("RB", (5, 9, 10), tmp_path)
    assert list(out["contract"]) == ["RB1005"] * 5 + ["RB1010"] * 5
    assert out["ret"].iloc[5] == pytest.approx(new["close"].iloc[5] / new["close"].iloc[4] - 1)
    assert out["ret"].min() > 0                      # 换月那天没有跳空，周六的零星记录也不影响周一的收益
    assert pd.Timestamp("2010-03-06") not in out.index
    # 展期收益对下一个有价格的合约（RB1009，差 4 个月）算
    assert out["carry"].iloc[0] == pytest.approx(np.log(100 / 95) / (4 / 12))


def test_splice_before():
    new = pd.DataFrame({"ret": [np.nan, 0.01, 0.02], "carry": 0.1, "contract": "B"},
                       index=pd.to_datetime(["2019-01-02", "2019-01-03", "2019-01-04"]))
    idx = pd.to_datetime(["2008-12-31", "2009-01-05", "2018-12-29", "2018-12-31", "2019-01-03", "2019-01-04"])
    old = pd.DataFrame({"ret": [0.5, 0.03, 0.04, 0.05, 0.06, 0.07], "carry": 0.2, "contract": "A"}, index=idx)
    out = v3_data.splice_before(new, old)
    # 2009 年以前、周末（2018-12-29 是周六）、新数据开始以后的老数据都不要；新数据从第一个有收益的日子起
    assert list(out.index) == list(pd.to_datetime(["2009-01-05", "2018-12-31", "2019-01-03", "2019-01-04"]))
    assert list(out["ret"]) == [0.03, 0.05, 0.01, 0.02]
    assert list(out["contract"]) == ["A", "A", "B", "B"]
    empty = pd.DataFrame(columns=["ret", "carry", "contract"])
    assert v3_data.splice_before(new, empty) is new
    assert list(v3_data.splice_before(empty, old)["ret"]) == [0.03, 0.05, 0.06, 0.07]   # 没有新数据：老数据全用


def test_bond_proxy():
    """国债期货上市后、单合约数据开始前：ETF 超额收益 × 两者波动之比；上市以前仍是缺失。"""
    d = pd.bdate_range("2013-03-04", "2021-12-31")
    rng = np.random.default_rng(3)
    px = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.001, len(d)))), index=d)
    etf = px.pct_change() - 0.016 / v3_data.TRADING_DAYS
    daily = pd.DataFrame({"CN_10Y": (2 * etf).where(d >= "2019-01-02"), "US_EQ": 0.0}, index=d)
    out, k = v3_data.bond_proxy(daily, px, 0.016, listed={"CN_10Y": pd.Timestamp("2015-03-20")})
    assert k["CN_10Y"] == pytest.approx(2.0, rel=1e-3)     # 按周复利以后的波动之比，接近 2
    assert out["CN_10Y"].first_valid_index() == pd.Timestamp("2015-03-20")
    pd.testing.assert_series_equal(out["CN_10Y"].loc["2015-03-20":"2018-12-31"],
                                   k["CN_10Y"] * etf.loc["2015-03-20":"2018-12-31"], check_names=False)
    pd.testing.assert_series_equal(out["CN_10Y"].loc["2019-01-02":], daily["CN_10Y"].loc["2019-01-02":])
    pd.testing.assert_series_equal(out["US_EQ"], daily["US_EQ"])
    # 重合不到 52 周时不补
    short = daily.assign(CN_10Y=daily["CN_10Y"].where(d >= "2021-03-01"))
    out2, k2 = v3_data.bond_proxy(short, px, 0.016, listed={"CN_10Y": pd.Timestamp("2015-03-20")})
    assert k2 == {} and out2["CN_10Y"].first_valid_index() == pd.Timestamp("2021-03-01")


def test_load_v3_weekly_history_2010(monkeypatch, tmp_path):
    """history="2010"：商品期货接上老合约，国债期货从上市日起用国债 ETF 补；2019 年以后的数据不变。"""
    d = pd.bdate_range("2008-06-02", "2021-06-30")
    rng = np.random.default_rng(9)
    walk = lambda: pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.005, len(d)))), index=d)
    level = {"USD_CASH": 2.0, "UST_5Y_YLD": 2.5, "UST_10Y_YLD": 3.0, "UST_30Y_YLD": 3.5, "VIX": 20.0}
    prices = {}
    monkeypatch.setattr(v3_data, "_yahoo",
                        lambda name, t, cache, refresh: (pd.Series(level[name], index=d) if name in level
                                                         else prices.setdefault(name, walk())).rename(name))
    monkeypatch.setattr(v3_data, "_yahoo_frame",
                        lambda name, t, cache, refresh: pd.DataFrame({"close": 100.0, "adjclose": 100.0}, index=d))
    monkeypatch.setattr(v3_data, "_bis", lambda cache, refresh: pd.DataFrame({"US": 0.02}, index=d))
    monkeypatch.setattr(v3_data.cn_macro, "load_raw", lambda path: {"shibor": pd.Series(2.0, index=d)})
    late = d[d >= "2019-01-02"]
    fut = pd.DataFrame({"ret": rng.normal(0, 0.01, len(late)), "carry": 0.01, "contract": "X"}, index=late)
    old = pd.DataFrame({"ret": rng.normal(0, 0.01, len(d)), "carry": 0.02, "contract": "Y"}, index=d)
    monkeypatch.setattr(v3_data, "build_continuous", lambda *a, **k: fut)
    monkeypatch.setattr(v3_data, "build_continuous_old", lambda *a, **k: old)

    d19 = v3_data.load_v3_daily(tmp_path)[0]
    d10, c10 = v3_data.load_v3_daily(tmp_path, history="2010")[:2]
    assert d19["CN_RB"].first_valid_index() == pd.Timestamp("2019-01-02")
    assert d10["CN_RB"].first_valid_index() == pd.Timestamp("2009-01-01")
    pd.testing.assert_series_equal(d10["CN_RB"].loc[:"2018-12-31"].dropna(), old["ret"].loc["2009":"2018"],
                                   check_names=False, check_freq=False)
    assert c10["CN_RB"].loc["2010-06-01"] == 0.02 and c10["CN_RB"].loc["2020-06-01"] == 0.01
    # 国债期货：上市日起才有数据，用国债 ETF 补；30 年期仍是 10 年期 × 2.3
    for a in ("CN_5Y", "CN_10Y", "CN_2Y"):
        assert d10[a].first_valid_index() == v3_data.BOND_LISTED[a], a
    etf = prices["CN_BOND_ETF"].pct_change() - 0.016 / v3_data.TRADING_DAYS
    ratio = (d10["CN_10Y"] / etf).loc["2016"]
    assert ratio.std() < 1e-9 * ratio.abs().mean()
    pd.testing.assert_series_equal(d10["CN_30Y"].loc["2016"], 2.3 * d10["CN_10Y"].loc["2016"], check_names=False)
    # 2019 年以后、以及不受影响的资产不变
    pd.testing.assert_frame_equal(d10.loc["2019-01-02":], d19.loc["2019-01-02":])
    pd.testing.assert_series_equal(d10["US_EQ"].dropna(), d19["US_EQ"].dropna())
    w10, _ = v3_data.load_v3_weekly(tmp_path, history="2010")
    assert w10["CN_CU"].first_valid_index() < pd.Timestamp("2009-01-15")
    with pytest.raises(ValueError):
        v3_data.load_v3_daily(tmp_path, history="2005")


def test_engine_b_macro_missing_neutral(data):
    """b_macro_missing="neutral"：只要有 G、I，缺的 K、L 按 0 算；缺 G 或 I 时仍不运行。"""
    from risk_parity.v3 import _b_macro_data
    weekly, sig = data
    ctx, _ = make_ctx(weekly, sig, V3Params())
    m = ctx.pre["cn_macro"] = ctx.pre["cn_macro"].copy()
    assets = sorted(a for a in B_ASSETS if a in ctx.avail)
    m.loc[ctx.t] = 0.0
    m.loc[ctx.t, ["G", "I"]] = [0.6, -0.2]
    zero = _b_macro_data(ctx, assets)
    m.loc[ctx.t, ["K", "L"]] = np.nan
    assert _b_macro_data(ctx, assets) is None
    pd.testing.assert_series_equal(_b_macro_data(ctx, assets, "neutral"), zero)
    assert len(engine_b(ctx, V3Params(b_macro_missing="neutral"))) > 0
    assert len(engine_b(ctx, V3Params())) == 0
    m.loc[ctx.t, "I"] = np.nan
    assert _b_macro_data(ctx, assets, "neutral") is None


def test_v3_history_options_rejected():
    from risk_parity.__main__ import main
    with pytest.raises(ValueError):
        V3Params(b_macro_missing="zero")
    for argv in (["--history", "2005"], ["--b-macro-missing", "zero"]):
        with pytest.raises(SystemExit):
            main(["--strategy", "v3", *argv])


def test_v3_pnl_override(data, result):
    # sig 里有 pnl 时用它算盈亏；仓位（信号）不变
    weekly, sig = data
    r2 = run_v3(weekly, dict(sig, pnl=weekly * 2), V3Params())
    pd.testing.assert_frame_equal(r2.weights, result.weights)
    pd.testing.assert_frame_equal(r2.contrib, result.contrib * 2)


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


def test_c_budgets():
    b = c_budgets("5y10y")
    assert b.sum() == pytest.approx(1.0)
    assert b["CN_10Y"] == b["CN_5Y"] == pytest.approx(0.0625)       # 中国国债一半（各 1/4 债券预算）
    assert b["US_30Y"] == pytest.approx(0.125)                      # 美国国债另一半
    assert all(b[a] == pytest.approx(0.0625) for a in ("CN_EQ", "US_EQ", "JP_EQ", "IN_EQ"))
    assert b["CN_COMM"] == b["GL_COMM"] == pytest.approx(0.125) and b["GOLD"] == pytest.approx(0.25)
    b0 = c_budgets("30y")
    assert b0["CN_30Y"] == pytest.approx(0.125) and "CN_10Y" not in b0 and b0.sum() == pytest.approx(1.0)


def test_engine_c_core_equal_risk(data):
    from risk_parity.engine import ewma_cov
    weekly, sig = data
    p = V3Params()
    ctx, R = make_ctx(weekly, sig, p)
    w = _c_core(ctx, p, R)
    b = c_budgets(p.c_bonds)
    assert list(w.index) == list(b.index)
    S = ewma_cov(R.loc[:ctx.t, list(b.index)].dropna().iloc[-144:].values, p.halflife) * 52
    v = w.values @ S @ w.values
    assert v == pytest.approx(1.0)
    rc = w.values * (S @ w.values) / v                               # 各资产的风险占比 = 风险预算
    assert np.allclose(rc, b.values, atol=1e-8)
    out = engine_c(ctx, p, R)
    assert {"CN_10Y", "CN_5Y"} <= set(out.index) and "CN_30Y" not in out.index
    assert (out[["CN_10Y", "CN_5Y", "US_30Y", "GOLD"]] > 0).all()


def test_engine_c_old_setting_is_v2_risk_parity(data):
    # c_bonds="30y" + c_vol_days=0：和 V2 的风险平价部分（趋势权重 0）完全一样
    from risk_parity.engine import Params, target_positions
    weekly, sig = data
    p = V3Params(c_bonds="30y", c_vol_days=0)
    ctx, R = make_ctx(weekly, sig, p)
    to_v2 = {"CN_EQ": "CN_EQ", "US_EQ": "US_EQ", "JP_EQ": "JP_EQ", "IN_EQ": "IN_EQ", "CN_30Y": "BOND",
             "US_30Y": "US_BOND", "CN_COMM": "CN_COMM", "GL_COMM": "GL_COMM", "GOLD": "GOLD"}
    hist = R.loc[:ctx.t, list(to_v2)].dropna().iloc[-144:].rename(columns=to_v2)
    pc = Params(strategy="v2", trend_weight=0.0, target_vol=1.0, max_leverage=1e9, halflife=p.halflife)
    w, _ = target_positions(hist[list(pc.assets)], pc)
    w = pd.Series(w, index=pc.assets).rename(index={v: k for k, v in to_v2.items()})
    bw = ctx.pre["basket_w"].loc[ctx.t].dropna()
    ref = ctx.unit(pd.concat([w.drop("CN_COMM"), bw * w["CN_COMM"]]).groupby(level=0).sum())
    pd.testing.assert_series_equal(engine_c(ctx, p, R), ref, rtol=1e-8)


def _daily_for(weekly, scale, seed=5):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(weekly.index[0] - pd.Timedelta(days=4), weekly.index[-1])
    return pd.DataFrame(rng.normal(0, scale, (len(idx), weekly.shape[1])), index=idx, columns=weekly.columns)


def test_engine_c_recent_vol_scales_down_only(data):
    weekly, sig = data
    t = weekly.index[-10]
    base_p = V3Params()                       # 默认只看事前波动
    ctx0, R = make_ctx(weekly, sig, base_p, t)
    base = engine_c(ctx0, base_p, R)
    p = V3Params(c_vol_days=20)
    # 没有日度数据：只按事前波动
    ctx, _ = make_ctx(weekly, sig, p, t)
    pd.testing.assert_series_equal(engine_c(ctx, p, R), base)
    # 近期很平静：实际波动低于事前波动，不放大
    calm = dict(sig, daily=_daily_for(weekly, 1e-5))
    ctx, _ = make_ctx(weekly, calm, p, t)
    pd.testing.assert_series_equal(engine_c(ctx, p, R), base)
    # 近期波动很大：缩小到最近 20 天的实际波动 = 1，事前波动低于 1
    storm = dict(sig, daily=_daily_for(weekly, 0.05))
    ctx, _ = make_ctx(weekly, storm, p, t)
    out = engine_c(ctx, p, R)
    rv = recent_vol(storm["daily"], t, base, 20)
    assert rv > 1
    pd.testing.assert_series_equal(out, base / rv)
    assert recent_vol(storm["daily"], t, out, 20) == pytest.approx(1.0)
    assert ctx.vol(out) < 1
    # 只用 t 之前（含）的日度数据
    later = storm["daily"].copy()
    later.loc[later.index > t] *= 10
    ctx, _ = make_ctx(weekly, dict(sig, daily=later), p, t)
    pd.testing.assert_series_equal(engine_c(ctx, p, R), out)


def test_recent_vol_needs_enough_days():
    d = pd.DataFrame({"a": [0.01, -0.01, 0.02]}, index=pd.bdate_range("2020-01-01", periods=3))
    w = pd.Series({"a": 2.0})
    assert np.isnan(recent_vol(d, d.index[-1], w, 5))
    assert recent_vol(d, d.index[-1], w, 3) == pytest.approx(2 * np.std([0.01, -0.01, 0.02], ddof=1) * np.sqrt(252))


def test_engine_c_duration_cap(data):
    weekly, sig = data
    p0 = V3Params(c_vol_days=0)
    ctx, R = make_ctx(weekly, sig, p0)
    base = engine_c(ctx, p0, R)
    cn = ["CN_10Y", "CN_5Y"]
    dur = 0.10 * sum(CN_BOND_DURATION[a] * base[a] for a in cn)
    assert dur > 2
    p = V3Params(c_vol_days=0, c_duration_cap=2.0)
    out = engine_c(ctx, p, R)
    assert 0.10 * sum(CN_BOND_DURATION[a] * out[a] for a in cn) == pytest.approx(2.0)
    pd.testing.assert_series_equal(out.drop(cn), base.drop(cn))     # 只缩中国国债，其他不动
    pd.testing.assert_series_equal(engine_c(ctx, V3Params(c_vol_days=0, c_duration_cap=dur + 1), R), base)


def test_cn_split():
    dur = pd.Series(CN_BOND_DURATION)
    for sc in (0.0, 0.2, 0.5, 0.8, 1.0):
        for ok in (True, False):
            w = cn_split(sc, ok)
            assert w.sum() == pytest.approx(1.0) and (w >= -1e-12).all()
            assert ok or w["CN_30Y"] == 0
    assert cn_split(0.0, True).round(6).to_dict() == {"CN_2Y": 0.65, "CN_5Y": 0.30, "CN_10Y": 0.05, "CN_30Y": 0.0}
    assert cn_split(0.5, True).round(6).to_dict() == {"CN_2Y": 0.10, "CN_5Y": 0.45, "CN_10Y": 0.45, "CN_30Y": 0.0}
    assert cn_split(1.0, True).round(6).to_dict() == {"CN_2Y": 0.0, "CN_5Y": 0.15, "CN_10Y": 0.55, "CN_30Y": 0.30}
    assert cn_split(1.0, False)["CN_10Y"] == pytest.approx(0.85)              # 30 年期上市前给 10 年期
    assert cn_split(1.0, True, 0.0)["CN_30Y"] == 0
    durs = [float(cn_split(sc, True) @ dur) for sc in np.linspace(0, 1, 11)]
    assert all(np.diff(durs) > 0)                                              # 趋势越强久期越长


def test_cn_duration_score():
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2019-01-01", periods=600)
    up = pd.Series(0.0004 + rng.normal(0, 0.001, len(idx)), index=idx)
    sc_up, sc_dn = cn_duration_score(up), cn_duration_score(-up)
    assert sc_up.between(0, 1).all() and sc_dn.between(0, 1).all()
    assert sc_up.iloc[300:].mean() > 0.75 and sc_dn.iloc[300:].mean() < 0.05
    assert (sc_up.iloc[:2] == 0.5).all()                                       # 滞后 2 个交易日，开头没有分数
    later = up.copy()
    later.iloc[400:] = -0.01                                                   # 只用 2 天以前的数据
    pd.testing.assert_series_equal(cn_duration_score(later).iloc[:402], sc_up.iloc[:402])
    # 急涨后减半
    k = next(i for i in range(320, 580) if (sc_up.iloc[i:i + 8] == 1).all())
    spike = up.copy()
    spike.iloc[k:k + 5] = 0.01
    assert cn_duration_score(spike).iloc[k + 6] == 0.5 and sc_up.iloc[k + 6] == 1


def test_cn_rotate():
    from types import SimpleNamespace
    days = pd.bdate_range("2023-01-02", "2023-12-29")
    pre = {"cn_score": pd.Series(1.0, index=days)}
    p = V3Params(cn_rotation="trend")
    w = pd.Series({"CN_10Y": 2.0, "CN_5Y": 1.0, "CN_2Y": -0.4, "US_EQ": 0.7})
    avail = {"CN_2Y", "CN_5Y", "CN_10Y", "CN_30Y", "US_EQ"}
    before = SimpleNamespace(t=pd.Timestamp("2023-03-31"), avail=avail, pre=pre)
    after = SimpleNamespace(t=pd.Timestamp("2023-06-30"), avail=avail, pre=pre)
    pools = []
    out = _cn_rotate(before, w, p, pools, short_scale=True)
    assert out["US_EQ"] == 0.7                                                 # 只动中国国债
    assert out[[a for a in out.index if a.startswith("CN_")]].clip(lower=0).sum() == pytest.approx(3.0)
    assert "CN_30Y" not in out and out["CN_10Y"] == pytest.approx(0.85 * 3)   # 上市前没有 30 年期
    assert "CN_2Y" not in out                                                  # 分数 1：B 的空头乘以 0、2 年期多头 0
    out = _cn_rotate(after, w * 0.5, p, pools, short_scale=False)
    assert pools == [3.0, 1.5]
    assert out["CN_30Y"] == pytest.approx(0.3 * 2.25)                          # 多头合计取最近几周的平均
    assert out["CN_2Y"] == pytest.approx(-0.2)                                 # 不缩空头（引擎 C）
    pre["cn_score"][:] = 0.0
    out = _cn_rotate(after, w, V3Params(cn_rotation="long"), [], short_scale=True)
    assert out["CN_30Y"] == pytest.approx(0.9)                                 # long：不看分数
    out = _cn_rotate(after, w, p, [], short_scale=True)
    assert out["CN_2Y"] == pytest.approx(0.65 * 3 - 0.4)
    no2 = SimpleNamespace(t=after.t, avail=avail - {"CN_2Y"}, pre=pre)
    pd.testing.assert_series_equal(_cn_rotate(no2, w, p, [], True), w)        # 期限不全时不轮动


def test_run_v3_cn_rotation(data, result):
    weekly, sig = data
    with pytest.raises(ValueError):
        run_v3(weekly, sig, V3Params(cn_rotation="trend"))                     # 需要日度数据
    res = run_v3(weekly, sig, V3Params(cn_rotation="long"))
    cn = [a for a in ("CN_2Y", "CN_5Y", "CN_10Y", "CN_30Y") if a in res.weights]
    assert not res.weights[cn].abs().sum().sum() == pytest.approx(result.weights[cn].abs().sum().sum())
    pd.testing.assert_frame_equal(res.engine_returns[["A"]], result.engine_returns[["A"]])   # A 不做中国国债
    daily = _daily_for(weekly, 0.003)
    run_v3(weekly, dict(sig, daily=daily), V3Params(cn_rotation="trend"))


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
    w2.loc[w2.index > cut] = w2.loc[w2.index > cut] * -3 + 0.02      # 改掉 cut 之后的收益和信号用数据
    sig2 = dict(sig)
    for k in ("carry", "carry_a", "yields"):
        sig2[k] = sig[k].copy()
        sig2[k].loc[sig2[k].index > cut] = -sig2[k].loc[sig2[k].index > cut] * 5
    alt = run_v3(w2, sig2, p)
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
    for bad in (dict(trend_lookbacks=()), dict(trend_lookbacks=(0, 13)), dict(a_trend="binary"),
                dict(a_carry="all"), dict(a_caps=(1.5,)), dict(a_caps=(1.5, 0.0, 4.0))):
        with pytest.raises(ValueError):
            V3Params(**bad)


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


def test_cli_a_options():
    import argparse
    from risk_parity.__main__ import _caps
    assert _caps("1.5,0.5,4") == (1.5, 0.5, 4.0)
    assert _caps("1.5,0.5") == (1.5, 0.5)
    assert _caps("off") is None
    for bad in ("1", "1,0,3", "x", "1,2,3,4"):
        with pytest.raises(argparse.ArgumentTypeError):
            _caps(bad)


def test_cli_c_options_rejected_before_loading_data():
    from risk_parity.__main__ import main
    for argv in (["--c-vol-days", "1"], ["--c-vol-days", "-3"], ["--c-duration-cap", "0"], ["--c-bonds", "10y"],
                 ["--cn-rotation", "on"], ["--cn-rotation-tl", "1.5"], ["--cn-rotation-tl", "-0.1"]):
        with pytest.raises(SystemExit):
            main(["--strategy", "v3", *argv])


def test_v3_params_c_validation():
    for bad in (dict(c_bonds="10y"), dict(c_vol_days=1), dict(c_vol_days=-5), dict(c_vol_days=2.5),
                dict(c_duration_cap=0), dict(c_duration_cap=-1.0), dict(cn_rotation="on"), dict(cn_rotation_tl=1.2)):
        with pytest.raises(ValueError):
            V3Params(**bad)
    V3Params(c_bonds="30y", c_vol_days=0, c_duration_cap=10)


def test_plot_v3_smoke(result, tmp_path):
    from risk_parity.plot import plot_v3
    out = tmp_path / "v3.png"
    plot_v3(result, str(out))
    assert out.stat().st_size > 10_000
