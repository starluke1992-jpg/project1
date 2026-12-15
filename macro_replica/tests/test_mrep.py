import numpy as np
import pandas as pd
import pytest

from mrep.config import Config
from mrep.data import load_data
from mrep.engines import Context
from mrep.metrics import carino, pbo_cscv, sharpe_inference, smile_test
from mrep.options import bs_put, simulate_puts
from mrep.portfolio import _band_step, run
from mrep.risk import bias_stats, factor_decomposition, factor_map
from mrep.signals import CovCache, erc_weights, erc_weights_legacy, xsmom


# ---------------------------------------------------------------- 单元：工具函数
def test_bs_put_known_value_and_parity():
    p = float(bs_put(100.0, 100.0, 1.0, 0.2))
    assert p == pytest.approx(7.9656, abs=1e-3)              # r=0 平值看跌
    # 看跌价格随标的下跌而上升，到期时等于内在价值
    assert bs_put(90.0, 100.0, 0.25, 0.2) > bs_put(100.0, 100.0, 0.25, 0.2)
    assert float(bs_put(90.0, 100.0, 0.0, 0.2)) == pytest.approx(10.0)


def test_erc_budget():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((4, 4))
    cov = A @ A.T + np.eye(4) * 0.1
    for b in (None, np.array([0.4, 0.3, 0.2, 0.1])):
        w = erc_weights(cov, b)
        rc = w * (cov @ w)
        target = np.full(4, 0.25) if b is None else b
        assert np.allclose(rc / rc.sum(), target, atol=1e-6)


def test_legacy_erc_fails_with_negative_stock_bond_correlation():
    """原版求解器的缺陷：股债强负相关时把黄金权重压到 0，股和商品各占约一半风险。"""
    corr = np.array([[1.0, -0.533, 0.63, 0.097], [-0.533, 1.0, -0.304, 0.117],
                     [0.63, -0.304, 1.0, 0.372], [0.097, 0.117, 0.372, 1.0]])
    vol = np.array([0.1364, 0.0284, 0.1674, 0.0988])          # 股、债、商品、黄金（取自一次实际再平衡）
    cov = corr * np.outer(vol, vol)
    share = lambda w: w * (cov @ w) / (w @ cov @ w)
    old, new = share(erc_weights_legacy(cov)), share(erc_weights(cov))
    assert np.abs(old - 0.25).max() > 0.2              # 原版：严重偏离等风险
    assert np.allclose(new, 0.25, atol=1e-8)


def test_carino_links_exactly():
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2020-01-01", periods=500)
    c = pd.DataFrame(rng.normal(0.0004, 0.006, (500, 4)), index=idx, columns=list("abcd"))
    total = c.sum(axis=1)
    linked = carino(c, total)
    assert linked.sum() == pytest.approx((1 + total).prod() - 1, rel=1e-10)


def test_band_step_edge_and_forced():
    vol = np.array([0.1, 0.1, 0.1, 0.1])
    cur = np.array([1.0, 1.0, 0.0, 1.0])
    tgt = np.array([1.01, 1.5, 0.5, -1.0])
    band = 0.003
    out = _band_step(cur, tgt, vol, band, to_edge=True, force_open=True, force=None)
    assert out[0] == 1.0                                   # 风险变化 0.001 < band：不动
    assert out[1] == pytest.approx(1.5 - band / 0.1)       # 交易到带边缘
    assert out[2] == 0.5                                   # 开仓：强制到目标
    assert out[3] == -1.0                                  # 反手：强制到目标
    full = _band_step(cur, tgt, vol, band, to_edge=False, force_open=False, force=None)
    assert full[1] == 1.5 and full[2] == 0.5


def test_cov_overlap_captures_async_correlation():
    """亚洲收盘早于欧美时，日收益低估跨市场相关；k 日重叠协方差能把它找回来。"""
    rng = np.random.default_rng(2)
    T, a = 6000, 0.6
    E, L = rng.standard_normal(T), rng.standard_normal(T)
    west = np.sqrt(1 - a) * E + np.sqrt(a) * L
    asia = np.sqrt(1 - a) * E + np.sqrt(a) * np.r_[0.0, L[:-1]]
    R = pd.DataFrame({"west": west, "asia": asia}, index=pd.bdate_range("2000-01-03", periods=T)) * 0.01
    W = pd.DataFrame(1.0, index=R.index, columns=R.columns)      # 同向持有两个市场
    covs = {1: CovCache(R, 60, 252, 1), 5: CovCache(R, 60, 252, 5)}
    b = bias_stats(W, R, covs, horizons=(10,), start=300)
    assert b.loc[1, "10日"] > 1.15            # 日协方差明显低估持有期风险
    assert abs(b.loc[5, "10日"] - 1.0) < 0.08


def test_factor_decomposition_identifies_factor_position():
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2015-01-01", periods=800)
    syms = ["ES", "TY", "GC", "CL", "DX", "IF", "T"]
    uni = pd.DataFrame({"asset_class": ["equity", "bond", "gold", "commodity", "fx", "equity", "bond"],
                        "region": ["US", "US", "US", "US", "US", "CN", "CN"], "sector": "",
                        "tag": ["", "ust10y", "gold", "", "usd", "", ""]}, index=syms)
    R = pd.DataFrame(rng.standard_normal((800, 7)) * 0.01, index=idx, columns=syms)
    cov = CovCache(R, 60, 252)
    pos = pd.DataFrame(0.0, index=idx, columns=syms)
    pos["ES"] = 1.0                                    # 纯全球股票敞口
    d = factor_decomposition(pos, cov, factor_map(uni, False), every=20).iloc[5:]
    assert d["全球股票"].mean() == pytest.approx(1.0, abs=1e-6)
    pos2 = pos * 0
    pos2["IF"] = 1.0                                   # 中国股指：原文 5 因子口径下全部算作"残差"
    d5 = factor_decomposition(pos2, cov, factor_map(uni, False), every=20).iloc[5:]
    d8 = factor_decomposition(pos2, cov, factor_map(uni, True), every=20).iloc[5:]
    assert d5["残差"].mean() > 0.9
    assert d8["残差"].mean() < 0.01


def test_pbo_detects_noise_and_real_signal():
    rng = np.random.default_rng(4)
    idx = pd.bdate_range("2010-01-01", periods=3200)
    noise = pd.DataFrame(rng.normal(0, 0.01, (3200, 30)), index=idx)
    assert 0.25 < pbo_cscv(noise)["PBO"] < 0.75
    good = noise.copy()
    good[0] += 0.002                                   # 一个设计在所有时段都有真实优势
    assert pbo_cscv(good)["PBO"] < 0.05


def test_smile_test_linear_beta_is_not_crisis_alpha():
    rng = np.random.default_rng(5)
    idx = pd.bdate_range("2005-01-03", periods=4000)
    bench = pd.Series(rng.normal(0.0003, 0.012, 4000), index=idx)
    port = 0.3 * bench + pd.Series(rng.normal(0.0005, 0.008, 4000), index=idx)
    sm = smile_test(port, bench)
    assert abs(sm.loc["Q1", "t(相对线性)"]) < 2.5
    assert sm.attrs["beta"] == pytest.approx(0.3, abs=0.15)


def test_sharpe_inference_shrinks_toward_prior():
    rng = np.random.default_rng(6)
    r = pd.Series(rng.normal(0.0012, 0.01, 1500), index=pd.bdate_range("2015-01-01", periods=1500))
    si = sharpe_inference(r, 252, prior_mean=0.5, prior_std=0.4)
    assert 0.5 < si["后验夏普"] < si["年化夏普"]
    assert si["PSR(夏普>0.0)"] > si["PSR(夏普>1.0)"]


def test_put_book_convexity():
    """急跌时看跌期权的收益应远大于同期权利金损耗。"""
    cfg = Config()
    idx = pd.bdate_range("2020-01-01", periods=120)
    px = np.r_[np.full(60, 100.0), 100 * np.cumprod(np.full(10, 0.97)), np.full(50, 100 * 0.97 ** 10)]
    prices = pd.DataFrame({"X": px}, index=idx)
    iv = pd.DataFrame({"X": 0.2}, index=idx)
    notional = pd.DataFrame({"X": 1.0}, index=idx)
    pnl, cost = simulate_puts(notional, prices, iv, cfg)
    assert pnl.iloc[:60].sum() < 0                      # 平稳期：时间价值损耗
    assert pnl.iloc[60:70].sum() > 0.1                  # 10 天跌 26%：保护生效
    assert (cost >= 0).all()


def test_xsmom_range():
    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2010-01-01", periods=600)
    P = pd.DataFrame(np.exp(np.cumsum(rng.normal(0, 0.01, (600, 4)), axis=0)), index=idx, columns=list("abcd"))
    uni = pd.DataFrame({"asset_class": ["equity"] * 3 + ["bond"]}, index=list("abcd"))
    vol = pd.DataFrame(0.16, index=idx, columns=P.columns)
    x = xsmom(P, vol, uni, 252)
    assert x[["a", "b", "c"]].dropna().abs().max().max() <= 1.0
    assert x["d"].isna().all()                          # 同类不足 3 个品种：不做截面排名


# ---------------------------------------------------------------- 集成：完整回测
@pytest.mark.parametrize("cfg", [Config(), Config(d_hedge_instrument="put", engine_alloc="erc"),
                                 Config.original()], ids=["default", "put+erc", "original"])
def test_no_lookahead(syn_dir, cfg):
    """截断数据后，截断点之前的持仓和收益必须完全不变。"""
    cut = "2016-06-30"                                  # 月末，避免月度再平衡日不同
    full = run(load_data(syn_dir), cfg, standalone=False)
    part = run(load_data(syn_dir, end=cut), cfg, standalone=False)
    a = full.positions.loc[:cut]
    assert np.abs(a.values - part.positions.values).max() < 1e-10
    assert np.abs(full.ret.loc[:cut].values - part.ret.values).max() < 1e-12


def test_return_identity_and_targets(syn_dir):
    for cfg in (Config(), Config(d_hedge_instrument="put")):
        res = run(load_data(syn_dir), cfg)
        parts = res.class_contrib.sum(axis=1) - res.cost - res.fee
        assert np.abs(parts - res.ret).max() < 1e-12      # 归因各项之和 = 组合收益
        r = res.ret.loc[res.ret.ne(0).idxmax():]
        vol = r.std() * np.sqrt(cfg.ann_factor)
        assert 0.13 < vol < 0.19                          # 波动锚定在 16% 附近
        assert {"A", "B", "C", "D", "D_leadlag"} <= set(res.engine_ret.columns)
        assert res.engine_w.sum(axis=1).sub(1).abs().max() < 1e-9
        assert res.netting["轧差后年化换手(倍)"] <= res.netting["分别下单年化换手(倍)"] + 1e-9


def test_put_mode_moves_equity_leg_into_options(syn_dir):
    md = load_data(syn_dir)
    ctx = Context(md, Config())
    fut = run(md, Config(), ctx, standalone=False)
    put = run(md, Config(d_hedge_instrument="put"), ctx, standalone=False)
    assert (fut.option_ret == 0).all()
    assert put.option_ret.abs().sum() > 0 and put.option_cost.sum() > 0
