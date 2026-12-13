"""tools/fetch_real_data.py 的离线测试（不联网，用人工构造的合约文件）。"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import fetch_real_data as F  # noqa: E402


def test_despike_removes_reverting_bad_tick():
    idx = pd.bdate_range("2020-01-01", periods=10)
    px = pd.Series([100, 101, 102, 140, 103, 104, 105, 106, 107, 108], index=idx, dtype=float)
    out, n = F.despike(px)
    assert n == 1
    assert 102 < out.iloc[3] < 103
    real_jump = pd.Series([100, 101, 120, 121, 122], index=idx[:5], dtype=float)   # 不回撤的跳变保留
    out2, n2 = F.despike(real_jump)
    assert n2 == 0 and out2.iloc[2] == pytest.approx(120)


def test_excess_returns_subtracts_cash():
    idx = pd.bdate_range("2020-01-01", periods=300)
    adj = pd.Series(100 * 1.0002 ** np.arange(300), index=idx)
    ex = F.excess_returns(adj, 0.05, 360)
    days = idx.to_series().diff().dt.days.iloc[1:]
    assert np.allclose(ex.values, 0.0002 - 0.05 * days.values / 360)


def test_sina0_roll_days_zeroed():
    idx = pd.bdate_range("2020-01-01", periods=6)
    s0 = pd.DataFrame({"close": [100, 101, 95, 96, 97, 98.0], "oi": [1000, 1010, 2000, 2010, 2020, 2030.0]}, index=idx)
    r, roll = F.sina0_returns(s0, 0.35)
    assert roll.sum() == 1 and roll.iloc[2]
    assert r.loc[idx[2]] == 0.0 and r.loc[idx[3]] == pytest.approx(96 / 95 - 1)


def _write_contract(cache, code, dates, close, oi):
    pd.DataFrame({"date": dates, "close": close, "oi": oi, "volume": 1}).to_csv(
        os.path.join(cache, f"sina_{code}.csv"), index=False)


def test_build_futures_rolls_on_prior_oi_and_ratio_adjusts(tmp_path):
    cache = str(tmp_path)
    d = pd.bdate_range("2020-01-02", periods=40)
    # 旧合约 XX2003：价格 100 起每天 +1；新合约 XX2005：价格恒比旧合约低 10（升水结构的反面：贴水）
    # 持仓：第 20 天起新合约超过旧合约
    old_oi = np.where(np.arange(40) < 20, 1000, 100)
    new_oi = np.where(np.arange(40) < 20, 500, 2000)
    _write_contract(cache, "XX2003", d, 100 + np.arange(40.0), old_oi)
    _write_contract(cache, "XX2005", d, 90 + np.arange(40.0), new_oi)
    F_codes = F.contract_codes
    try:
        F.contract_codes = lambda p: ["XX2003", "XX2005"]
        fut = F.build_futures("XX", cache, d[-1], guard_days=5)
    finally:
        F.contract_codes = F_codes
    # 第 20 天收盘看到新合约持仓更大 → 第 21 天起持有新合约；当天收益用新合约前后两日价格，没有换月跳空
    assert fut["held"].iloc[20] == "XX2003" and fut["held"].iloc[21] == "XX2005"
    assert fut["ret"].iloc[21] == pytest.approx(111 / 110 - 1)
    assert fut["ret"].iloc[20] == pytest.approx(120 / 119 - 1)
    # 近月/远月：第 10 天主力是旧合约（近月），远月是新合约
    assert fut["near"].iloc[10] == 110 and fut["far"].iloc[10] == 100
    carry = np.log(110 / 100) * 365 / (pd.Timestamp("2020-05-15") - pd.Timestamp("2020-03-15")).days
    got = np.log(fut["near"].iloc[10] / fut["far"].iloc[10]) * 365 / (
        pd.Timestamp(fut["far_expiry"].iloc[10]) - pd.Timestamp(fut["near_expiry"].iloc[10])).days
    assert got == pytest.approx(carry)


def test_splice_date_requires_run():
    idx = pd.bdate_range("2020-01-01", periods=50)
    fut = pd.DataFrame({"held_dte": [300] * 10 + [50] * 40, "ret": 0.001, "held_oi": 100.0}, index=idx)
    assert F.splice_date(fut, 200, run=20) == idx[10]
    ref = pd.Series(1000.0, index=idx)                      # 持仓只有参考主力的 10% → 不算完整
    assert F.splice_date(fut, 200, ref, run=20) is None
