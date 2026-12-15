"""引擎 B 的中国宏观因子：用仓库里的数据快照（data/cn_macro），不联网。"""
import numpy as np
import pandas as pd
import pytest

from risk_parity import cn_macro


@pytest.fixture(scope="module")
def raw():
    return cn_macro.load_raw()


def test_matches_reference_example(raw):
    """另一份研究文档里 2022-02-18 的读数（它的口径：当天公布的月度数据当天可用，Shibor 和仓单晚一天）。"""
    d = pd.DatetimeIndex(["2022-02-18"])
    core = cn_macro.factors(d, lags=(0, 30, 60), monthly_delay=0, market_delay=1, raw=raw).iloc[0]
    latest = cn_macro.factors(d, lags=(0,), monthly_delay=0, market_delay=1, raw=raw).iloc[0]
    assert core[["G", "I", "K", "L"]].tolist() == pytest.approx([-0.0659, -0.1033, -0.8603, 0.3709], abs=1e-4)
    assert latest[["G", "I", "K"]].tolist() == pytest.approx([0.1309, -0.9002, -0.7545], abs=1e-4)


def test_lags_average_earlier_views(raw):
    """分期传导：G、I、K = 当时、30 天前、60 天前可见值的平均。"""
    d = pd.date_range("2021-01-01", "2026-11-27", freq="W-FRI")
    avg = cn_macro.factors(d, lags=(0, 30, 60), raw=raw)
    one = lambda dd: cn_macro.factors(dd, lags=(0,), raw=raw)[["G", "I", "K"]].to_numpy()
    expect = (one(d) + one(d - pd.Timedelta(days=30)) + one(d - pd.Timedelta(days=60))) / 3
    assert np.allclose(avg[["G", "I", "K"]].to_numpy(), expect, equal_nan=True)
    # L 和仓单不做平均
    assert np.allclose(avg["L"], cn_macro.factors(d, lags=(0,), raw=raw)["L"])


def test_signals_are_bounded_and_available(raw):
    d = pd.date_range("2020-07-31", "2026-12-04", freq="W-FRI")
    f = cn_macro.factors(d, raw=raw)
    assert f.notna().all().all()                   # V3 引擎 B 的整个区间都有数
    assert (f.abs() <= 1 + 1e-12).all().all()


def test_no_lookahead(raw):
    """改动信号日当天及以后才公布的数据，不影响当天的信号。"""
    t = pd.Timestamp("2024-07-12")
    seen = t - pd.Timedelta(days=1)
    base = cn_macro.factors(pd.DatetimeIndex([t]), raw=raw)
    m = raw["macro"].copy()
    for col, date_col in (("pmi", "pmi_date"), ("ip_yoy", "ip_date"), ("ppi_yoy", "ppi_date"),
                          ("tsf", "credit_date"), ("gdp_ytd", "credit_date")):
        late = pd.to_datetime(m[date_col]) > seen
        m.loc[late, col] = m.loc[late, col] * 3 + 7
    def spoil(x, value):
        x = x.copy()
        x.loc[x.index > seen] = value
        return x
    bad = {"macro": m, "shibor": spoil(raw["shibor"], 99.0),
           "warrants": spoil(raw["warrants"], 1e9), "warrants_sc": spoil(raw["warrants_sc"], 1e9)}
    out = cn_macro.factors(pd.DatetimeIndex([t]), raw=bad)
    pd.testing.assert_frame_equal(out, base)
    # 反过来，改动已经公布的数据会改变信号（确认上面的检查不是空的）
    m2 = raw["macro"].copy()
    m2.loc[pd.Period("2024-05", "M"), "pmi"] += 3
    assert cn_macro.factors(pd.DatetimeIndex([t]), raw={**raw, "macro": m2})["G"].iloc[0] != base["G"].iloc[0]
