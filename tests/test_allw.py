import numpy as np
import pandas as pd
import pytest

from all_weather.allw import BONDS, CASH, CLASSES, FACTORS, FUND, RESIDUAL, analyze_period, carino_link, nnls


def test_nnls_recovers_nonnegative_coefficients():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 6))
    b_true = np.array([0.5, 0.0, 1.2, 0.0, 0.3, 2.0])
    np.testing.assert_allclose(nnls(X, X @ b_true), b_true, atol=1e-9)


def test_nnls_satisfies_kkt_when_unconstrained_solution_is_negative():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 4))
    y = X @ np.array([1.0, -0.8, 0.5, -0.2]) + rng.normal(0, 0.1, 300)
    b = nnls(X, y)
    grad = X.T @ (X @ b - y)
    assert (b >= 0).all()
    assert np.allclose(grad[b > 0], 0, atol=1e-8)       # 非零系数处梯度为 0
    assert (grad[b == 0] >= -1e-8).all()                 # 零系数处梯度非负


def test_carino_link_sums_to_compound_return():
    rng = np.random.default_rng(2)
    parts = pd.DataFrame(rng.normal(0, 0.005, size=(250, 4)), columns=list("abcd"))
    total = (1 + parts.sum(axis=1)).prod() - 1
    assert carino_link(parts).sum() == pytest.approx(total, abs=1e-12)


def test_analyze_period_recovers_exposures_and_attribution_adds_up():
    rng = np.random.default_rng(3)
    n = 400
    idx = pd.bdate_range("2025-01-01", periods=n)
    vols = {"SPY": 0.18, "EFA": 0.17, "EEM": 0.25, "TLT": 0.12, "IEF": 0.06,
            "BNDX": 0.04, "TIP": 0.05, "GLD": 0.16, "DBC": 0.18}
    rets = pd.DataFrame({t: rng.normal(0.0002, v / np.sqrt(252), n) for t, v in vols.items()}, index=idx)
    cash = pd.Series(0.04 / 252, index=idx)
    true = {"SPY": 0.2, "EFA": 0.2, "TLT": 0.5, "TIP": 0.6, "GLD": 0.15, "DBC": 0.15}
    excess = rets.sub(cash, axis=0)
    rets[FUND] = cash + sum(b * excess[t] for t, b in true.items()) + rng.normal(0, 0.0005, n)
    out = analyze_period(rets[[FUND, *FACTORS]], cash, n_boot=20)

    assert out["r2"] > 0.95
    assert out["exposure"]["股票"] == pytest.approx(0.4, abs=0.05)
    assert out["exposure"][BONDS] == pytest.approx(1.1, abs=0.08)
    assert out["exposure"]["黄金"] == pytest.approx(0.15, abs=0.03)
    assert list(out["contrib"].index) == CLASSES + [CASH, RESIDUAL]
    assert out["contrib"].sum() == pytest.approx(out["total_return"], abs=1e-12)
    assert out["risk_share"].sum() == pytest.approx(1.0)
