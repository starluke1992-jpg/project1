"""tools/attribution.py：归因各项之和必须与组合一致。"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import attribution as AT  # noqa: E402
from mrep.config import Config  # noqa: E402
from mrep.data import load_data  # noqa: E402
from mrep.engines import Context  # noqa: E402
from mrep.portfolio import run  # noqa: E402


@pytest.fixture(scope="module")
def attributed(syn_dir):
    md = load_data(syn_dir)
    cfg = Config()
    ctx = Context(md, cfg)
    res = run(md, cfg, ctx, standalone=False)
    gross, cost = AT.per_asset(res, md, cfg)          # 内部断言：逐日逐品种之和 = 组合毛收益 / 成本
    a = res.ret.ne(0).idxmax()
    b = res.ret.index[-1]
    return AT.window_tables(res, md, ctx, cfg, gross, cost, a, b, {}), res


def test_group_totals_reconcile(attributed):
    T, res = attributed
    G = T["group"]
    body = G.drop(index="合计")
    assert G.loc["合计", "复利贡献"] == pytest.approx(T["comp_total"], rel=1e-9)
    assert body["复利贡献"].sum() == pytest.approx(T["comp_total"], rel=1e-9)
    assert body["平均名义杠杆"].sum() == pytest.approx(T["lev_total"].mean(), rel=1e-9)
    assert body["风险占比"].sum() == pytest.approx(1.0, abs=1e-6)
    assert body["年化净贡献"].sum() == pytest.approx(T["total"].mean() * 252, rel=1e-9)


def test_engine_rows_sum_to_net(attributed):
    T, _ = attributed
    E = T["eng"]
    parts = E.drop(index="合计（净）")["年化毛贡献"].sum()
    assert parts == pytest.approx(E.loc["合计（净）", "年化毛贡献"], abs=1e-12)


def test_long_short_split_sums_to_gross(attributed):
    T, _ = attributed
    LS = T["ls"].loc["合计"]
    gross = T["group"].drop(index="合计")["年化毛贡献"].sum()
    assert LS["多头毛贡献"] + LS["空头毛贡献"] == pytest.approx(gross, rel=1e-9)


def test_plot_writes_file(attributed, tmp_path):
    T, _ = attributed
    f = tmp_path / "a.png"
    AT.plot([("全样本", T)], str(f))
    assert f.exists() and f.stat().st_size > 10_000
