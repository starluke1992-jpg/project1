import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


@pytest.fixture(scope="session")
def syn_dir(tmp_path_factory):
    """6 年合成数据（含收盘不同步和两次急跌），供集成测试使用。"""
    from make_synthetic import generate
    d = tmp_path_factory.mktemp("syn")
    generate(str(d), seed=11, trend=0.5, async_frac=0.6, crashes=2, first="2012-01-02", last="2017-12-29")
    return str(d)
