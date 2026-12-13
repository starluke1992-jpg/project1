"""资产池：作者文章里点名的 12 个资产，以及每个资产用哪个公开数据源近似。

kind：etf（全额出资，超额收益 = 总收益 − 现金）或 future（期货，价格变动就是超额收益）。
activity：负向趋势因子里的"量"——ETF 用成交量，期货用全部合约的持仓量之和（作者 8/8 一文的说法）。
"""
POOL = {
    # 资产: (名称, 大类, 数据源, 类型, 单边成本 bp)
    "a500":    ("中证A500", "cn_equity", "yahoo:512050.SS", "etf", 3.0),
    "csi1000": ("中证1000", "cn_equity", "yahoo:512100.SS", "etf", 3.0),
    "star50":  ("科创50", "cn_equity", "yahoo:588000.SS", "etf", 3.0),
    "dividend": ("红利低波", "cn_equity", "yahoo:512890.SS", "etf", 3.0),
    "spx":     ("标普500（QDII ETF）", "us_equity", "yahoo:513500.SS", "etf", 5.0),
    "ndx":     ("纳斯达克100（QDII ETF）", "us_equity", "yahoo:513100.SS", "etf", 5.0),
    "cgb10":   ("10年期国债期货", "bond", "sina:T", "future", 1.5),
    "cgb30":   ("30年期国债期货", "bond", "sina:TL", "future", 1.5),
    "gold":    ("沪金期货", "gold", "sina:AU", "future", 2.0),
    "copper":  ("沪铜期货", "commodity", "sina:CU", "future", 2.0),
    "fuel_oil": ("燃料油期货", "commodity", "sina:FU", "future", 3.0),
    "soymeal": ("豆粕期货", "commodity", "sina:M", "future", 3.0),
}
CASH_RATE = 0.015          # 人民币现金年化收益（常数近似，2024–2026 年货币基金大致在这个水平）
CLASS_NAMES = {"cn_equity": "A股", "us_equity": "美股", "bond": "国债", "gold": "黄金", "commodity": "商品"}


def classes() -> dict:
    return {a: v[1] for a, v in POOL.items()}


def names() -> dict:
    return {a: v[0] for a, v in POOL.items()}


def costs_bps() -> dict:
    return {a: v[4] for a, v in POOL.items()}
