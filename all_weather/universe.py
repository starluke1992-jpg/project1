"""资产池：每个资产属于哪些经济环境（象限）。

四个象限按桥水《The All Weather Story》的划分：
  增长↑：股票、商品、新兴市场债      增长↓：名义国债、通胀挂钩债
  通胀↑：通胀挂钩债、商品/黄金、新兴市场债   通胀↓：股票、名义国债
同一个资产可以属于多个象限（例如股票既属于增长↑也属于通胀↓）。
"""
from dataclasses import dataclass, field

GROWTH_UP, GROWTH_DOWN, INFLATION_UP, INFLATION_DOWN = "增长↑", "增长↓", "通胀↑", "通胀↓"
QUADRANTS = (GROWTH_UP, GROWTH_DOWN, INFLATION_UP, INFLATION_DOWN)


@dataclass(frozen=True)
class Asset:
    ticker: str          # Yahoo Finance 代码
    name: str
    quadrants: tuple     # 所属象限


@dataclass(frozen=True)
class Market:
    key: str
    name: str
    assets: tuple                     # 全天候 / 风险平价 / 等权 使用的资产池
    benchmarks: dict = field(default_factory=dict)   # 固定权重对照组合 {名称: {ticker: 权重}}
    extra_names: dict = field(default_factory=dict)  # 只在对照组合里出现的资产名称
    cash_ticker: str | None = None    # 现金利率序列（年化百分比），没有就用固定利率
    max_daily_move: float | None = None   # 交易所涨跌幅限制，用来识别坏数据

    @property
    def quadrant_map(self) -> dict:
        return {q: [a.ticker for a in self.assets if q in a.quadrants] for q in QUADRANTS}

    @property
    def names(self) -> dict:
        return {**self.extra_names, **{a.ticker: a.name for a in self.assets}}

    @property
    def tickers(self) -> list:
        out = [a.ticker for a in self.assets]
        for w in self.benchmarks.values():
            out += [t for t in w if t not in out]
        return out


US = Market(
    key="us",
    name="美股ETF",
    assets=(
        Asset("SPY", "标普500", (GROWTH_UP, INFLATION_DOWN)),
        Asset("EFA", "发达市场股票", (GROWTH_UP, INFLATION_DOWN)),
        Asset("EEM", "新兴市场股票", (GROWTH_UP, INFLATION_DOWN)),
        Asset("TLT", "20年+美债", (GROWTH_DOWN, INFLATION_DOWN)),
        Asset("IEF", "7-10年美债", (GROWTH_DOWN, INFLATION_DOWN)),
        Asset("TIP", "通胀保值债", (GROWTH_DOWN, INFLATION_UP)),
        Asset("GLD", "黄金", (INFLATION_UP,)),
        Asset("DBC", "商品", (GROWTH_UP, INFLATION_UP)),
        Asset("EMB", "新兴市场美元债", (GROWTH_UP, INFLATION_UP)),
    ),
    benchmarks={
        "股债60/40": {"SPY": 0.6, "AGG": 0.4},
        # 《Money: Master the Game》里流传的简化版，不加杠杆，不是桥水的真实配置
        "简化全天候": {"SPY": 0.30, "TLT": 0.40, "IEF": 0.15, "GLD": 0.075, "DBC": 0.075},
    },
    extra_names={"AGG": "美国综合债"},
    cash_ticker="^IRX",   # 13 周美国国库券收益率
)

CN = Market(
    key="cn",
    name="A股ETF",
    assets=(
        Asset("510300.SS", "沪深300ETF", (GROWTH_UP, INFLATION_DOWN)),
        Asset("510500.SS", "中证500ETF", (GROWTH_UP, INFLATION_DOWN)),
        Asset("511010.SS", "5年国债ETF", (GROWTH_DOWN, INFLATION_DOWN)),
        Asset("511260.SS", "10年国债ETF", (GROWTH_DOWN, INFLATION_DOWN)),
        Asset("511090.SS", "30年国债ETF", (GROWTH_DOWN, INFLATION_DOWN)),
        Asset("518880.SS", "黄金ETF", (INFLATION_UP,)),
        Asset("159980.SZ", "有色ETF", (GROWTH_UP, INFLATION_UP)),
        Asset("159981.SZ", "能源化工ETF", (GROWTH_UP, INFLATION_UP)),
        Asset("159985.SZ", "豆粕ETF", (INFLATION_UP,)),
    ),
    benchmarks={"股债60/40": {"510300.SS": 0.6, "511010.SS": 0.4}},
    cash_ticker=None,      # Yahoo 上没有可用的人民币短期利率，默认用固定利率（--cn-cash-rate）
    max_daily_move=0.105,  # ETF 涨跌停 ±10%，超过就是数据错误
)

MARKETS = {"us": US, "cn": CN}
