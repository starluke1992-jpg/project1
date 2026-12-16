"""V3：四个收益引擎 + 等风险合成 + 目标波动（按同一作者 2026 年底长文描述的框架实现）。

长文把组合分成三层，但没有公开信号构造、参数、权重公式和尾部保护的触发条件。这里每一部分都用
文献里的常用做法实现，参数取常用值，没有对照任何净值做调整：

引擎 A · 跨资产动量与期限结构
  海外股指、美国国债、外汇、海外商品和黄金，股票、债券、外汇、商品（含黄金）四个板块风险均衡。
  三类信号各自缩放到相同波动后合成：
  1）时间序列动量占 1/2：13 / 26 / 52 周各一个子模块（各自先缩放到波动 1）。信号是连续的强弱：
     累计收益 ÷（年化波动 × √(周数 ÷ 52)），截断到 ±2 后除以 2，趋势越明显仓位越大（a_trend）；
  2）板块内的截面动量占 1/4（过去 52 周、去掉最近 4 周，按风险调整后的动量排序）；
  3）Carry（持有收益）占 1/4：外汇 = 两国短端利差，股指 = 股息率 − 当地利率，美国国债 = 收益率 − 现金利率，
     国内商品期货 = 展期收益（近 4 周的中位数）。持有收益 ÷ 波动截断到 ±1，决定方向和大小，四个板块风险均衡
     （海外商品 ETF 没有期限结构数据，不参与；a_carry）。
  单个品种的名义仓位有上限（按引擎 A 单独运行、目标波动 engine_vol 时计：美国国债每个 150%，其他每个 50%）。
  超过上限的截断，其余仓位放大，把事前波动补回来（a_caps；可以再加一个合计上限，碰到时整体缩小）。
  旧做法：a_trend="sign"（只看方向）、trend_lookbacks=(4, 13, 26, 52)、a_carry="cn"（只用国内商品期货的
  展期收益横向排序）、a_caps=None（不设上限），数据用 carry_returns=False（外汇只算即期、外国股指只算价格）。
引擎 B · 中国宏观
  只交易国内资产：沪深300、中证500、2/5/10/30 年国债期货、21 个商品期货、黄金、人民币。
  一半是宏观分：用真实宏观数据算的增长 G、通胀 I、信用 K、资金 L、仓单 S（见 cn_macro.py），
  按经济关系映射到各类资产（股票 (G+K+L−I)/4，国债 (L−G−I−K)/4，黑色 G、I、K、S 的平均，
  其他商品 G、I、S 的平均，黄金 (L−G)/2，人民币 (G−L)/2）；另一半是各资产自己 13、26 周的趋势。
  板块之间风险均衡；保留信号强弱：信号弱时仓位按比例变小。强弱按相对值算：本周的强度（所有信号都是
  满分 ±1 时为 1）÷ 过去 156 周的平均强度，所以引擎 B 的长期平均风险和其他引擎一样（b_strength）。
  某个资产 4 周内出现反向的极端行情（超过 2 倍标准差）时，这个仓位清零。
  G、I、K、L 有一个缺数据的周不运行；b_macro_missing="neutral" 时只要有 G、I，缺的 K、L 按 0 算
  （信用 K 2019-04 才有，数据从 2010 年开始时用这个）。
  旧做法是 b_signal="proxy" + b_strength="off"：用价格代替宏观数据（工业品和中证500 代表增长，
  能化和农产品代表通胀，10 年国债期货代表货币条件），并且每周都缩放到满风险。
引擎 C · 跨区风险平价
  A股、美股、日股、印度股、中美国债、国内商品篮子、全球商品、黄金，四类资产风险预算各 25%，等风险贡献。
  国债里中国、美国各一半：中国用 10 年期和 5 年期国债期货（各一半），美国用 20 年以上国债。
  国内商品篮子穿透到各个期货合约，和其他引擎的仓位合并。按事前波动缩放到 1。
  可选：c_vol_days > 0 时按事前波动和最近几个交易日的实际波动取大者缩放（近期波动突然放大时马上降风险）；
  c_duration_cap 给中国国债加一个久期上限。
  旧做法是 c_bonds="30y"：中国国债只用 30 年期（即 V2 的风险平价部分）。
可选 · 中国国债期限轮动（cn_rotation，引擎 B、C；参考另一份四引擎研究的做法）
  每周把引擎的中国国债多头合计（取最近 13 周的平均）重新分到 2、5、10、30 年期：
  10 年期国债期货在 63、126、252 个交易日的通道里突破新高记 1、新低记 0、其余沿用上次，三个取平均；
  最近 5 天涨幅超过 1.5 倍标准差时分数减半；用 2 个交易日以前的分数。分数 0 / 0.5 / 1 时
  2、5、10、30 年期的比例是 65/30/5/0、10/45/45/0、0/15/55/30（30 年期上限 cn_rotation_tl，中间线性插值；
  30 年期国债期货 2023-04 上市以前这部分给 10 年期）。引擎 B 的中国国债空头乘以（1 − 分数）。
  cn_rotation="long" 是对照：不看趋势，一直按分数 1 分配。
引擎 D · 宏观传导与尾部保护
  1）用“驱动市场”的走势交易“被驱动的市场”：美元、美债收益率、原油、基本金属、VIX 的 13 / 26 周走势
     按固定的经济关系（比如美元走强 → 做空商品，收益率上行、VIX 上升 → 做空股票）决定仓位方向；
  2）状态依存的尾部保护：其他引擎合起来的仓位里，股票的风险占比超过 25% 时开始买入保护
     （VIX 期货 + 美债、黄金、日元），到 50% 时满仓，回落后自动撤出。

组合层
  四个引擎各自缩放到相同的事前波动，等权（等风险）相加；同一资产在不同引擎的仓位先合并成净仓位；
  再用协方差把整体缩放到 16% 的年化目标波动。仓位变化小于原仓位 20% 时不交易（开仓、平仓、反向除外）。
  也可以用固定缩放（scale="fixed"）：缩放系数 = 16% ÷ 过去 156 周合并仓位事前波动的平均值，
  不随单周的协方差变化（引擎之间看起来互相对冲时不会临时加杠杆）。
  引擎默认等权；engine_weights 可以改成不等权，如 {"C": 3}：C 的权重是其他引擎的 3 倍，即占一半。
  成本按资产类别：股指 2bp、国债和外汇 1bp、商品 3bp、黄金 2bp、VIX 期货 10bp（每单位名义换手）。
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import cn_macro
from .engine import WEEKS, erc_weights, ewma_cov
from .v3_data import CLASSES_V3, LABELS_V3, SECTORS_CN, SINA_FUT, TL_LISTED

ENGINES = ("A", "B", "C", "D")
ENGINE_NAMES = {"A": "A 动量与期限结构", "B": "B 中国宏观", "C": "C 跨区风险平价", "D": "D 宏观传导与尾部保护"}
CLASS_ORDER_V3 = ("股票", "债券", "商品", "黄金", "外汇", "波动率")
COST_BPS = {"股票": 2.0, "债券": 1.0, "外汇": 1.0, "商品": 3.0, "黄金": 2.0, "波动率": 10.0}

CN_COMM_FUT = tuple(k for k, v in SINA_FUT.items() if v[1] == "商品")
CN_BONDS = ("CN_2Y", "CN_5Y", "CN_10Y", "CN_30Y")
GLOBAL_EQ = ("US_EQ", "US_TECH", "US_SMALL", "EU_EQ", "UK_EQ", "JP_EQ", "HK_EQ", "KR_EQ", "TW_EQ", "AU_EQ",
             "IN_EQ", "CA_EQ")
US_BONDS = ("US_2Y", "US_5Y", "US_10Y", "US_30Y")
FX = ("EUR", "GBP", "AUD", "NZD", "JPY", "CAD", "CHF", "CNY")
GL_COMM = ("WTI", "BRENT", "NATGAS", "GASOLINE", "BASE_METALS", "COPPER", "SILVER", "PLATINUM", "CORN", "WHEAT",
           "SOYBEAN", "SUGAR")

# 引擎 A 的趋势和截面动量只交易海外市场（长文：A 是全球期货，B 是本土在岸市场）；
# 展期收益部分用国内商品期货，因为只有它们拿得到期限结构
A_ASSETS = GLOBAL_EQ + US_BONDS + FX + GL_COMM + ("GL_GOLD",)
A_GROUPS = {"股票": GLOBAL_EQ, "债券": US_BONDS, "外汇": FX, "商品": GL_COMM + ("GL_GOLD",)}   # 黄金归入商品板块
A_CARRY_GROUPS = {"股票": GLOBAL_EQ, "债券": US_BONDS, "外汇": FX, "商品": CN_COMM_FUT}   # Carry 的四个板块
B_ASSETS = ("CN_EQ", "CN_EQ500") + CN_BONDS + CN_COMM_FUT + ("GOLD", "CNY")
# 引擎 C 的资产：类别 → 组 → 资产。类别之间等分风险预算，类别内各组等分，组内各资产等分
C_GROUPS = {
    "股票": {"CN_EQ": ("CN_EQ",), "US_EQ": ("US_EQ",), "JP_EQ": ("JP_EQ",), "IN_EQ": ("IN_EQ",)},
    "债券": {"中国": None, "美国": ("US_30Y",)},          # 中国国债按 c_bonds 选
    "商品": {"国内": ("CN_COMM",), "全球": ("GL_COMM",)},
    "黄金": {"GOLD": ("GOLD",)},
}
C_CN_BONDS = {"5y10y": ("CN_10Y", "CN_5Y"), "30y": ("CN_30Y",)}
# 久期上限用的修正久期（年）：国债期货最便宜可交割券的大致水平
CN_BOND_DURATION = {"CN_2Y": 1.9, "CN_5Y": 4.5, "CN_10Y": 8.0, "CN_30Y": 18.0}
CN_ROT_CHANNELS = (63, 126, 252)      # 期限轮动：10 年期国债期货趋势分数的通道长度（交易日）
CN_ROT_POOL_WEEKS = 13                # 期限轮动：中国国债多头合计取最近几周的平均
HEDGE_SAFE = ("US_10Y", "GL_GOLD", "JPY")

# 引擎 D 的“宏观传导”：被驱动的一组资产 ← [(驱动因子, 方向)]
TRANSMISSION = {
    ("US_EQ", "US_TECH", "US_SMALL", "EU_EQ", "UK_EQ", "JP_EQ", "CA_EQ", "AU_EQ"):
        [("metals", 1), ("rates", -1), ("vix", -1)],
    ("HK_EQ", "KR_EQ", "TW_EQ", "IN_EQ"): [("metals", 1), ("usd", -1), ("vix", -1)],
    US_BONDS: [("oil", -1), ("metals", -1), ("vix", 1)],
    ("AUD", "CAD", "NZD"): [("metals", 1), ("oil", 1), ("vix", -1)],
    ("JPY", "CHF"): [("vix", 1), ("rates", -1)],
    ("EUR", "GBP"): [("rates", -1), ("metals", 1)],
    ("WTI", "BRENT", "GASOLINE", "NATGAS"): [("usd", -1), ("metals", 1)],
    ("COPPER", "BASE_METALS", "SILVER", "PLATINUM"): [("usd", -1), ("oil", 1), ("vix", -1)],
    ("CORN", "WHEAT", "SOYBEAN", "SUGAR"): [("usd", -1), ("oil", 1)],
    ("GL_GOLD",): [("usd", -1), ("rates", -1), ("vix", 1)],
}
D_ASSETS = tuple(a for grp in TRANSMISSION for a in grp)

# 引擎 B 的分组：组之间风险均衡
B_GROUPS = {"股票": ("CN_EQ", "CN_EQ500"), "国债": CN_BONDS,
            **{sec: tuple(k for k in CN_COMM_FUT if SECTORS_CN[k] == sec) for sec in ("黑色", "有色", "能化", "农产品")},
            "黄金与汇率": ("GOLD", "CNY")}
GROWTH_BASKET = tuple(k for k in CN_COMM_FUT if SECTORS_CN[k] in ("黑色", "有色") and k != "CN_AG") + ("CN_EQ500",)
INFLATION_BASKET = tuple(k for k in CN_COMM_FUT if SECTORS_CN[k] in ("能化", "农产品"))


@dataclass
class V3Params:
    target_vol: float = 0.16          # 组合的年化目标波动
    engine_vol: float = 0.10          # 单独回测每个引擎时的目标波动（只影响单个引擎的净值）
    engines: tuple = ENGINES          # 用哪几个引擎
    engine_weights: dict = None       # 引擎的相对权重，如 {"C": 3}；没写的引擎是 1。默认等权。
                                      # 每周在能运行的引擎之间按这个比例分配（各引擎先缩放到相同的事前波动）
    halflife: float = 18.0            # 波动、相关性的指数加权半衰期（周）
    window: int = 156                 # 估计相关性最多用多少周
    min_history: int = 52             # 资产至少有多少周数据才交易
    trend_lookbacks: tuple = (13, 26, 52)   # 引擎 A 时间序列动量的回看期（周）；旧做法 (4, 13, 26, 52)
    a_trend: str = "strength"         # 引擎 A 的趋势信号："strength" 连续强弱（截断）；"sign" 只看方向（旧做法）
    a_carry: str = "global"           # 引擎 A 的 Carry："global" 外汇、股指、美国国债、国内商品期货的持有收益；
                                      # "cn" 只用国内商品期货的展期收益横向排序（旧做法）
    a_caps: tuple = (1.5, 0.5)        # 引擎 A 的名义仓位上限：(美国国债每个, 其他每个) 或再加一个合计上限，
                                      # 按单独运行、目标波动 engine_vol 时的仓位计；None 不设上限（旧做法）
    c_bonds: str = "5y10y"            # 引擎 C 的中国国债："5y10y" 10 年期和 5 年期各一半；"30y" 只用 30 年期（旧做法）
    c_vol_days: int = 0               # 引擎 C 的缩放：0 只看事前波动；大于 0 时事前波动和最近 c_vol_days 个交易日的
                                      # 实际波动取大者。需要 sig["daily"]（日度超额收益），没有时只看事前波动
    c_duration_cap: float = None      # 引擎 C 中国国债的久期上限（年，按单独运行、目标波动 engine_vol 时的仓位计）；
                                      # 超过时只把中国国债等比例缩小，腾出的风险不分给别的资产。None 不设
    cn_rotation: str = "off"          # 引擎 B、C 的中国国债期限轮动："off" 不用；"trend" 按 10 年期国债期货的趋势
                                      # 在 2/5/10/30 年期之间分配；"long" 一直按最强一档分配（对照）。需要 sig["daily"]
    cn_rotation_tl: float = 0.3       # 期限轮动时 30 年期最多占中国国债多头的比例
    xs_lookback: int = 52
    xs_skip: int = 4
    macro_lookbacks: tuple = (13, 26)
    vix_lookbacks: tuple = (4, 13)
    breakout_z: float = 2.0           # 引擎 B：4 周反向走势超过几倍标准差时清零
    b_signal: str = "data"            # 引擎 B 的宏观分："data" 真实宏观数据；"proxy" 用价格代替（旧做法）
    b_lags: tuple = (0, 30, 60)       # 引擎 B：G、I、K 取几个时点（天前）可见值的平均；(0,) 只用最新读数
    b_strength: str = "relative"      # 引擎 B 的风险怎么随信号强弱变化：
                                      # "relative" 信号强弱相对过去 b_strength_window 周的平均水平（平均风险与其他引擎相同）；
                                      # "absolute" 所有信号都是满分时才是满风险（平均风险明显低于其他引擎）；
                                      # "off" 每周都缩放到满风险（旧做法）
    b_strength_window: int = 156      # b_strength="relative" 时取多少周的平均（不足时用已有的全部周）
    b_macro_missing: str = "skip"     # 引擎 B 宏观分缺数据时："skip" G、I、K、L 有一个缺失就不运行；
                                      # "neutral" 只要有 G、I，缺的 K、L 按 0（中性）算（数据从 2010 年开始时用）
    hedge_band: tuple = (0.25, 0.50)  # 引擎 D：股票风险占比在这个区间内，保护从 0 线性加到满
    hedge_risk: float = 0.5           # 引擎 D：保护满仓时，VIX 期货和避险资产各占引擎 D 多少单位波动
    buffer: float = 0.2               # 交易缓冲：仓位变化小于原仓位的这个比例时不交易
    scale: str = "dynamic"            # 组合整体的缩放："dynamic" 每周按协方差缩放到目标波动；
                                      # "fixed" 缩放系数 = 目标波动 ÷ 过去 scale_window 周事前波动的平均值
    scale_window: int = 156           # scale="fixed" 时取多少周的平均（不足时用已有的全部周）
    cost_bps: dict = field(default_factory=lambda: dict(COST_BPS))
    cash_rate: float = 0.016          # 人民币现金利率
    bond: str = "30y"                 # 只为和 V1 / V2 的报表兼容
    strategy: str = "v3"

    def __post_init__(self):
        bad = set(self.engines) - set(ENGINES)
        if bad or not self.engines:
            raise ValueError(f"engines 只能从 {ENGINES} 里选，收到 {self.engines}")
        lo, hi = self.hedge_band
        if not 0 <= lo < hi:
            raise ValueError("hedge_band 应满足 0 ≤ 下限 < 上限")
        if self.scale not in ("dynamic", "fixed"):
            raise ValueError(f"scale 只能是 dynamic 或 fixed，收到 {self.scale}")
        if self.scale_window < 1:
            raise ValueError("scale_window 至少 1 周")
        if self.b_signal not in ("data", "proxy"):
            raise ValueError(f"b_signal 只能是 data 或 proxy，收到 {self.b_signal}")
        if not self.b_lags or any(int(x) != x or x < 0 for x in self.b_lags):
            raise ValueError("b_lags 是不小于 0 的整数天数，至少一个")
        if self.b_strength not in ("relative", "absolute", "off"):
            raise ValueError(f"b_strength 只能是 relative、absolute 或 off，收到 {self.b_strength}")
        if self.b_strength_window < 1:
            raise ValueError("b_strength_window 至少 1 周")
        if self.b_macro_missing not in ("skip", "neutral"):
            raise ValueError(f"b_macro_missing 只能是 skip 或 neutral，收到 {self.b_macro_missing}")
        if not self.trend_lookbacks or any(int(x) != x or x < 1 for x in self.trend_lookbacks):
            raise ValueError("trend_lookbacks 是不小于 1 的整数周数，至少一个")
        if self.a_trend not in ("strength", "sign"):
            raise ValueError(f"a_trend 只能是 strength 或 sign，收到 {self.a_trend}")
        if self.a_carry not in ("global", "cn"):
            raise ValueError(f"a_carry 只能是 global 或 cn，收到 {self.a_carry}")
        if self.a_caps is not None and (len(self.a_caps) not in (2, 3)
                                        or not all(0 < float(x) < np.inf for x in self.a_caps)):
            raise ValueError("a_caps 是两个或三个正数（美国国债每个、其他每个[、合计]），或 None")
        if self.c_bonds not in C_CN_BONDS:
            raise ValueError(f"c_bonds 只能是 {' 或 '.join(C_CN_BONDS)}，收到 {self.c_bonds}")
        if int(self.c_vol_days) != self.c_vol_days or self.c_vol_days < 0 or self.c_vol_days == 1:
            raise ValueError("c_vol_days 是 0（不用）或不小于 2 的整数天数")
        if self.c_duration_cap is not None and not 0 < float(self.c_duration_cap) < np.inf:
            raise ValueError("c_duration_cap 是正数（年）或 None")
        if self.cn_rotation not in ("off", "trend", "long"):
            raise ValueError(f"cn_rotation 只能是 off、trend 或 long，收到 {self.cn_rotation}")
        if not 0 <= float(self.cn_rotation_tl) <= 1:
            raise ValueError("cn_rotation_tl 在 0 到 1 之间")
        if self.engine_weights:
            bad = set(self.engine_weights) - set(self.engines)
            if bad:
                raise ValueError(f"engine_weights 里的引擎 {sorted(bad)} 不在 engines {self.engines} 里")
            if not all(0 < float(v) < np.inf for v in self.engine_weights.values()):
                raise ValueError("engine_weights 的权重必须大于 0（不用某个引擎时改 engines）")

    def engine_shares(self, engines) -> dict:
        """这几个引擎各占多少权重（合计 1）：按 engine_weights 的相对大小，没写的引擎是 1。"""
        w = {e: float((self.engine_weights or {}).get(e, 1.0)) for e in engines}
        total = sum(w.values())
        return {e: v / total for e, v in w.items()}


@dataclass
class V3Result:
    nav: pd.Series
    returns: pd.Series
    excess: pd.Series
    weights: pd.DataFrame             # 每周持有的净仓位（四个引擎合并、缓冲之后）
    contrib: pd.DataFrame             # 各资产每周的收益贡献
    turnover: pd.Series
    cost: pd.Series
    next_weights: pd.Series
    params: V3Params
    asset_returns: pd.DataFrame
    engine_contrib: pd.DataFrame      # 组合里各引擎每周贡献的收益（另有一列“缓冲偏差”）
    engine_returns: pd.DataFrame      # 各引擎单独按 engine_vol 运行的周度超额收益（扣各自的成本）
    engine_weights: dict              # 各引擎在组合里的目标仓位（缩放之后、缓冲之前）
    hedge_state: pd.Series            # 引擎 D 尾部保护的强度（0 ~ 1）
    trend_weights: pd.DataFrame = None
    scale: pd.Series = None           # 每周的缩放系数：四个引擎等权合并后的仓位乘以它，得到目标仓位

    @property
    def assets(self) -> tuple:
        return tuple(self.weights.columns)

    @property
    def labels(self) -> dict:
        return LABELS_V3


# ---------------------------------------------------------------- 风险模型

def ewma_corr(X: np.ndarray, halflife: float) -> np.ndarray:
    """指数加权相关系数矩阵，允许缺失值（每一对资产只用两者都有数据的那几周），结果修正为半正定。"""
    T, N = X.shape
    w = (0.5 ** (1.0 / halflife)) ** np.arange(T - 1, -1, -1)
    M = np.isfinite(X).astype(float)
    Xf = np.where(M > 0, X, 0.0)
    wm = w[:, None] * M
    mu = (wm * Xf).sum(0) / np.maximum(wm.sum(0), 1e-300)
    A = (Xf - mu) * M * np.sqrt(w)[:, None]
    cov = A.T @ A
    pair_var = (A * A).T @ M          # [i, j]：只在 j 也有数据的周里，i 的加权方差
    denom = np.sqrt(pair_var * pair_var.T)
    C = np.divide(cov, denom, out=np.zeros_like(cov), where=denom > 0)
    np.fill_diagonal(C, 1.0)
    vals, vecs = np.linalg.eigh((C + C.T) / 2)
    C = (vecs * np.clip(vals, 1e-6, None)) @ vecs.T
    d = np.sqrt(np.diag(C))
    return C / np.outer(d, d)


class _Ctx:
    """某一周（调仓日）可用的数据：可交易的资产、年化波动、协方差、各种预先算好的信号。"""

    def __init__(self, t, avail, sigma, cov, pre):
        self.t, self.avail, self.sigma, self.cov, self.pre = t, avail, sigma, cov, pre

    def row(self, df, assets):
        return df.loc[self.t].reindex(list(assets))

    def unit(self, w: pd.Series) -> pd.Series:
        """缩放到事前年化波动 = 1；全是 0 时原样返回。"""
        w = w[w != 0].dropna()
        if w.empty:
            return w
        S = self.cov.loc[w.index, w.index].values
        v = float(w.values @ S @ w.values)
        return w / np.sqrt(v) if v > 0 else w * 0

    def vol(self, w: pd.Series) -> float:
        w = w[w != 0].dropna()
        if w.empty:
            return 0.0
        return float(np.sqrt(w.values @ self.cov.loc[w.index, w.index].values @ w.values))


def _sqrt_budgets(assets, groups: dict) -> pd.Series:
    """组间等分、组内等分的风险预算，返回 √b（仓位 = 信号 × √b ÷ 波动）。"""
    present = {g: [a for a in members if a in assets] for g, members in groups.items()}
    present = {g: m for g, m in present.items() if m}
    b = {a: 1.0 / len(present) / len(m) for m in present.values() for a in m}
    return np.sqrt(pd.Series(b))


def _class_groups(assets) -> dict:
    out = {}
    for a in assets:
        out.setdefault(CLASSES_V3[a], []).append(a)
    return out


def _clip_z(x):
    return np.clip(x, -2.0, 2.0) / 2.0


# ---------------------------------------------------------------- 预先计算的信号

def _precompute(R: pd.DataFrame, sig: dict, p: V3Params) -> dict:
    lr = np.log1p(R)
    L_all = sorted(set(p.trend_lookbacks) | set(p.macro_lookbacks) | {4, p.xs_lookback, p.xs_skip})
    cum = {L: np.expm1(lr.rolling(L, min_periods=L).sum()) for L in L_all}
    sd_w = R.ewm(halflife=p.halflife, min_periods=26, ignore_na=True).std()      # 周度波动
    count = R.notna().cumsum()
    pre = {"cum": cum, "sd_w": sd_w, "count": count}
    pre["daily"] = sig.get("daily")          # 日度超额收益（引擎 C 的近期波动用）；没有时为 None
    if p.cn_rotation == "trend":
        d = pre["daily"]
        if d is None or "CN_10Y" not in d:
            raise ValueError('cn_rotation="trend" 需要 sig["daily"] 里有 CN_10Y 的日度收益')
        pre["cn_score"] = cn_duration_score(d["CN_10Y"])

    # 截面动量：过去 xs_lookback 周、去掉最近 xs_skip 周的累计收益，除以年化波动
    mom = np.expm1(lr.rolling(p.xs_lookback - p.xs_skip, min_periods=p.xs_lookback - p.xs_skip).sum()
                   .shift(p.xs_skip))
    pre["xs"] = mom / (sd_w * np.sqrt(WEEKS))
    pre["carry"] = sig["carry"].reindex(R.index)
    # 引擎 A 的 Carry：年化持有收益（小数）
    y = sig["yields"].reindex(R.index)
    cash = y["USD_CASH"]
    y2 = cash + (y["UST_5Y_YLD"] - cash) * (2 - 0.25) / (5 - 0.25)      # 2 年收益率：13 周和 5 年之间线性插值
    parts = [pd.DataFrame({"US_2Y": y2, "US_5Y": y["UST_5Y_YLD"], "US_10Y": y["UST_10Y_YLD"],
                           "US_30Y": y["UST_30Y_YLD"]}).sub(cash, axis=0) / 100,
             pre["carry"].reindex(columns=[c for c in CN_COMM_FUT if c in pre["carry"]])
             .rolling(4, min_periods=1).median()]
    if sig.get("carry_a") is not None:
        parts.append(sig["carry_a"].reindex(R.index))
    pre["carry_a"] = pd.concat(parts, axis=1)

    def zscore(x: pd.Series, lookbacks) -> pd.Series:
        """把一个周度序列（收益或变化量）在多个回看期上的累计值标准化后截断到 ±1，再取平均。"""
        sd = x.rolling(104, min_periods=52).std()
        zs = [_clip_z(x.rolling(L, min_periods=L).sum() / (sd * np.sqrt(L))) for L in lookbacks]
        return pd.concat(zs, axis=1).mean(axis=1, skipna=False)

    # 引擎 B 的宏观因子（用市场价格代替宏观数据）
    norm = R / sd_w.shift(1)
    growth = norm[[c for c in GROWTH_BASKET if c in R]].mean(axis=1, skipna=True)
    infl = norm[[c for c in INFLATION_BASKET if c in R]].mean(axis=1, skipna=True)
    liq = norm["CN_10Y"] if "CN_10Y" in R else pd.Series(np.nan, index=R.index)
    pre["macro"] = pd.DataFrame({"growth": zscore(growth, p.macro_lookbacks),
                                 "inflation": zscore(infl, p.macro_lookbacks),
                                 "liquidity": zscore(liq, p.macro_lookbacks)})
    # 引擎 B 的真实宏观因子：sig 里给了现成的（如测试）就直接用，否则从 data/cn_macro 计算
    if "B" in p.engines and p.b_signal == "data":
        cm = sig.get("cn_macro")
        pre["cn_macro"] = (cn_macro.factors(R.index, lags=tuple(int(x) for x in p.b_lags)) if cm is None
                           else cm.reindex(R.index))
    # 引擎 D 的驱动因子
    y10 = sig["yields"]["UST_10Y_YLD"].reindex(R.index)
    drivers = {
        "usd": zscore(sig["dxy_ret"].reindex(R.index), p.macro_lookbacks),
        "rates": zscore(y10.diff(), p.macro_lookbacks),
        "oil": zscore(R["WTI"], p.macro_lookbacks),
        "metals": zscore(R["BASE_METALS"], p.macro_lookbacks),
        "vix": zscore(sig["vix"].reindex(R.index).diff(), p.vix_lookbacks),
    }
    pre["drivers"] = pd.DataFrame(drivers)
    # 引擎 C 的国内商品篮子：等风险（反波动率）权重。估计篮子的风险时，有波动估计的合约都算进去
    # （权重用上一周的波动）；实际交易时只穿透到数据够长、可以交易的合约
    comm = [c for c in CN_COMM_FUT if c in R]
    inv = 1.0 / sd_w[comm]
    hist_w = inv.div(inv.sum(axis=1), axis=0)
    pre["basket_ret"] = (hist_w.shift(1) * R[comm]).sum(axis=1, min_count=1)
    inv = inv.where(R[comm].notna().cumsum() >= p.min_history)
    pre["basket_w"] = inv.div(inv.sum(axis=1), axis=0)
    return pre


# ---------------------------------------------------------------- 四个引擎（返回事前波动 = 1 的仓位）

def engine_a(ctx: _Ctx, p: V3Params) -> pd.Series:
    assets = [a for a in A_ASSETS if a in ctx.avail]
    if len(assets) < 10:
        return pd.Series(dtype=float)
    groups = {g: [a for a in m if a in assets] for g, m in A_GROUPS.items()}
    groups = {g: m for g, m in groups.items() if m}
    sq, sig = _sqrt_budgets(assets, groups), ctx.sigma[assets]
    # 1）多周期时间序列动量
    ts = _a_trend(ctx, p, assets, sq, sig)
    # 2）截面动量：每个类别内按风险调整后的动量排序，多强空弱
    xs = pd.Series(0.0, index=assets)
    for members in groups.values():
        score = ctx.row(ctx.pre["xs"], members).dropna()
        if len(score) >= 4:
            rank = score.rank()
            xs[score.index] = 2 * (rank - 1) / (len(score) - 1) - 1
    xs = ctx.unit(xs * sq / sig)
    # 3）Carry
    cr = _a_carry(ctx, p)
    parts = [(0.5, ts), (0.25, xs), (0.25, cr)]
    parts = [(k, w) for k, w in parts if len(w)]
    total = sum(k for k, _ in parts)
    w = pd.concat([w * (k / total) for k, w in parts], axis=1).fillna(0).sum(axis=1)
    return _a_caps(ctx, ctx.unit(w), p)


def _a_trend(ctx: _Ctx, p: V3Params, assets, sq: pd.Series, sig: pd.Series) -> pd.Series:
    """引擎 A 的时间序列动量（事前波动 = 1）：每个回看期一个子模块，各自先缩放到波动 1 再平均。

    a_trend="strength"：信号 = 累计收益 ÷（年化波动 × √(周数 ÷ 52)），截断到 ±2 后除以 2；"sign"：只取方向 ±1。
    """
    parts = []
    for L in p.trend_lookbacks:
        cum = ctx.row(ctx.pre["cum"][L], assets)
        s = np.sign(cum) if p.a_trend == "sign" else _clip_z(cum / (sig * np.sqrt(L / WEEKS)))
        parts.append(ctx.unit(s.fillna(0) * sq / sig))
    return ctx.unit(pd.concat(parts, axis=1).fillna(0).mean(axis=1))


def _a_carry(ctx: _Ctx, p: V3Params) -> pd.Series:
    """引擎 A 的 Carry 部分（事前波动 = 1）。"""
    if p.a_carry == "cn":
        # 旧做法：国内商品期货里，贴水（近月贵）的做多、升水的做空
        comm = [a for a in CN_COMM_FUT if a in ctx.avail]
        carry = ctx.row(ctx.pre["carry"], comm).dropna() if comm else pd.Series(dtype=float)
        if len(carry) < 6:
            return pd.Series(dtype=float)
        rank = carry.rank()
        return ctx.unit((2 * (rank - 1) / (len(carry) - 1) - 1) / ctx.sigma[carry.index])
    # 持有收益为正的做多、为负的做空，大小按持有收益 ÷ 波动（截断到 ±1），四个板块风险均衡
    cols = [a for a in ctx.pre["carry_a"].columns if a in ctx.avail]
    c = ctx.row(ctx.pre["carry_a"], cols).dropna()
    if len(c) < 6:
        return pd.Series(dtype=float)
    sig = ctx.sigma[c.index]
    sq = _sqrt_budgets(list(c.index), A_CARRY_GROUPS)
    return ctx.unit((c / sig).clip(-1.0, 1.0) * sq / sig)


def _a_caps(ctx: _Ctx, w: pd.Series, p: V3Params) -> pd.Series:
    """引擎 A 的名义仓位上限。w 是事前波动 = 1 的仓位；上限按乘以 engine_vol 之后的仓位计。

    超过单品种上限的截断，其余仓位等比例放大，把事前波动补回 1；有合计上限且碰到时整体缩小，不再放大。
    结果的事前波动可能小于 1（上限压住了仓位）。
    """
    if not p.a_caps or not len(w):
        return w
    rates, other = (float(x) / p.engine_vol for x in p.a_caps[:2])
    gross = float(p.a_caps[2]) / p.engine_vol if len(p.a_caps) == 3 else np.inf
    lim = pd.Series([rates if a in US_BONDS else other for a in w.index], index=w.index)
    for _ in range(50):
        w = w.clip(-lim, lim)
        g = w.abs().sum()
        if g > gross:
            w = w * (gross / g)
            break
        v = ctx.vol(w)
        if v <= 0 or v > 1 - 1e-6:
            break
        w = w / v
    w = w.clip(-lim, lim)
    g = w.abs().sum()
    return w * (gross / g) if g > gross else w

def _b_macro_proxy(ctx: _Ctx, assets) -> pd.Series:
    """旧做法：用价格代替宏观数据（工业品和中证500 = 增长，能化和农产品 = 通胀，10 年国债期货 = 货币条件）。"""
    m = ctx.pre["macro"].loc[ctx.t]
    if m.isna().any():
        return None
    g, infl, liq = m["growth"], m["inflation"], m["liquidity"]
    macro = {}
    for a in assets:
        sec = SECTORS_CN.get(a)
        if a in ("CN_EQ", "CN_EQ500"):
            macro[a] = (g + liq) / 2            # 增长向上、货币宽松：做多股票
        elif a in CN_BONDS:
            macro[a] = (-g - infl) / 2          # 增长、通胀向下：做多债券
        elif sec in ("黑色", "有色"):
            macro[a] = g                        # 工业品跟增长
        elif sec in ("能化", "农产品"):
            macro[a] = infl                     # 能化、农产品跟通胀
        elif a == "GOLD":
            macro[a] = (liq - g) / 2            # 宽松、增长走弱：做多黄金
        elif a == "CNY":
            macro[a] = (g - liq) / 2            # 增长向上、货币偏紧：人民币升值
    return pd.Series(macro)


def _b_macro_data(ctx: _Ctx, assets, missing: str = "skip") -> pd.Series:
    """真实宏观数据：G 增长、I 通胀、K 信用、L 资金（正值 = 变松）、S 仓单收缩，都在 ±1 之间。

    missing="skip"：四个有一个缺失就返回 None（引擎 B 这一周不运行）；"neutral"：G、I 都有时，缺的 K、L 按 0 算。
    """
    f = ctx.pre["cn_macro"].loc[ctx.t]
    g, infl, k, liq = f["G"], f["I"], f["K"], f["L"]
    if missing == "neutral" and np.isfinite([g, infl]).all():
        k, liq = (x if np.isfinite(x) else 0.0 for x in (k, liq))
    if not np.isfinite([g, infl, k, liq]).all():
        return None
    macro = {}
    for a in assets:
        sec = SECTORS_CN.get(a)
        s = f.get("S_" + cn_macro.WARRANT_ASSETS[a], np.nan) if a in cn_macro.WARRANT_ASSETS else np.nan
        supply = [s] if np.isfinite(s) else []          # 只有沪铜、沪铝、螺纹钢、原油有仓单数据
        if a in ("CN_EQ", "CN_EQ500"):
            macro[a] = (g + k + liq - infl) / 4         # 增长、信用向上，资金变松，通胀回落：做多股票
        elif a in CN_BONDS:
            macro[a] = (liq - g - infl - k) / 4         # 资金变松，增长、通胀、信用向下：做多国债
        elif sec == "黑色":
            macro[a] = np.mean([g, infl, k] + supply)   # 钢材、建材还跟地产和基建的融资
        elif sec in ("有色", "能化", "农产品"):
            macro[a] = np.mean([g, infl] + supply)      # 商品跟增长、通胀和可交割库存
        elif a == "GOLD":
            macro[a] = (liq - g) / 2                    # 宽松、增长走弱：做多黄金
        elif a == "CNY":
            macro[a] = (g - liq) / 2                    # 增长向上、资金偏紧：人民币升值
    return pd.Series(macro).clip(-1, 1)


def _b_assets(avail) -> list:
    """引擎 B 这一周能交易的资产；国内商品期货不到 8 个或没有 10 年国债期货时引擎 B 不运行（返回空）。"""
    assets = [a for a in B_ASSETS if a in avail]
    if len([a for a in assets if a in CN_COMM_FUT]) < 8 or "CN_10Y" not in assets:
        return []
    return assets


def engine_b(ctx: _Ctx, p: V3Params) -> pd.Series:
    assets = _b_assets(ctx.avail)
    if not assets:
        return pd.Series(dtype=float)
    macro = _b_macro_data(ctx, assets, p.b_macro_missing) if p.b_signal == "data" else _b_macro_proxy(ctx, assets)
    if macro is None:
        return pd.Series(dtype=float)
    own = pd.concat([np.sign(ctx.row(ctx.pre["cum"][L], assets)) for L in p.macro_lookbacks], axis=1).mean(axis=1)
    s = (0.5 * macro + 0.5 * own.fillna(0)).clip(-1, 1)
    # 防逆势：4 周内出现反向的极端走势时清零
    z4 = ctx.row(ctx.pre["cum"][4], assets) / (ctx.row(ctx.pre["sd_w"], assets) * 2.0)
    s[((s > 0) & (z4 < -p.breakout_z)) | ((s < 0) & (z4 > p.breakout_z))] = 0.0
    sq = _sqrt_budgets(assets, B_GROUPS)
    if p.b_strength == "off":
        return ctx.unit(s * sq / ctx.sigma[assets])
    # 保留信号强弱：按“所有信号都是满分、方向不变”时的仓位定缩放系数，信号弱时风险按比例变小。
    # b_strength="relative" 时，run_v3 再除以过去一段时间的平均强度（见 _b_relative）
    full = ctx.vol(np.sign(s) * sq / ctx.sigma[assets])
    w = (s * sq / ctx.sigma[assets])[s != 0].dropna()
    return w / full if full > 0 else w * 0


def _b_relative(ctx: _Ctx, w: pd.Series, seen: list, window: int) -> pd.Series:
    """信号强弱改成相对值：本周强度 ÷ 过去 window 周（含本周）的平均强度。

    强度是保留强弱后的事前波动（所有信号都是满分时为 1）。这样引擎 B 的风险仍随信号强弱变化，
    但长期平均和其他引擎一样是 1，不会因为信号通常不满分而在等风险合成里被压低。只用当时已知的数据。
    """
    if not len(w):
        return w
    seen.append(ctx.vol(w))
    m = float(np.mean(seen[-window:]))
    return w / m if m > 0 else w


def c_budgets(c_bonds: str = "5y10y") -> pd.Series:
    """引擎 C 的风险预算（合计 1）：四类资产各 25%，类别内各组等分，组内各资产等分。"""
    b = {}
    for groups in C_GROUPS.values():
        for members in groups.values():
            members = C_CN_BONDS[c_bonds] if members is None else members
            for a in members:
                b[a] = 1.0 / len(C_GROUPS) / len(groups) / len(members)
    return pd.Series(b)


def _c_core(ctx: _Ctx, p: V3Params, R: pd.DataFrame) -> pd.Series:
    """引擎 C 穿透之前的等风险贡献仓位（按过去 144 周的指数加权协方差，事前波动 = 1）；数据不够时返回空。"""
    b = c_budgets(p.c_bonds)
    cols = list(b.index)
    hist = R.loc[:ctx.t, cols].dropna()
    if len(hist) < p.min_history or not all(c in ctx.avail or c == "CN_COMM" for c in cols):
        return pd.Series(dtype=float)
    S = ewma_cov(hist.iloc[-144:].values, p.halflife) * WEEKS
    w = erc_weights(S, b.values)
    return pd.Series(w / np.sqrt(w @ S @ w), index=cols)


def recent_vol(daily: pd.DataFrame, t, w: pd.Series, days: int) -> float:
    """仓位 w 在 t（含）之前最近 days 个交易日的年化实际波动；数据不够时返回 nan。休市的资产当天收益记为 0。"""
    d = daily.loc[:t].reindex(columns=w.index)
    d = d[d.notna().any(axis=1)].iloc[-days:]
    if len(d) < days:
        return np.nan
    return float((d.fillna(0).values @ w.values).std(ddof=1) * np.sqrt(252))


def engine_c(ctx: _Ctx, p: V3Params, R: pd.DataFrame) -> pd.Series:
    """跨区风险平价：等风险贡献，国内商品篮子再穿透到各个期货合约，按事前波动和近期实际波动取大者缩放到 1，
    最后（如果设了）把中国国债的久期压到上限以内。"""
    w = _c_core(ctx, p, R)
    if w.empty:
        return w
    bw = ctx.pre["basket_w"].loc[ctx.t].dropna()
    w = pd.concat([w.drop("CN_COMM"), bw * w["CN_COMM"]]).groupby(level=0).sum()
    w = ctx.unit(w)
    daily = ctx.pre.get("daily")
    if p.c_vol_days and daily is not None:
        rv = recent_vol(daily, ctx.t, w, p.c_vol_days)
        if np.isfinite(rv) and rv > 1:
            w = w / rv
    if p.c_duration_cap is not None:
        cn = [a for a in w.index if a in CN_BOND_DURATION]
        dur = p.engine_vol * sum(CN_BOND_DURATION[a] * w[a] for a in cn)
        if dur > p.c_duration_cap:
            w[cn] *= p.c_duration_cap / dur
    return w


def _channel(x: pd.Series, n: int) -> pd.Series:
    """通道突破：收盘创 n 日新高记 1、新低记 −1，其余沿用上一次，还没有突破过时为 0。"""
    z = (x >= x.rolling(n).max()) * 1.0 - (x <= x.rolling(n).min()) * 1.0
    return z.replace(0.0, np.nan).ffill().fillna(0.0)


def cn_duration_score(r10: pd.Series) -> pd.Series:
    """期限轮动的趋势分数（0 ~ 1，交易日序列，已经滞后 2 个交易日）：10 年期国债期货在 CN_ROT_CHANNELS 个
    通道里的位置（新高 1、新低 0）取平均；最近 5 天的涨幅超过 1.5 倍标准差时减半。"""
    tr = r10.dropna()
    lvl = (1 + tr).cumprod()
    slow = sum((_channel(lvl, n) + 1) * 0.5 for n in CN_ROT_CHANNELS) / len(CN_ROT_CHANNELS)
    stretch = tr.rolling(5).sum() / (tr.rolling(63).std() * np.sqrt(5))
    return (slow * (1.0 - 0.5 * (stretch > 1.5))).clip(0, 1).shift(2).fillna(0.5)


def cn_split(score: float, tl_ok: bool, tl: float = 0.3) -> pd.Series:
    """分数对应的 2/5/10/30 年期比例（合计 1）：0 → 65/30/5/0，0.5 → 10/45/45/0，1 → 0/15/(85−tl)/tl，中间线性插值。"""
    weak, strong = max(0.0, 1 - 2 * score), max(0.0, 2 * score - 1)
    mid = 1 - weak - strong
    ts = 0.65 * weak + 0.10 * mid
    tf = 0.30 * weak + 0.45 * mid + 0.15 * strong
    lt = strong * tl if tl_ok else 0.0
    return pd.Series({"CN_2Y": ts, "CN_5Y": tf, "CN_10Y": 1 - ts - tf - lt, "CN_30Y": lt})


def _cn_rotate(ctx: _Ctx, w: pd.Series, p: V3Params, pools: list, short_scale: bool) -> pd.Series:
    """把引擎的中国国债多头合计（最近 CN_ROT_POOL_WEEKS 周的平均）按趋势分数重新分到各期限。pools：这个引擎每周的多头合计。
    short_scale：中国国债空头乘以（1 − 分数）（引擎 B）。"""
    if not len(w) or not all(a in ctx.avail for a in ("CN_2Y", "CN_5Y", "CN_10Y")):
        return w
    if p.cn_rotation == "long":
        s = 1.0
    else:
        sc = ctx.pre["cn_score"].loc[:ctx.t]
        s = float(sc.iloc[-1]) if len(sc) else 0.5
    cur = w.reindex(CN_BONDS).fillna(0.0)
    pools.append(float(cur.clip(lower=0).sum()))
    pool = float(np.mean(pools[-CN_ROT_POOL_WEEKS:]))
    shorts = cur.clip(upper=0) * ((1 - s) if short_scale else 1.0)
    tl_ok = ctx.t >= TL_LISTED and "CN_30Y" in ctx.avail
    new = cn_split(s, tl_ok, p.cn_rotation_tl) * pool + shorts
    new = new[new != 0]
    return pd.concat([w.drop([a for a in CN_BONDS if a in w.index]), new]).groupby(level=0).sum()


def engine_d(ctx: _Ctx, p: V3Params, others: dict) -> tuple:
    """返回 (仓位, 尾部保护强度 h)。others：其他引擎的波动 = 1 的仓位，按引擎权重合起来判断组合的股票风险。"""
    assets = [a for a in D_ASSETS if a in ctx.avail]
    drv = ctx.pre["drivers"].loc[ctx.t]
    if len(assets) < 10 or drv.isna().any():
        return pd.Series(dtype=float), 0.0
    s = pd.Series(0.0, index=assets)
    for grp, links in TRANSMISSION.items():
        val = np.mean([sign * drv[name] for name, sign in links])
        for a in grp:
            if a in s.index:
                s[a] = val
    sq = _sqrt_budgets(assets, _class_groups(assets))
    d1 = ctx.unit(s * sq / ctx.sigma[assets])
    # 尾部保护：其他引擎按组合里的权重合起来（含上面的传导部分）的股票风险占比
    pool = {e: w for e, w in others.items() if len(w)}
    pool["D"] = d1
    share = p.engine_shares(pool)
    p0 = pd.concat([w * share[e] for e, w in pool.items()], axis=1).fillna(0).sum(axis=1)
    p0 = p0[p0 != 0]
    h = 0.0
    if len(p0):
        S = ctx.cov.loc[p0.index, p0.index].values
        mrc = S @ p0.values
        var = float(p0.values @ mrc)
        eq = np.array([CLASSES_V3[a] == "股票" for a in p0.index])
        share = float((p0.values * mrc)[eq].sum() / var) if var > 0 else 0.0
        lo, hi = p.hedge_band
        h = float(np.clip((share - lo) / (hi - lo), 0.0, 1.0))
    hedge = pd.Series(dtype=float)
    if h > 0:
        legs = {}
        if "VIX_FUT" in ctx.avail:
            legs["VIX_FUT"] = h * p.hedge_risk / ctx.sigma["VIX_FUT"]
        safe = [a for a in HEDGE_SAFE if a in ctx.avail]
        for a in safe:
            legs[a] = h * p.hedge_risk / np.sqrt(len(safe)) / ctx.sigma[a]
        hedge = pd.Series(legs)
    w = pd.concat([d1, hedge], axis=1).fillna(0).sum(axis=1)
    return ctx.unit(w), h


# ---------------------------------------------------------------- 回测

def _costs(dw: pd.Series, p: V3Params) -> float:
    bps = np.array([p.cost_bps[CLASSES_V3[a]] for a in dw.index])
    return float((dw.abs().values * bps).sum() / 1e4)


def _buffer(target: pd.Series, prev: pd.Series, band: float) -> pd.Series:
    """仓位变化小于原仓位 band 倍时维持原仓位；开仓、平仓、反向都照常执行。"""
    idx = target.index.union(prev.index)
    t, q = target.reindex(idx, fill_value=0.0), prev.reindex(idx, fill_value=0.0)
    keep = (t != 0) & (q != 0) & (np.sign(t) == np.sign(q)) & ((t - q).abs() <= band * q.abs())
    return t.where(~keep, q)


def run_v3(weekly: pd.DataFrame, sig: dict, p: V3Params = None, start=None, end=None) -> V3Result:
    """weekly：周度超额收益（load_v3_weekly 的结果）；sig：信号用数据。start：建仓日（净值 = 1）。"""
    p = V3Params() if p is None else p
    R = weekly.copy()
    if end is not None:
        R = R.loc[:pd.Timestamp(end)]
    pre = _precompute(R, sig, p)
    R["CN_COMM"] = pre["basket_ret"]
    tradable = [c for c in weekly.columns]
    # 算盈亏用的收益：默认就是周度超额收益；sig 里有 pnl（成交晚几天的收益）时用它，信号仍用 R
    P = R[tradable] if sig.get("pnl") is None else sig["pnl"].reindex(index=R.index, columns=tradable)
    dates = R.index
    first = dates[0] if start is None else pd.Timestamp(start)

    held = pd.Series(dtype=float)
    eng_prev = {e: pd.Series(dtype=float) for e in p.engines}
    rows_w, rows_c, rows_ec, rows_er, rows_h = {}, {}, {}, {}, {}
    turnover, cost = {}, {}
    eng_w_all = {e: {} for e in p.engines}
    next_w = pd.Series(dtype=float)
    exante, rows_k = [], {}      # 每周合并仓位（缩放前）的事前波动；每周的缩放系数
    b_seen = []                  # 引擎 B 每周的信号强度（事前波动；所有信号都是满分时为 1）
    cn_pools = {"B": [], "C": []}    # 期限轮动：引擎 B、C 每周的中国国债多头合计
    rot = p.cn_rotation != "off"

    def eng_b(ctx):
        w = engine_b(ctx, p)
        return _cn_rotate(ctx, w, p, cn_pools["B"], True) if rot else w
    b_relative = "B" in p.engines and p.b_strength == "relative"
    started = False
    for i, t in enumerate(dates):
        if t < first and not b_relative:
            continue
        avail = [a for a in tradable if pre["count"].at[t, a] >= p.min_history and np.isfinite(pre["sd_w"].at[t, a])]
        if len(avail) < 5 or (t < first and not _b_assets(avail)):
            continue
        sigma = pre["sd_w"].loc[t, avail] * np.sqrt(WEEKS)
        X = R[avail].loc[:t].iloc[-p.window:].values
        C = ewma_corr(X, p.halflife)
        cov = pd.DataFrame(C * np.outer(sigma.values, sigma.values), index=avail, columns=avail)
        ctx = _Ctx(t, set(avail), sigma, cov, pre)
        if t < first:
            # 建仓日之前不交易，只记下引擎 B 的信号强度：相对强弱的平均值和建仓日早晚无关
            _b_relative(ctx, eng_b(ctx), b_seen, p.b_strength_window)
            continue

        W = {}
        if "A" in p.engines:
            W["A"] = engine_a(ctx, p)
        if "B" in p.engines:
            W["B"] = eng_b(ctx)
            if p.b_strength == "relative":
                W["B"] = _b_relative(ctx, W["B"], b_seen, p.b_strength_window)
        if "C" in p.engines:
            W["C"] = engine_c(ctx, p, R)
            if rot:
                W["C"] = _cn_rotate(ctx, W["C"], p, cn_pools["C"], False)
        h = 0.0
        if "D" in p.engines:
            W["D"], h = engine_d(ctx, p, {e: W[e] for e in W})
        live = {e: w for e, w in W.items() if len(w)}
        if not live:
            continue
        if start is None and not started and len(live) < len(p.engines):
            continue   # 没有指定建仓日时，等所有引擎都能运行再开始
        share = p.engine_shares(live)
        raw = pd.concat([w * share[e] for e, w in live.items()], axis=1).fillna(0).sum(axis=1)
        v = ctx.vol(raw)
        if v <= 0:
            continue
        exante.append(v)
        k = p.target_vol / (np.mean(exante[-p.scale_window:]) if p.scale == "fixed" else v)
        target = raw * k
        new = _buffer(target, held, p.buffer)
        new = new[new != 0]
        # 下一周的收益
        if i + 1 < len(dates):
            t1 = dates[i + 1]
            r1 = P.loc[t1, tradable]
            dw = new.reindex(new.index.union(held.index), fill_value=0) - held.reindex(
                new.index.union(held.index), fill_value=0)
            c = _costs(dw, p)
            contrib = new * r1.reindex(new.index).fillna(0)
            rows_w[t1], rows_c[t1] = new, contrib
            turnover[t1], cost[t1] = float(dw.abs().sum()), c
            ec = {}
            for e, w in live.items():
                pos = w * k * share[e]
                ec[e] = float((pos * r1.reindex(pos.index).fillna(0)).sum())
                eng_w_all[e][t1] = pos
            ec["缓冲偏差"] = float(contrib.sum()) - sum(ec.values())
            rows_ec[t1] = ec
            er = {}
            for e in p.engines:
                pos = W.get(e, pd.Series(dtype=float)) * p.engine_vol
                prev = eng_prev[e]
                idx = pos.index.union(prev.index)
                d = pos.reindex(idx, fill_value=0) - prev.reindex(idx, fill_value=0)
                er[e] = (float((pos * r1.reindex(pos.index).fillna(0)).sum()) - _costs(d, p)) if len(pos) else np.nan
                eng_prev[e] = pos
            rows_er[t1] = er
            rows_h[t1] = h
            rows_k[t1] = k
            started = True
        else:
            next_w = new
        held = new

    if not rows_w:
        raise ValueError("数据不够，没有可以回测的区间")
    weights = pd.DataFrame(rows_w).T.fillna(0.0).sort_index()
    contrib = pd.DataFrame(rows_c).T.fillna(0.0).sort_index()
    order = [a for a in tradable if a in weights.columns]
    weights, contrib = weights[order], contrib.reindex(columns=order, fill_value=0.0)
    cost_s = pd.Series(cost).sort_index().rename("cost")
    excess = (contrib.sum(axis=1) - cost_s).rename("excess")
    returns = (excess + p.cash_rate / WEEKS).rename("return")
    nav0 = pd.Series([1.0], index=[dates[dates.get_loc(weights.index[0]) - 1]])
    nav = pd.concat([nav0, (1 + returns).cumprod()]).rename("nav")
    eng_w = {e: pd.DataFrame(v).T.sort_index() for e, v in eng_w_all.items() if v}
    return V3Result(nav=nav, returns=returns, excess=excess, weights=weights, contrib=contrib,
                    turnover=pd.Series(turnover).sort_index().rename("turnover"), cost=cost_s,
                    next_weights=next_w, params=p, asset_returns=P.loc[weights.index, order],
                    engine_contrib=pd.DataFrame(rows_ec).T.sort_index(),
                    engine_returns=pd.DataFrame(rows_er).T.sort_index(), engine_weights=eng_w,
                    hedge_state=pd.Series(rows_h).sort_index().rename("hedge"),
                    scale=pd.Series(rows_k).sort_index().rename("scale"))


# ---------------------------------------------------------------- 报表

def class_attribution(res: V3Result) -> pd.DataFrame:
    """逐年按资产类别归因（各项当年赚的钱 ÷ 年初净值，%），最后一行是累计贡献（百分点）。"""
    nav_prev = res.nav.shift(1).reindex(res.contrib.index)
    comp = res.contrib.T.groupby(lambda a: CLASSES_V3[a]).sum().T
    comp = comp.reindex(columns=[c for c in CLASS_ORDER_V3 if c in comp.columns])
    comp["现金"] = res.params.cash_rate / WEEKS
    comp["成本"] = -res.cost
    money = comp.mul(nav_prev, axis=0)
    y = money.index.year
    start_nav = nav_prev.groupby(y).first()
    yearly = money.groupby(y).sum().div(start_nav, axis=0) * 100
    yearly.loc["全程"] = money.sum() * 100 / res.nav.iloc[0]
    yearly["合计"] = yearly.sum(axis=1)
    yearly.index.name = "年份"
    return yearly


def engine_attribution(res: V3Result) -> pd.DataFrame:
    """逐年按引擎归因（口径同 class_attribution）。"""
    nav_prev = res.nav.shift(1).reindex(res.engine_contrib.index)
    comp = res.engine_contrib.rename(columns=lambda e: ENGINE_NAMES.get(e, e)).copy()
    comp["现金"] = res.params.cash_rate / WEEKS
    comp["成本"] = -res.cost
    money = comp.mul(nav_prev, axis=0)
    y = money.index.year
    yearly = money.groupby(y).sum().div(nav_prev.groupby(y).first(), axis=0) * 100
    yearly.loc["全程"] = money.sum() * 100 / res.nav.iloc[0]
    yearly["合计"] = yearly.sum(axis=1)
    yearly.index.name = "年份"
    return yearly


def engine_stats(res: V3Result, start=None, end=None) -> pd.DataFrame:
    """各引擎单独运行（目标波动 engine_vol）的绩效，以及引擎之间的相关性、有效独立押注数。"""
    er = res.engine_returns.loc[start:end].dropna(how="all")
    out = {}
    for e in er.columns:
        x = er[e].dropna()
        if len(x) < 26:
            continue
        nav = (1 + x + res.params.cash_rate / WEEKS).cumprod()
        yrs = len(x) / WEEKS
        dd = (nav / nav.cummax() - 1).min()
        out[ENGINE_NAMES[e]] = {"年化收益%": (nav.iloc[-1] ** (1 / yrs) - 1) * 100,
                                "年化波动%": x.std() * np.sqrt(WEEKS) * 100,
                                "夏普": x.mean() / x.std() * np.sqrt(WEEKS),
                                "最大回撤%": dd * 100, "周收益偏度": x.skew(), "周数": len(x)}
    return pd.DataFrame(out).T


def diversification(res: V3Result, start=None, end=None) -> dict:
    """引擎之间的相关矩阵、两两平均相关、Meucci 有效独立押注数（相关矩阵特征值的熵）。"""
    er = res.engine_returns.loc[start:end].dropna()
    C = er.corr()
    n = len(C)
    vals = np.clip(np.linalg.eigvalsh(C.values), 1e-12, None)
    pk = vals / vals.sum()
    return {"相关矩阵": C.rename(index=ENGINE_NAMES, columns=ENGINE_NAMES),
            "两两平均相关": float(C.values[np.triu_indices(n, 1)].mean()),
            "有效独立押注数": float(np.exp(-(pk * np.log(pk)).sum())),
            "特征值": sorted(vals.tolist(), reverse=True)}
