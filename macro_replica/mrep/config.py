"""全局参数。所有"作者未披露"的部分都在这里用公开文献的常见取值代替，可自行修改。

标注【改进】的参数是在原版基础上新增的；把它们设成括号里的"原版值"即可还原原版行为
（Config.original() 一次性还原）。
"""
from dataclasses import dataclass, field
from typing import Dict, Tuple


@dataclass
class Config:
    # ---------- 通用 ----------
    ann_factor: int = 252            # 年化天数（原文用 244，即 A 股交易日；全球品种建议 252）
    vol_halflife: int = 30           # 单品种 EWMA 波动率半衰期（交易日）
    cov_halflife: int = 60           # 协方差 EWMA 半衰期（交易日），用于事前波动率
    cov_overlap: int = 3             # 【改进】用 k 日重叠收益估计协方差，修正跨时区收盘不同步（原版 1）
    min_history: int = 260           # 品种至少有这么多天数据才允许交易
    vol_floor: float = 0.02          # 年化波动率下限，避免低波品种被无限放大
    signal_smooth: int = 5           # 信号 EWMA 平滑跨度（交易日），降低换手
    independent_sleeves: bool = True  # 【改进】各子信号独立缩放到相同波动后再合成（原版 False：先合成信号）

    # ---------- 引擎 A：跨资产动量 + 期限结构 ----------
    a_lookbacks: Tuple[int, ...] = (21, 63, 126, 252)
    a_trend_weight: float = 0.6      # 时间序列动量（各周期平分）
    a_xs_weight: float = 0.1         # 【改进】截面相对强弱动量（原版 0）
    a_carry_weight: float = 0.3
    a_carry_smooth: int = 21
    a_asset_classes: Tuple[str, ...] = ("equity", "bond", "commodity", "gold", "fx")

    # ---------- 引擎 B：区域（中国在岸）宏观 ----------
    b_region: str = "CN"
    b_lookbacks: Tuple[int, ...] = (10, 21, 63, 126)
    b_trend_weight: float = 0.5
    b_carry_weight: float = 0.25
    b_macro_weight: float = 0.25
    b_macro_cols: Tuple[str, ...] = ("cn_pmi", "cn_credit_impulse")
    b_macro_change_months: int = 3   # 宏观信号用 N 个月变化量
    b_macro_pub_lag: int = 22        # 宏观数据发布滞后（交易日），防未来函数
    b_squeeze_sigma: float = 2.0     # 防逆势：近5日逆向波动超过 N 倍标准差则减半仓位
    b_squeeze_cut: float = 0.5

    # ---------- 引擎 C：跨区风险平价 ----------
    c_asset_classes: Tuple[str, ...] = ("equity", "bond", "commodity", "gold")
    c_cov_window: int = 252
    c_rebalance: str = "M"           # M=月度再平衡
    c_erc_solver: str = "ccd"        # 【修复】"ccd"=坐标下降，任何相关结构都收敛；"legacy"=原版乘法迭代（股债强负相关时会算错）

    # ---------- 引擎 D：宏观传导 + 状态依存尾部保护 ----------
    d_lookback: int = 63
    d_overlay_on: bool = True
    d_equity_risk_lo: float = 0.35   # 组合中权益风险占比低于此值：不保护
    d_equity_risk_hi: float = 0.65   # 高于此值：满额保护
    d_hedge_ratio: float = 0.5       # 满额保护时，对冲掉多少净权益敞口
    d_hedge_mix: Tuple[float, float, float] = (0.6, 0.2, 0.2)  # 股指端 / 多国债 / 多黄金
    # 【改进】股指端用什么工具："futures"=空股指期货（原版）；"put"=买入虚值看跌期权（BS 定价，见 options.py）
    d_hedge_instrument: str = "futures"
    put_tenor_days: int = 63         # 期权期限（交易日）
    put_roll_days: int = 21          # 持有多少天后换月（避免临近到期）
    put_otm: float = 0.05            # 虚值程度：行权价 = 现价 × (1 - otm)
    put_iv_ratio: float = 1.15       # 隐含波动 = 近期实现波动 × 该倍数（波动率风险溢价）
    put_iv_skew: float = 0.03        # 虚值看跌的偏斜加点（年化波动，绝对值）
    put_iv_halflife: int = 10        # 隐含波动代理用的 EWMA 半衰期（比仓位用的更快）
    put_cost: float = 0.05           # 期权单边成本，占权利金比例（半个买卖价差 + 滑点）

    # ---------- 组合层 ----------
    engine_target_vol: float = 0.10  # 各引擎先统一缩放到这个波动
    engine_weights: Dict[str, float] = field(
        default_factory=lambda: {"A": 0.25, "B": 0.25, "C": 0.25, "D": 0.25})
    # 引擎间分配："fixed"=各引擎缩放到相同事前波动后按 engine_weights 固定分配（原版，也是原文的做法）；
    # "erc"=【可选】按引擎实际收益的相关性和波动做风险预算。注意 ERC 只看风险不看收益，
    # 会把权重推向与其他引擎相关性最低的那个（通常是风险平价 C），不一定更好，放在参数扫描里对比。
    engine_alloc: str = "fixed"
    engine_cov_window: int = 252    # 引擎相关性/波动的滚动窗口（交易日）
    engine_realloc_days: int = 21
    port_target_vol: float = 0.16    # 组合目标波动（原文 16%）
    vol_feedback: bool = True        # 【改进】按理论组合的实现/预测波动之比校准总缩放（原版 False）
    vol_feedback_window: int = 252
    vol_feedback_horizon: int = 5    # 实现波动用 5 日重叠收益估计，计入多日自相关与收盘不同步
    vol_feedback_clip: Tuple[float, float] = (0.8, 1.25)
    max_gross_leverage: float = 8.0  # 名义总杠杆上限（国债需要较高名义敞口）
    module_buffer_risk: float = 0.002  # 【改进】模块层缓冲：引擎内单品种风险变化 < 该值不更新（原版 0）
    buffer_risk: float = 0.003       # 组合层缓冲：单品种风险变化 < 0.3% 年化时不交易
    buffer_to_edge: bool = True      # 【改进】超出缓冲带时只交易到带边缘，而不是一步到目标（原版 False）
    weight_drift: bool = True        # 【改进】持仓权重随价格和净值漂移，再平衡成本如实计入（原版 False）
    priority_trades: bool = True     # 【改进】开仓、尾部保护调整不受缓冲限制（原版只强制清仓和反手）
    exec_lag: int = 1                # 1 = 收盘出信号、次日收盘成交（与原文口径一致）

    # ---------- 成本 ----------
    cost_bps: Dict[str, float] = field(default_factory=lambda: {
        "equity": 1.0, "bond": 0.5, "commodity": 3.0, "gold": 1.5, "fx": 1.0})
    # ↑ 单边成本（佣金+半个买卖价差+滑点），按名义金额计；可在 universe.csv 的 cost_bps 列逐个覆盖
    cn_extra_bps: float = 1.0        # 在岸品种额外滑点
    rolls_per_year: Dict[str, int] = field(default_factory=lambda: {
        "equity": 4, "bond": 4, "commodity": 12, "gold": 6, "fx": 4})
    mgmt_fee: float = 0.0            # 年化管理费（如 0.02）
    perf_fee: float = 0.0            # 业绩报酬（如 0.20，按高水位）

    # ---------- 评估 ----------
    split_dates: Tuple[str, ...] = ("2020-07-31",)   # 分段统计（原文主组合起点）
    benchmarks: Tuple[str, ...] = ()                 # 用于"微笑曲线"的基准品种代码
    n_trials: int = 50               # 你（或作者）大概试过多少种设计，用于 Deflated Sharpe
    trial_sr_std: float = 0.5        # 各次尝试的年化夏普标准差估计
    sr_prior_mean: float = 0.5       # 贝叶斯收缩：同类策略年化夏普的先验均值
    sr_prior_std: float = 0.4        # 先验标准差
    rolling_corr_window: int = 120   # 引擎滚动相关窗口（原文图 2B）
    factor_every: int = 5            # 因子方差分解每隔几天算一次

    @classmethod
    def original(cls, **kw) -> "Config":
        """原版（zip 中）的行为，用于对比。"""
        base = dict(c_erc_solver="legacy", cov_overlap=1, independent_sleeves=False, a_trend_weight=0.7, a_xs_weight=0.0,
                    a_carry_weight=0.3, engine_alloc="fixed", module_buffer_risk=0.0,
                    buffer_to_edge=False, weight_drift=False, priority_trades=False, vol_feedback=False,
                    d_hedge_instrument="futures")
        base.update(kw)
        return cls(**base)
