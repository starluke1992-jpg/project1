"""全局参数。所有"作者未披露"的部分都在这里用公开文献的常见取值代替，可自行修改。"""
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass
class Config:
    # ---------- 通用 ----------
    ann_factor: int = 252            # 年化天数（原文用 244，即 A 股交易日；全球品种建议 252）
    vol_halflife: int = 30           # 单品种 EWMA 波动率半衰期（交易日）
    cov_halflife: int = 60           # 协方差 EWMA 半衰期（交易日），用于事前波动率
    min_history: int = 260           # 品种至少有这么多天数据才允许交易
    vol_floor: float = 0.02          # 年化波动率下限，避免低波品种被无限放大
    signal_smooth: int = 5           # 信号 EWMA 平滑跨度（交易日），降低换手

    # ---------- 引擎 A：跨资产动量 + 期限结构 ----------
    a_lookbacks: Tuple[int, ...] = (21, 63, 126, 252)
    a_trend_weight: float = 0.7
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

    # ---------- 引擎 D：宏观传导 + 状态依存尾部保护 ----------
    d_lookback: int = 63
    d_overlay_on: bool = True
    d_equity_risk_lo: float = 0.35   # 组合中权益风险占比低于此值：不保护
    d_equity_risk_hi: float = 0.65   # 高于此值：满额保护
    d_hedge_ratio: float = 0.5       # 满额保护时，对冲掉多少净权益敞口
    d_hedge_mix: Tuple[float, float, float] = (0.6, 0.2, 0.2)  # 空股指 / 多国债 / 多黄金

    # ---------- 组合层 ----------
    engine_target_vol: float = 0.10  # 各引擎先统一缩放到这个波动（等风险）
    engine_weights: Dict[str, float] = field(
        default_factory=lambda: {"A": 0.25, "B": 0.25, "C": 0.25, "D": 0.25})
    port_target_vol: float = 0.16    # 组合目标波动（原文 16%）
    max_gross_leverage: float = 8.0  # 名义总杠杆上限（国债需要较高名义敞口）
    buffer_risk: float = 0.003       # 调仓缓冲：单品种风险变化 < 0.3% 年化时不交易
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
