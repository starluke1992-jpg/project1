# 全球多资产四引擎组合：同类近似版回测框架

这是按雪球文章《超越单资产贝塔的宿命（上/下）》描述的架构，结合文章引用的公开文献搭建的**同类近似版**。它**不是**作者的原始策略：原文的信号、参数、权重公式、尾部保护机制和合约清单都没有公开。

这个框架的用途是：拿你自己的真实数据检验这类方法实际能做到什么水平，并用原文没有提供的检验（分段表现、参数敏感性、Deflated Sharpe、PBO、因子分解等）判断结果可不可信。

**对原文和本代码的分析见 [ANALYSIS.md](ANALYSIS.md)**；`python tools/article_checks.py` 可以用原文自己的数字复算其中的核算。
**真实数据回测结果见 [REAL_DATA_RESULTS.md](REAL_DATA_RESULTS.md)**：原文同区间夏普 1.16（原文 2.16），全样本 2009–2026 夏普 1.24。

## 快速开始

```bash
pip install -r requirements.txt
python make_synthetic.py --out data_synthetic           # 生成合成数据（仅用于跑通代码）
python run_backtest.py --data data_synthetic --out output --benchmarks IF ES
python run_backtest.py --data data_synthetic --out output --sweep   # 加参数扫描（72 组）和 PBO，约 3 分钟
python run_backtest.py --data data_synthetic --out output_orig --original   # 原版构建方法，用于对比
python run_backtest.py --data data_synthetic --out output_put --hedge put   # 尾部保护改用看跌期权
python -m pytest -q tests                                                   # 单元测试 + 无未来函数测试
```

常用参数：`--benchmarks IF ES`（微笑曲线、压力区间的基准）、`--mix-bench IF ES`（混合配置与收益叠加测试；可以是 universe 中的品种，也可以放 `<数据目录>/benchmarks/<名称>.csv`，如沪深300全收益指数）、
`--engine-alloc erc`、`--max-leverage 16`（名义杠杆上限，默认 8；上限太低时组合达不到 16% 目标波动）、`--vol-horizon 1`（按日收益波动校准，默认按 5 日）、`--start/--end`、`--mgmt-fee/--perf-fee`。

`python tools/attribution.py --data <数据> --out <目录> [与 run_backtest 相同的配置参数] --window 起 止` 输出按品种、资产组、引擎的收益归因和杠杆使用（attribution.md、png、csv）。

`make_synthetic.py --async-frac 0.6 --crashes 4` 生成带"收盘不同步"和急跌的合成数据，用来检验协方差估计和尾部保护。

输出在 `output/` 中：`report.md`（报告）、`charts.png`（净值/回撤/波动/引擎相关）、`daily_returns.csv`（含换手、引擎权重）、`latest_positions.csv`、`sweep.csv`。

> 合成数据上的结果没有任何投资含义。`make_synthetic.py --trend 1.5` 可以生成趋势很强的假数据，此时组合夏普能到 2 以上。这说明在趋势充沛的环境里，这类架构会机械地产生很高的夏普，并不能证明策略本身有效。

## 换成真实数据

**用免费数据源一键构建**（Yahoo Finance + 新浪期货，52 个品种，需要能访问这两个网站）：

```bash
python tools/fetch_real_data.py --out data_real      # 首次约 30–60 分钟，之后读缓存
python run_backtest.py --data data_real --out output_real --start 2008-01-01 --benchmarks IF ES
```

构建方法和各品种的数据质量见生成的 `data_real/DATA_NOTES.md`。有万得、彭博或交易所数据时，按下面的格式自己准备，质量更好：

```
data/
  universe.csv
  prices/<symbol>.csv
  macro.csv            （可选）
```

**universe.csv**

| 列 | 说明 |
|---|---|
| symbol | 与 prices 下的文件名一致 |
| asset_class | equity / bond / commodity / gold / fx |
| region | US、EU、JP、UK、CN……；`CN` 的品种进入引擎 B |
| sector | 商品板块：energy / metal / agri / black……（引擎 D 用 metal 近似铜） |
| tag | 可选：`copper`（铜）、`gold`（黄金）、`usd`（美元指数，做多美元方向） |
| cost_bps | 可选：单边成本（bp），覆盖默认值 |

**prices/<symbol>.csv**：`date,close[,near,far,near_expiry,far_expiry]`

- `close` 必须是**比例复权**的连续合约价格，不能出现负数
- `near/far` 是近月和次近月合约价格，`*_expiry` 是两者的到期日，用来计算期限结构 carry；没有这几列时，该品种只用趋势信号
- FX 期货默认按"外币/美元"报价（如 6E、6J）；美元指数请标 `tag=usd`

**macro.csv**（引擎 B 用）：`date,cn_pmi,cn_credit_impulse`，月度即可。程序默认加 22 个交易日的发布滞后，以防未来函数。

数据来源参考：国内期货可以用 Tushare、AkShare、米筐、聚宽；海外期货可以用 Norgate、CSI Data、Databento、IB 历史数据。

## 相对原版的改进

详见 [ANALYSIS.md](ANALYSIS.md) 第三、四节。所有改动都能在 `mrep/config.py` 里单独关闭，`Config.original()`（命令行 `--original`）完全还原原版，结果与原 zip 逐日一致。

| 类别 | 改动 |
|---|---|
| 修复 | 风险平价 ERC 求解器在股债强负相关时会算错（黄金权重被压到 0），改为坐标下降法；区间内无数据的品种会导致崩溃；pandas 2/3 兼容 |
| 构建 | 协方差改用 3 日重叠收益（修正跨时区收盘不同步）；引擎 A/B 各子信号独立缩放后再合成；引擎 A 增加截面动量；可选的引擎间 ERC |
| 执行 | 两级缓冲（模块层 + 组合层）；超出缓冲带只交易到带边缘；持仓权重随价格漂移；开仓和保护调整优先执行；按实际持仓的实现波动校准总缩放 |
| 尾部保护 | 可选看跌期权模式（BS 定价、按月换月），替代空股指期货 |
| 评估 | Carino 归因、微笑曲线显著性、历史压力区间、风险模型偏差统计、跨模块轧差、因子方差分解（原文 5 因子 vs 加中国在岸因子）、资金切分与收益叠加、PBO、PSR/MinTRL、贝叶斯收缩 |

## 四个引擎是怎么近似的

| 引擎 | 原文描述 | 这里的实现 | 还原度 |
|---|---|---|---|
| A 动量+期限结构 | 多尺度趋势、截面动量、carry | 21/63/126/252 日风险调整动量（Moskowitz 等 2012）+ 类内 12-1 月截面动量（Asness 等 2013）+ carry（Koijen 等 2018，同类≥3 个品种时用截面排名）；每个子信号先在大类间、再在类内平分风险，各自缩放到相同波动后按 0.6/0.1/0.3 合成 | 高 |
| B 区域宏观 | 以中国在岸市场为核心的宏观+量价，带防逆势约束 | CN 品种的趋势 + carry + PMI/社融增长状态倾斜（增长向上时多股、多商品、空债）；近 5 日逆向波动超过 2σ 时仓位减半 | 低（只能猜） |
| C 风险平价 | 跨区股、债、商品、黄金的风险预算 | 类内逆波动加权，类间等风险贡献（ERC，坐标下降求解），月度再平衡 | 高 |
| D 宏观传导+尾部凸性 | 领先滞后信号 + 状态依存尾部保护 | 铜/金比和美元趋势驱动股、债、商品、黄金方向；组合中权益风险占比在 35%→65% 之间时，线性加挂"空股指（或买看跌期权）+ 多国债 + 多黄金"对冲 | 低（只能猜；期权为模型定价） |

**组合层**：各引擎先过模块层缓冲、缩放到 10% 波动，再等风险合成，同一品种的多空自动轧差。之后用 3 日重叠收益的 EWMA 协方差把事前波动锚定在 16%（名义杠杆上限 8 倍），再按实际持仓的实现波动做校准；组合层缓冲（单品种风险变化 <0.3% 时不交易，超出时交易到带边缘；开仓、清仓、反手、保护调整强制执行），收盘出信号、次日收盘成交，持仓权重随价格漂移。

**成本**：交易成本按名义金额 × 单边 bp 计（默认股指 1bp、国债 0.5bp、商品 3bp、黄金 1.5bp、外汇 1bp，在岸品种再加 1bp），展期成本按每年展期次数计。这些默认值偏乐观，大资金或流动性差的品种请调高。可以用 `--mgmt-fee 0.02 --perf-fee 0.2` 查看扣费后的结果。

所有参数都在 `mrep/config.py` 里。

## 报告里最值得看的几项

1. **分段表现（第 2 节）**：2020-07-31 前后两段的夏普差多少。原文主组合只展示了后一段；按原文数字反推，趋势类引擎在 2020 年前只有约 0.5 的夏普。
2. **引擎相关性（第 4 节）**：低相关只说明收益来源不同，不说明有收益。零收益的合成数据也能得到与原文几乎相同的 N_eff 和分散化比率。
3. **微笑曲线显著性（第 7 节）**：最差档的 t(相对线性) 是否显著为正；只是"为正"不算危机阿尔法。
4. **因子分解（第 9 节）**：加入中国在岸因子后"残差"降多少。
5. **风险模型偏差统计（第 9 节）**：1/5/21 日持有期上事前波动是否准确，用来选择 `cov_overlap`。
6. **参数扫描与 PBO（第 11 节）**：结果对未公开的参数有多敏感，挑选过程是否在挑运气。
7. **Deflated Sharpe、PSR、MinTRL（第 12 节）**：扣除"试了很多次"的运气后真实夏普 > 0 的概率；要多少年样本才能确认夏普 > 0.5。扫描只覆盖了很小的参数网格，实际研究中试过的设计通常多得多，可以在 `config.py` 里调大 `n_trials`。

## 已知局限

- 没有建模：合约整数手、保证金利息、跨境资金划转成本、冲击成本、交易所节假日错配
- 尾部保护的期权模式用 BS 模型定价（隐含波动 = 实现波动 × 1.15 + 3% 偏斜），不是真实报价；有期权数据时请替换 `mrep/options.py`
- 收益是期货超额收益口径（rf=0），与原文一致；保证金现金的利息没有计入
- 风险平价的国债部分需要较高的名义杠杆，实盘需要相应的保证金和资金规模

本代码仅用于研究和学习，不构成投资建议。
