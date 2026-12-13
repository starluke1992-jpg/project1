# 趋势跟踪信号：BOLL + KAMA 动量 + 波动率角度

截图里的 开多 / 开空 / 平仓 信号可以用代码实现。这个仓库把截图上的每个指标和信号规则反推了出来，
用 Python 实现，另有 **通达信** 和 **文华财经** 公式版本（见 [formulas/](formulas/README.md)），
三个版本的信号逐K线一致。在从截图读出的行情数据上做了验证：

- 截图上的 20 个信号，复现出 **18 个**（日期误差不超过 ±1 根K线）
- 2022-04 ~ 2023-06 期间，**95.2%** 的K线上持仓方向（多/空/空仓）与截图一致

![复现效果](docs/example_IF.png)

## 指标（三类因子）

| 截图名称 | 定义 | 因子 |
|---|---|---|
| BOLL(20,2) | 中轨 = MA(C,20)，上下轨 = 中轨 ± 2×STD(C,20)（样本标准差） | 趋势 |
| KAMA | Kaufman 自适应均线 KAMA(10,2,30) | 趋势/动量 |
| MID | EMA(C,5) | 动量 |
| DIFF_MK | MID − KAMA | 动量 |
| BB_Width_Angle | ATAN((W/REF(W,1) − 1)×100) 转角度，W = (上轨−下轨)/中轨 | 波动率 |
| ATR_Angle | ATAN(ATR − REF(ATR,1)) 转角度，ATR = MA(TR,20) | 波动率 |

这些定义是从截图像素读数推出来的，并用表头数值核对过（2022-07-08 那根K线）：

| | 截图表头 | 本实现 |
|---|---|---|
| BOLL / UPPER / LOWER | 4168.7 / 4368.9 / 3968.6 | 4171.9 / 4371.4 / 3972.3 |
| MID | 4241.38 | 4244.24 |
| KAMA | 4191.93 | 4202.31（样本缺少 2022-03 之前的预热数据） |
| BB_Width_Angle | −75.29 | −75.44 |
| ATR_Angle | −69.71 | −65.94 |

## 信号规则

信号在收盘时确认，且只在空仓时开仓：

- **开多**：收盘 > BOLL 中轨，DIFF_MK > 0.2×ATR，BB_Width_Angle > 0，ATR_Angle > 0
- **开空**：收盘 < BOLL 中轨，DIFF_MK < −0.2×ATR，BB_Width_Angle > 0，ATR_Angle > 0
- **平仓**（任一条件触发）：
  - BB_Width_Angle < 0 且 ATR_Angle < 0（波动率收敛），并且收盘价反向穿过 KAMA
    （多单：收盘 < KAMA；空单：收盘 > KAMA）
  - 移动止损（吊灯止损）：多单收盘 < 最近 10 根K线最高价 − 2.5×ATR；空单收盘 > 最近 10 根K线最低价 + 2.5×ATR。
    `Params(trail_atr_mult=0)` 可关闭

规则的含义是：趋势（价格在中轨哪一侧）、动量（DIFF_MK 的方向）、波动率（布林带张口且 ATR 放大）
三者共振时进场；波动率收敛、价格又回到 KAMA 另一侧时离场，或者从近期高点（低点）回撤超过 2.5 倍 ATR 时止损。

移动止损对应原作者文章里的“以波动幅度为核心的跟踪最高价的止盈止损”。
这里用“最近 10 根K线”的最高价，而不是“开仓以来”的最高价：两种写法在截图上的吻合度一样（都是 18/20），
在随机行情上模拟的 5000 多笔交易里，交易次数、持仓长度也几乎相同；但前者不依赖持仓状态，通达信公式才能算得和 Python 版完全一致。

按截图副图上读出的数值，截图里 10 次开仓全部满足开仓条件；其中 9 次正好落在上次平仓后条件第一次全部满足的那根K线上。
唯一的例外是 2022-05-09：条件已经满足，截图却没有开空。所以开仓规则基本可以确定。
平仓规则是在几种候选规则里，与截图吻合最好的一种，确定性比开仓规则低；
止损倍数 2.5 是在 20 个信号上比较几十种参数后选出来的，有过拟合成分。

## 与截图逐条对比

| 截图 | 本实现 | |
|---|---|---|
| 2022-04-11 开空 | 2022-04-11 开空 | ✓ |
| 2022-04-29 平仓 | 2022-04-29 平仓 | ✓ |
| 2022-05-31 开多 | 2022-05-31 开多 | ✓ |
| 2022-07-08 平仓 | 2022-07-12 平仓 | 晚 2 根 |
| 2022-07-15 开空 | 2022-07-15 开空 | ✓ |
| 2022-08-15 平仓 | 2022-08-12 平仓 | ✓（早 1 根） |
| 2022-08-24 开空 | 2022-08-24 开空 | ✓ |
| — | 2022-09-13 平仓、09-16 开空 | 中途多了一次平仓再开空 |
| 2022-10-13 平仓 | 2022-10-14 平仓 | ✓（晚 1 根） |
| 2022-10-24 开空 | 2022-10-24 开空 | ✓ |
| 2022-11-03 平仓 | 2022-11-03 平仓 | ✓ |
| 2022-11-08 开多 | 2022-11-08 开多 | ✓ |
| 2022-12-20 平仓 | 2022-12-20 平仓 | ✓ |
| 2023-01-05 开多 | 2023-01-06 开多 | ✓（晚 1 根） |
| 2023-02-06 平仓 | 2023-02-03 平仓 | ✓（早 1 根） |
| 2023-02-17 开空 | 2023-02-17 开空 | ✓ |
| 2023-03-24 平仓 | 2023-03-24 平仓 | ✓ |
| 2023-04-24 开空 | 2023-04-24 开空 | ✓ |
| 2023-05-09 平仓 | 2023-05-08 平仓 | ✓（早 1 根） |
| 2023-05-12 开空 | 2023-05-09 开空 | 早 3 根 |
| 2023-06-15 平仓 | 2023-06-14 平仓 | ✓（早 1 根） |
| — | 2023-06-16 开多 … 2023-08-14 开空（共 5 个） | 截图此后没有信号 |

不加移动止损（`trail_atr_mult=0`）时是 16/20、94.9%。
剩下的差异主要来自两点：样本数据是从截图像素读出来的，每根K线有 ±5~10 点误差；
另外原作者的平仓逻辑里可能还有截图上看不出来的条件。

## 使用

```bash
pip install -r requirements.txt

# 用仓库自带的样本（从截图读出的 IF 主力连续，2022-03-04 ~ 2023-08-15）
python -m trend_signals --csv data/IF_main_digitized.csv --plot chart.png

# 用自己的行情 CSV（列名 date/open/high/low/close，或 日期/开盘/最高/最低/收盘）
python -m trend_signals --csv my_data.csv --plot chart.png

# 用 akshare 在线拉取新浪主力连续合约（需 pip install akshare）
# 建议往前多取一段数据给指标预热，再用 --from-date 只看需要的区间
python -m trend_signals --akshare IF0 --start 2021-06-01 --from-date 2022-03-04 --plot chart.png
```

在 Python 里调用：

```python
from trend_signals import load_csv, generate_signals, trades, summary, Params

df = load_csv("data/IF_main_digitized.csv")
sig = generate_signals(df, Params(momentum_atr_mult=0.2))   # 所有参数都可调
print(sig[sig["signal"] != ""][["close", "signal"]])
tr = trades(sig)
print(summary(tr, multiplier=300))                           # IF 每点 300 元
```

`sig` 里包含全部指标列（boll/upper/lower/kama/mid/diff_mk/bb_width_angle/atr/atr_angle）、
`signal`（open_long/open_short/close_long/close_short）和 `position`（1/0/−1）。

### 通达信 / 文华公式

`formulas/` 下有通达信主图公式 + 4 个副图指标，以及文华交易模型 + 4 个辅助指标。
导入方法和注意事项见 [formulas/README.md](formulas/README.md)。

## 注意

- `data/IF_main_digitized.csv` 是从截图上逐根K线读出来的，只用于演示和回归测试，不能拿来做真实回测。
  它的日期是按交易日历推算的（2022-07-08 与截图表头对得上）。
- 截图用的是前复权的主力连续数据。akshare 的新浪主力连续没有复权，换月时会跳空，
  所以价格水平和个别信号会和截图不同。
- 用真实数据时，开始日期前至少留 60 根K线给指标预热；KAMA 的慢速平滑常数记忆很长，预热越长越接近行情软件里的值。
- 信号按收盘价确认，回测也按当根收盘价成交。实盘中应在下一根K线执行，会有滑点。
- 移动止损只按收盘价判断，不是盘中触价止损；跳空时实际亏损会超过 2.5 倍 ATR。
- ATR_Angle 的数值大小取决于品种的点数（ATR 每天变化几个点），规则只用它的正负号，换品种不需要改。
- 截图的 IF 示例只有 13 笔交易，样本太少，不能说明策略有效。上真实资金前，请用全品种、更长的历史数据回测。

## 测试

```bash
python -m pytest -q
```

测试覆盖指标公式、与截图表头数值的核对、与截图信号的吻合度、无未来函数（截断数据后之前的信号不变）、
交易配对和统计，以及通达信 / 文华公式与 Python 版逐K线一致
（用 `tests/formula_interpreter.py` 这个小解释器直接运行 `formulas/` 里的公式文本）。

## 数据接入（AKShare）

`datasource/` 封装了 AKShare 的取数接口：统一字段、本地 CSV 缓存（增量更新）、数据检查、网络自检。

### 安装

建议用虚拟环境。Debian/Ubuntu 的系统 Python 直接 `pip install akshare` 可能因为依赖 jsonpath 编译失败，虚拟环境里没有这个问题：

```bash
python -m venv .venv
.venv/bin/pip install -r requirements-data.txt
```

### 使用

```bash
# 1. 先检查当前网络能连上哪些数据网站
.venv/bin/python -m datasource check

# 2. 拉取方案 A 的全部序列（ETF、全收益指数、美股/港股指数、黄金、国债收益率、回购利率、汇率）
.venv/bin/python -m datasource universe
.venv/bin/python -m datasource universe --only hs300,gold --start 2015-01-01   # 只拉部分

# 3. 期货
.venv/bin/python -m datasource main RB0 M0 CU0                                 # 主力连续（未复权，只适合粗看）
.venv/bin/python -m datasource contracts --market SHFE --start 2024-01-01 --end 2024-03-31  # 逐合约日线
.venv/bin/python -m datasource fees                                            # 手续费与保证金表
```

在 Python 里：

```python
from datasource import SeriesCache

cache = SeriesCache()                                  # 缓存在 data/cache/
df = cache.get("etf", "510300", start="2015-01-01")    # 后复权日线，以日期为索引
```

- 资产清单在 `config/universe_A.csv`，`source` 列可选：etf、csindex、index_cn、us_index、hk_index、gold_sge、
  cn_bond_yield、fx、repo、futures_main。
- 缓存放在 `data/cache/`，不进 git。再次运行只拉新数据；如果新拉的数据和缓存对不上（上游改了历史），会整条重拉。
- 每条序列拉完会自动检查：断档、单日涨跌超过 20%、价格长时间不变、利率超出范围等，结果打印在后面。
  期货主力连续的"单日涨跌过大"多半是换月跳空，这正是不能直接拿它算收益的原因。
- `config/universe_A.csv` 里有几个代理代码（红利低波全收益、有色和能化的期货代理）是粗略选择，备注列里写明了，联网后请核对。

### 在云端环境中使用

云端环境的出网代理只支持 https，默认不放行这些数据网站。在会话标题栏打开环境菜单 → Edit → Network access，
把下面这些域名加进 Allowed domains（`python -m datasource check` 也会列出连不上的域名）：

```
push2his.eastmoney.com, 80.push2.eastmoney.com, stock2.finance.sina.com.cn, finance.sina.com.cn,
bond.finance.sina.com.cn, www.csindex.com.cn, www.sge.com.cn, www.safe.gov.cn, www.chinamoney.com.cn,
www.shfe.com.cn, www.ine.cn, openctp.cn
```

大商所、郑商所、中金所、广期所的逐合约数据接口走 http，云端用不了，需要在本地运行 `contracts` 命令。

## 回测（方案 A / 方案 B）

```bash
# 1. 取数（见上一节）
.venv/bin/python -m datasource universe                     # 方案 A 需要的全部序列
.venv/bin/python -m futures build --markets SHFE,INE        # 方案 B：逐合约数据 → 复权连续序列
#    大商所、郑商所、中金所、广期所只能在本地取：--markets SHFE,INE,DCE,CZCE,CFFEX,GFEX

# 2. 回测（默认只看开发期 2011–2018）
.venv/bin/python -m research run A          # 等权、股六债四、静态风险平价、方案A v1、挑战者（负向趋势因子近似）
.venv/bin/python -m research run B          # B1（带/不带趋势过滤）、B2（四个信号）、60/40 组合

# 3. 留出期：规则冻结后只跑一次
.venv/bin/python -m research run A --period holdout --confirm-holdout

# 不联网时，用合成数据检查代码能否跑通（结果没有任何意义）
.venv/bin/python -m research run A --synthetic
```

- 报告写到 `reports/<方案>_<区间>.md`，附净值和回撤图。
- 每次用真实数据回测都会自动登记到 `research/trials.csv`（合成数据不登记），最终报告要写明一共试了多少次。
- 时间顺序：信号日收盘计算，下一个交易日收盘成交；测试里有截断检查，保证不用未来数据。
- 原则、规则和验收标准见 [docs/plan_A_B.md](docs/plan_A_B.md)。

### 方案 A 的评估（模块 1–5）

```bash
.venv/bin/python -m research evaluate A                       # 开发期
.venv/bin/python -m research evaluate A --target data/private/target_nav.csv   # 带复制度检验
.venv/bin/python -m research evaluate A --period holdout --confirm-holdout     # 规则冻结后
.venv/bin/python -m research evaluate A --synthetic --n-random 100             # 合成数据测通
```

报告写到 `reports/A_evaluation_<区间>.md`，五部分：

1. **趋势过滤检验**（`research/trend_eval.py`）：有、无过滤对比；空仓期资产收益是不是真的更差；
   交易统计（胜率、赔率、盈亏比、每笔期望、持有天数，口径同作者 11/5、12/1 两篇）和加权赔率拆解；
   随机择时基准：把"持有/空仓"序列在评估区间内循环平移，看真实信号是否明显好于随机时点。
2. **捕获率与市场环境**（`research/capture.py`）：上行/下行捕获、相关性、贝塔；按股债涨跌分四种环境。
3. **收益归因**（`research/attribution.py`）：纯风险平价 → 加上限 → 加趋势过滤 → 扣成本，逐步叠加；按资产拆贡献。
4. **压力情景**（`research/stress.py`）：2013 钱荒、2016 年底债灾、2022 海外股债双杀、2026 年两段等窗口
   （只统计完全落在评估区间内的）；集中度；股债同跌、长债大跌等假设冲击。
5. **复制度检验**（`research/replication.py`）：和一条外部目标净值比较相关性、跟踪误差、捕获率。
   目标文件是 CSV：第一列日期，第二列目标净值，第三列（可选）基准净值。这类文件涉及第三方产品业绩，
   放在 `data/private/`（已在 .gitignore 里，不进 git）；`data/private/target_nav.csv` 存在时自动使用。
   目标净值不在评估区间内就跳过——作者 2026 年的净值属于留出期，要等规则冻结后再比较。

### 作者 2.0 的公开近似（`replica/`）

按作者文章里公开描述的做法搭一个近似模型。它的用途是推断作者近期的持仓和操作，不参与方案 A 的规则选择：
方案 A 仍然只用开发期数据定规则，这里用到的 2026 年数据只做描述。

- 资产池：文章点名的 12 个资产，用公开数据近似。A 股和 QDII 用 ETF（Yahoo），国债、黄金和商品用期货单个合约（新浪），
  主力按前一日持仓量选，只往远月换（`replica/universe.py`、`sources.py`、`build.py`）。
- 满负荷权重：每周一次，5 个大类等风险，大类内按波动率倒数；60 天风险窗口、RMT 去噪、目标波动 10%、杠杆不超过 4 倍。
  另外实现了 HRP 和 HERC 作对照（`replica/hrp.py`）。
- 负向趋势因子：每天算。趋势力度（对数价格回归斜率的 t 值）低于 0 就清仓、持有现金，被清掉的权重不分给别的资产。
  窗口 15 天，国债单独用 60 天（`replica/model.py`）。
- 参数怎么来的：`python -m replica calibrate`。分配方法和窗口，按文章披露的满负荷权重挑；
  因子参数按 8 月一篇披露的进出日期挑，再用 11 月一篇披露的操作检验（`replica/calibrate.py`、`events.py`）。

```bash
.venv/bin/python -m replica fetch --refresh   # 下载 / 更新行情（需要放行 query1.finance.yahoo.com、stock2.finance.sina.com.cn）
.venv/bin/python -m replica run               # 当前持仓、下一交易日的动作、最近进出、和作者披露的对照
.venv/bin/python -m replica calibrate         # 参数校准
```

和作者有关的输入都放在 `data/private/`，报告写到 `reports/private/`，两处都在 .gitignore 里：
`target_nav.csv` 是作者净值，`author_events.csv` 是进出场，`author_weights.csv` 是满负荷权重，格式见对应模块的说明。
缺哪个文件，就跳过对应的那部分。

## 后续规划

在单品种信号之上搭组合层（ETF 趋势过滤风险平价、期货杠杆风险平价 + 趋势 CTA）的原则和实现路径，
见 [docs/plan_A_B.md](docs/plan_A_B.md)。
