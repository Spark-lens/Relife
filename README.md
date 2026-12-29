# Relife

将嘉信证券和盈透证券流水整理为 TradingView 投资组合与 Wealthfolio 3.x 分账户可导入数据。同一命令同步包含证券交易、分红、跨券商转仓和现金，维护 TradingView 的增量、最新全量与月末快照，以及 `data/wealthfolio/` 下嘉信和盈透各自的全量与增量 CSV。

## 使用

运行环境为 Python 3.12，仅依赖标准库，当前在 Linux / WSL 下使用文件锁。

从仓库根目录执行

```bash
# 无写入检查，展示两家券商的持仓和现金
/home/relife/miniforge3/envs/istorm_rag_gpu/bin/python scripts/tradingview_sync.py --dry-run

# 同步两家券商，生成新增量并维护完整全量和兼容全量
/home/relife/miniforge3/envs/istorm_rag_gpu/bin/python scripts/tradingview_sync.py

# 查看来源文件、精确现金和报表核对明细
/home/relife/miniforge3/envs/istorm_rag_gpu/bin/python scripts/tradingview_sync.py --verbose

# 只刷新盈透来源，保留账本中其他券商的记录
/home/relife/miniforge3/envs/istorm_rag_gpu/bin/python scripts/tradingview_sync.py --broker ibkr

# 指定单个券商文件
/home/relife/miniforge3/envs/istorm_rag_gpu/bin/python scripts/tradingview_sync.py --broker ibkr --transactions U1*****77.TRANSACTIONS.1Y.csv

/home/relife/miniforge3/envs/istorm_rag_gpu/bin/python scripts/tradingview_sync.py --help
```

默认扫描两家券商目录中的全部 CSV。盈透支持当前中文和对应英文列名的 `Transaction History` 分区报表，报表基础货币须为 USD，证券交易须以美元计价且乘数为 1。其他币种证券或未知动作会报错，来源和对账差额可通过 `--verbose` 查看。`yinhe` 仍为扩展占位。

## 终端摘要

默认按券商展示持仓，现金放在标题右侧。

```text
同步完成 · 新增 0 条

嘉信 | 现金 $143.77
标的  数量  估算占比
JD       1        1%
CQQQ     1        1%
QQQI     1        2%
GOOG   0.4        4%
IQQ      7        5%
JEPQ    14       26%
SPYI    17       29%
BOXX     8       32%

盈透 | 现金 $57.28
标的  数量  估算占比
BOXX    25      100%

TV 累计品种 8/10 · 合并现金 $201.05
输出目录  data/tradingview/
```

估算占比采用“持仓数量 × 该标的最近成交价”，以该账户全部证券估算金额为分母。最近成交价取自完整交易历史，两家账户使用相同参考价格。排序使用未取整比例，相同金额按证券代码排序，显示整数百分比。比例用于掌握粗略分布，现金单独展示。价格不全或总金额为零时占比显示“—”，空账户显示“暂无持仓”。

有新增交易时，摘要突出对应文件和合并导入方式；需要全量替换时，突出原因、全量文件和替换操作。`--dry-run` 使用“检查完成”“预计生成”等措辞。`--verbose` 在摘要后增加来源路径、精确现金、报表差额、折算品种、精度说明和本次输出文件。错误直接显示。

## TradingView 品种上限

TradingView 官方 Free 计划当前标称每个组合支持 20 个证券和 2,000 笔交易，但 2026-11-18 在 TradingView Desktop 3.5.1.8500 中删除并重新创建组合后，上传 23 个证券的完整文件仍只识别前 10 个证券和 206 笔交易。页面随后显示 8 个持股和 2 个已卖出品种，现金为 181.26 美元。当前客户端和账户实际加载的 10 品种额度与官方 20 品种政策不一致。TradingView 会统计历史上出现过的全部证券，已清仓证券仍占用该额度。

常规同步默认额外生成 `tradingview_compact_latest.csv`。该文件只保留当前非零持仓证券，并纳入这些证券的完整交易历史。已清仓证券按证券汇总全部买卖净额及成交佣金，在该证券最后交易日折算为 `$CASH` 的 `Income` / `Taxes and fees`，净额为零时省略该项调整。即使同一证券多次建仓和清仓，仍在最后交易日汇总确认累计净损益。分红按原日期折算为现金收入，已有出入金、税费、返佣及结算差额按原日期保留。已清仓证券的逐笔成交保存在完整全量和来源账本中。

写入前会核对持仓数量、证券集合、持仓证券的完整交易、现金、出入金和已清仓证券的折算金额。原始现金收支也会逐条核对日期与金额，校验失败时输出中文错误。

| 指标 | 兼容文件口径 |
| --- | --- |
| 当前持仓、现金、总资产及累计盈亏金额 | 与完整文件一致，当前市场估值采用同一 TV 行情 |
| 历史资产曲线与时间加权收益率 | 按已清仓证券最后交易日确认累计损益，采用简化估值 |
| 现金费用分类 | `Taxes and fees` 包含已清仓证券的折算亏损 |

数据来源限定为现有券商流水。首次使用兼容全量并勾选“替换全部交易历史”，建立导入起点。之后日常使用脚本生成的增量合并导入，保留现有交易历史；增量中的已清仓证券继续保留逐笔历史并计入累计品种数。累计品种将超过上限，或历史出现修正时，脚本提示使用最新兼容全量替换导入，并重新建立后续增量起点。`--compact-holding-limit` 可修改兼容文件品种上限，传 `0` 可关闭该输出。

当前数据生成完整文件 332 条、兼容文件 209 条，兼容文件含 8 个持仓证券，合并 BOXX 为 33 股，现金为 201.05410064 美元，显示为 201.05 美元。上传后核对这三个数值，并逐项核对持仓数量。

## 现金规则

- 美元直接存取款按发生日期记录为 `$CASH` 的 `Deposit` / `Withdrawal`。
- 盈透原币资金在兑汇实际产生美元时入账。提取货币对的美元腿，按账户和日期合计美元净到账，纳入报表中的美元佣金。原币入金、原币出金和 `FX Translations P&L` 计入跳过统计。
- 盈透中文报表中的 `外国预扣税` 负额按扣税日扣减美元现金。TradingView 导出为 `$CASH / Taxes and fees`，Wealthfolio 导出为 `TAX`，有标的时保留证券代码。
- 证券买卖保留数量、成交价格和付出的佣金。返佣及净额与成交价格计算之间的结算差额按原交易日生成 `Income` / `Taxes and fees` 现金记录，计算依据保存在同步账本中。
- 嘉信以原始 `Amount` 作为结算金额。仅有旧 TradingView 历史时，逐笔按美分四舍五入还原结算金额。负分红及预扣税通过现金费用表达。
- 合并组合承接内部股票转仓的原始买入成本。嘉信流水中的 `Security Transfer`（如 `2026-03-02` 盈透转入 `BOXX 26`、`2026-11-23` 转出至盈透 `SPYI 17`）自动记入账本转仓表，在 TradingView 合并导出中抵消，在分券商对账和 Wealthfolio 分账户导出中按 FIFO 成本成对体现。

## Wealthfolio 分账户同步

Wealthfolio 3.x 无 10 个标的限制且单账户原生支持多币种现金池。执行常规同步命令 `scripts/tradingview_sync.py` 时，会在 `data/wealthfolio/` 目录自动生成并维护两家券商各自的全量与增量 CSV（不新增独立执行命令）：

- **输出文件**：
  - `data/wealthfolio/full/wealthfolio_charles_schwab_full_latest.csv`：嘉信完整历史全量（保留全部 23 个历史标的，`BRKB` 自动映射为 `BRK-B`）。
  - `data/wealthfolio/full/wealthfolio_ibkr_full_latest.csv`：盈透完整历史全量。
  - `data/wealthfolio/increment/wealthfolio_<broker>_increment_START_END.csv`：日常纯新增交易时生成的对应券商增量文件。
- **格式规范**：13 列 Wealthfolio 3.x 原生表头（`date,symbol,instrumentType,quantity,activityType,unitPrice,currency,fee,tax,amount,fxRate,subtype,comment`），`amount` 为终值现金变动绝对值，同日同参数独立成交使用稳定秒偏移 ISO-8601 时间戳（`YYYY-MM-DDTHH:MM:SS`）防止被误去重。
- **汇丰出入金与多币种**：无需新建空汇丰账户。盈透的汇丰双币种出入金直接按原币记为 `DEPOSIT` / `WITHDRAWAL`（保留离岸人民币 `CNH` 与港币 `HKD`，携带当日汇率 `fxRate` 与 `汇丰入金` / `出金至汇丰` 备注）；真实外汇成交按日汇总为成对 `TRANSFER_OUT` / `TRANSFER_IN`（美元换汇佣金单列 `FEE`），精确还原盈透账户内的 `CNH`、`HKD`、`USD` 分币种现金余额。
- **跨券商转仓**：在转出券商生成 `TRANSFER_OUT`、转入券商生成 `TRANSFER_IN`（按转出方历史买入 FIFO 自动计算单位成本与总成本），导入到 `嘉信` 与 `盈透` 账户后可在 `Relife` 组合中完整对齐持仓、现金与成本。
- **写入前核对**：与 TradingView 同步一样，在落盘前精确校验两家券商的持仓、美元现金及盈透多币种现金；`--dry-run` 下同样执行校验且无任何文件写入。可通过 `--wealthfolio-dir` 自定义输出目录。

## 历史与重复同步

首次运行时从最新全量补足嘉信早期历史，券商原始流水覆盖期间优先使用原始记录。已有账户经确认的 2026-02-03 手工期初记录会与盈透 26 股 BOXX 的真实买入对应，移除手工买入及 3,037.72 美元入金，转仓日期保留为空。

账本按券商、账户、日期、动作和金额等字段匹配来源。同一份报表中的独立同参数交易保留次数，重叠报表合并相同记录。生成时间更新的报表优先提供重叠期间数据。同名滚动报表被覆盖时，旧版本保留在账本中，用于还原更早历史。历史补录通过账本识别。

导出为标准六列 CSV。只有日期的同参数独立交易使用稳定的秒数偏移，确保 TradingView 导入时能保留全部成交。偏移时间用于区分记录，原始日期保存在账本中。

首次历史整理、账户升级或后续历史修正时，使用完整最新全量并勾选“替换全部交易历史”，可得到全部证券的逐笔历史。品种额度充足的完整组合可使用增量文件导入日常新增记录。受限账户首次使用兼容全量替换导入，之后按摘要提示使用增量合并或兼容全量替换。

## 后续新增交易的操作

1. 将嘉信、盈透新导出的原始 CSV 放到各自 `data/transactions/` 券商目录，保留已有流水，支持重叠日期的文件。
2. 执行一次常规同步，脚本会读取两家流水并去重。券商原始文件由脚本转换成 TradingView 六列 CSV。
3. 摘要提示“合并导入”时，按提示上传 `tradingview_increment_起始日期_结束日期_tvN.csv`，保留现有交易历史。同一轮次的各批增量按顺序上传，遗漏时补传对应批次。
4. 摘要提示“替换全部交易历史”时，上传最新兼容全量，之后使用新轮次的增量。完整全量始终保留全部逐笔历史。

导出起点记录的是已生成文件，上传动作由用户完成。交易频率低时，可以持续追加直到累计历史品种触及额度。当前没有新增交易时，摘要显示新增为 0，并保留已生成的全量文件。

需要主动用最新兼容全量重新校准时执行

```bash
/home/relife/miniforge3/envs/istorm_rag_gpu/bin/python scripts/tradingview_sync.py --reset-tradingview-baseline
```

将该次兼容全量在 TV 中替换导入，再上传后续新轮次增量。轮次区分可防止相同日期的增量文件混入较早导入起点的记录。默认兼容模式关闭时，完整组合继续使用原有增量文件名。

## 本地持仓看板与 GitHub Pages 自动发布

交易流水仍由 `scripts/tradingview_sync.py` 更新。可以单独运行 `scripts/portfolio_refresh.py` 更新最近一个已收盘美东交易日的行情并生成 `portfolio/index.html`。用浏览器打开该文件即可查看合并、嘉信和盈透视角，页面内置图表依赖。`--no-fetch --dry-run` 用现有行情校验账本、估值及渲染。

Yahoo Finance 的最近收盘日日线缺失或未通过价格校验时，默认尝试用同日完整的常规交易时段 5 分钟行情和收盘报价补齐，无需配置密钥。当天行情无法补齐时，看板会显示最近有完整行情的共同收盘日。

出入金按对应流水汇率记入美元净投入，换汇使用实际原币和到账金额。外币余额仍按原币保存，按估值日或之前最近的账本汇率折算。`--cnh-rate` 和 `--hkd-rate` 仅覆盖最终估值日。月股息率使用最多 12 个月的每股月均派息和当前收盘价计算，单月已有数据即可展示。税后率依据可归属的实际扣税。

```bash
PY=/home/relife/miniforge3/envs/istorm_rag_gpu/bin/python
"$PY" scripts/portfolio_refresh.py
"$PY" scripts/portfolio_refresh.py --no-fetch --dry-run
```

将仓库 **Settings → Pages → Source** 设为 **GitHub Actions** 后，工作流 `.github/workflows/refresh-portfolio.yml`（**Actions → 刷新持仓看板**）会基于仓库内的 `data/state/sync_state.json` 拉取最新美股收盘行情，同时发布[完整持仓看板](https://spark-lens.github.io/Relife/portfolio/)与[分红页](https://spark-lens.github.io/Relife/dividends/)（访问仓库根路径自动跳转至完整持仓看板）：

- **定时自动刷新**：主定时由外部 Cloudflare Workers Cron Triggers 在周一至周五美股收盘后（UTC `21:30` / `23:30`，即北京时间周二至周六 `05:30` / `07:30`）调用 `workflow_dispatch` 准点触发，绕开 GitHub Actions 自带 `schedule` 队列延迟；工作流内另保留一条 GitHub 原生 `schedule`（UTC `02:19`，北京时间周二至周六 `10:19`）作为兜底缓冲，即使数日或一周无交易也能保持最新标的价格。
- **推送与手动触发**：推送更新的 `data/state/sync_state.json` 或 `dividends/index.html` 时自动触发，也可随时在 Actions 页面手动点击 **Run workflow** 立即刷新。行情拉取失败时中止本次部署，线上保留最近成功发布的版本。交易日历当前覆盖 2021–2028 年。

实施范围见 [持仓看板计划](docs/plans/portfolio-refresh-plan.md)，恢复步骤见 [备份与回退](docs/plans/portfolio-rollback.md)。

## 数据目录

| 路径 | 用途 |
| --- | --- |
| `data/transactions/charles_schwab/` | 嘉信原始 CSV |
| `data/transactions/ibkr/` | 盈透分区 CSV，可同时放置一年、七天等重叠报表 |
| `data/templates/tradingview/` | TradingView 模板和 Symbol 映射 |
| `data/templates/wealthfolio/` | Wealthfolio 标的覆写映射（如 `BRKB -> BRK-B`） |
| `data/state/sync_state.json` | 跨平台持久化来源账本、早期历史、转仓和 TV/Wealthfolio 导出依据，应与原始流水一起保留 |
| `data/tradingview/full/tradingview_full_latest.csv` | 最新合并完整全量 |
| `data/tradingview/full/tradingview_compact_latest.csv` | 适配受限品种数的兼容全量，保留当前持仓并折算已清仓证券现金 |
| `data/tradingview/full/tradingview_full_YYYY-MM-DD.csv` | 月末快照，已有快照保留 |
| `data/tradingview/increment/tradingview_increment_*_tvN.csv` | 从兼容起点追加的日常新增记录，N 表示导出轮次 |
| `data/tradingview/increment/tradingview_increment_*.csv` | 完整组合的原有增量格式 |
| `data/wealthfolio/full/wealthfolio_<broker>_full_latest.csv` | Wealthfolio 分券商最新完整全量 CSV |
| `data/wealthfolio/increment/wealthfolio_<broker>_increment_*.csv` | Wealthfolio 分券商日常新增增量 CSV |

写入使用文件锁及原子替换（锁文件位于 `data/state/.tradingview_sync.lock`，已被 `.gitignore` 忽略）。账本先持久化，再导出 CSV，全部导出完成后更新成功导出的历史基线。中断后收到新流水仍会保留待导出的增量，同日期范围的新增批次合并到既有增量文件。`--dry-run` 对来源、映射、账本、CSV 和输出目录均无写入。

`--output-dir` 可指定输出目录，`--state-dir` 可指定账本与锁目录；使用自定义 `--output-dir` 时默认将账本隔离在该目录下，首次使用时回退读取 `data/state/sync_state.json` 或 `--tradingview-dir` 的既有账本/全量。`--skip-full-maintenance` 仅输出新增部分并保持账本进度。包含历史修正时，需常规同步生成全量后替换导入。日常完整输出使用常规同步；兼容全量可用于首次建立组合或重新校准。

## Symbol 映射与测试

`symbol_map.json` 中证券映射使用 `交易所:代码`，例如 `CBOE:BOXX`。未知 Symbol 默认阻止同步。确认交易所后可显式使用 `--unknown-symbol-exchange` 补充映射，现金记录使用保留代码 `$CASH`。

```bash
/home/relife/miniforge3/envs/istorm_rag_gpu/bin/python -m unittest discover -s tests -v
```

CSV 导入格式依据 [TradingView 官方说明](https://www.tradingview.com/support/solutions/43000756010-how-to-create-a-portfolio-via-transaction-import/)。
