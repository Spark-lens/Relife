# AGENTS.md

## 项目概览

Relife 将嘉信和盈透交易及现金同步为 TradingView 投资组合与 Wealthfolio 3.x 分账户数据。入口仍为 `scripts/tradingview_sync.py`（配合 `scripts/wealthfolio_export.py`），负责解析多券商流水、维护来源账本、跨券商转仓识别、历史迁移与去重，并在同一命令中输出 TradingView 与 Wealthfolio（`data/wealthfolio/`）的全量与增量 CSV。

## 运行环境

- Python 3.12
- 解释器：`/home/relife/miniforge3/envs/istorm_rag_gpu/bin/python`
- 同步脚本和测试只依赖 Python 标准库
- 所有命令默认从仓库根目录执行

## 目录说明

- `scripts/`：同步脚本
- `tests/`：与同步逻辑相关的测试
- `data/transactions/charles_schwab/`：嘉信原始交易流水输入
- `data/transactions/ibkr/`：盈透 Transaction History 分区 CSV
- `data/state/sync_state.json`：跨平台持久化来源、早期历史、转仓和导出依据（配套锁文件 `data/state/.tradingview_sync.lock`）
- `data/templates/tradingview/`：TradingView 模板和 Symbol 映射
- `data/templates/wealthfolio/`：Wealthfolio（Yahoo Finance）标的覆写映射（如 `BRKB -> BRK-B`）
- `data/tradingview/`：TradingView 导出目录，`full/` 存放完整最新全量、受限品种兼容全量与月末快照，`increment/` 存放各轮次日常增量
- `data/wealthfolio/`：Wealthfolio 3.x 分券商导出目录，`full/` 存放最新全量 CSV，`increment/` 存放日常增量 CSV（嘉信、盈透各自独立，保留全部历史标的）
- `docs/plans/`：当前同步功能的实现说明
- `portfolio/`：看板界面源码、固定版本图表库和本地完整页。`portfolio/index.html` 与 `data/cache/` 是本地产物。
- `.github/workflows/refresh-portfolio.yml`：GitHub Actions 发布完整持仓看板（`/portfolio/`）与分红页（`/dividends/`）；主定时由外部 Cloudflare Workers Cron 通过 `workflow_dispatch` 在美股收盘后准点触发，工作流内保留一条 GitHub `schedule` 兜底缓冲，同时支持推送触发与手动触发。

`ibkr` 已实现美元流水解析。`yinhe` 保留扩展占位。当前文件锁使用 Linux / WSL 的 `fcntl`。

## 常用命令

```bash
/home/relife/miniforge3/envs/istorm_rag_gpu/bin/python scripts/tradingview_sync.py --help
/home/relife/miniforge3/envs/istorm_rag_gpu/bin/python scripts/tradingview_sync.py
/home/relife/miniforge3/envs/istorm_rag_gpu/bin/python tests/test_tradingview_symbol_policy.py
```

## 数据规则

- 当前全量文件优先读取固定文件名 `tradingview_full_latest.csv`（并向后兼容旧版带日期 `tradingview_full_latest_*.csv`）。
- 默认读取嘉信和盈透目录的全部 CSV，使用账本识别新增及历史补录。
- 盈透按实际美元到账日期记入 TradingView 美元现金，原币资金与兑汇美元腿只计入一次，汇率折算损益跳过；Wealthfolio 侧则保留盈透原始多币种现金池（离岸人民币 `CNH`、`HKD`、`USD`），将汇丰原币出入金记为 `DEPOSIT` / `WITHDRAWAL`（标注汇丰来源），并将同日外汇兑换输出为成对 `TRANSFER_OUT` / `TRANSFER_IN`（美元换汇佣金单列 `FEE`）。
- 盈透 `外国预扣税` 的负额按扣税日扣减美元现金。TradingView 导出为 `$CASH / Taxes and fees`，Wealthfolio 导出为 `TAX`，有标的时保留证券代码供看板归集股息税。
- 嘉信 `Security Transfer` 识别为跨券商内部证券转仓（正数为盈透转入嘉信，负数为嘉信转出至盈透），在 TradingView 合并导出中抵消，在分券商持仓与 Wealthfolio 分账户导出中按 FIFO 自动计算转移成本并输出成对 `TRANSFER_OUT` / `TRANSFER_IN`。
- Wealthfolio 导出采用 13 列原生表头（`date,symbol,instrumentType,quantity,activityType,unitPrice,currency,fee,tax,amount,fxRate,subtype,comment`），写入前精确核对各券商持仓、美元现金及盈透多币种现金，并在 `sync_state.json` 中记录 `wealthfolio_exported_rows` 以维护全量与增量文件。
- 证券价格与佣金保留，返佣和净额结算差额按交易日期输出现金记录。
- 较新报表优先提供覆盖期间数据，同名滚动报表旧版本保存在账本中。独立同参数成交保留出现次数。
- TradingView 官方 Free 计划当前标称每个组合 20 个证券，但 2026-11-18 删除并重建组合后，当前 Desktop 3.5.1.8500 客户端和账户仍只加载 10 个证券额度。默认暂按 10 个证券生成兼容文件，只保留当前非零持仓证券，并把已清仓证券的最终现金影响折算为 `$CASH`；TradingView 修复额度配置后可提高兼容上限。
- 完整全量保留全部证券逐笔历史，兼容文件保证当前持仓和最终现金与完整全量一致。
- 兼容文件采用纯流水口径，已清仓证券的累计买卖净损益按该证券最后交易日汇总为现金；同一证券多次建仓清仓也按证券最终汇总。分红与既有现金收支按原日期保留。
- 写入前精确核对兼容文件的持仓、证券集合、持仓证券原始交易、现金、出入金及已清仓折算金额，保持累计盈亏金额与完整文件一致。
- 历史资产曲线和时间加权收益率接受简化估值，现金费用分类包含已清仓证券的折算亏损。数据来源限定为现有券商流水。
- 受限账户首次使用兼容全量替换导入，日常新增使用当前轮次的 TradingView 增量合并导入。累计历史品种将超过上限或发生历史修正时，改用兼容全量替换并重建增量起点。
- `tv_exported_rows` 保存已成功导出的追加历史，已清仓品种在增量轮次内继续占用额度。`--reset-tradingview-baseline` 可主动重建兼容导入起点，须配合 TV 全量替换。
- 兼容增量文件名使用 `_tvN` 后缀区分导出轮次，各批文件须按顺序上传。账本记录导出状态，实际上传由用户完成。
- `--dry-run` 对映射、账本和输出均无写入；历史修正须使用全量替换导入。
- 来源账本应与原始流水一起保留，已有 CSV 可由账本恢复。
- 未知 Symbol 默认阻止同步；新增映射时必须写入 `交易所:代码`。
- `data/tradingview/` 是生成产物目录，除非任务明确要求，不要覆盖历史月末快照。
- 脚本的命令行提示、错误和摘要输出使用中文。
- `Qualified Dividend` 使用分红投影。本地看板回放使用已成功导出的 `wealthfolio_exported_rows` 与配对的 `wealthfolio_portfolio_events`。实现口径和验收见 `docs/plans/portfolio-refresh-plan.md`。
- 收盘行情使用 Yahoo Finance。最近收盘日日线异常时保留有效历史，用同日完整的 Yahoo 5 分钟行情和常规收盘报价补齐。缺口无法补齐时使用最近完整的共同收盘日。
- 本地看板的历史净投入按出入金流水汇率计价，换汇使用实际进出金额；`HKD` 等非人民币入出金优先按盈透汇兑成美元时的汇率折算人民币投入。外币余额估值用当日或之前最近的账本汇率，联网刷新时自动拉取 Yahoo Finance `CNH=X` 离岸人民币汇率与 `SPY`/`QQQ` 收益对比基准，命令行汇率覆盖只应用于最终估值日。持仓表「股息（率）」列仅对 `GPIQ / GPIX / SPYI / QQQI / SCHD` 展示，无实际入账时税后月率默认按 10% 预扣税估算；待退税仅统计盈透备兑 ETF 预计次年退税（GPIX/GPIQ 85%，SPYI/QQQI 95%），嘉信默认不退税。
- 默认摘要按嘉信、盈透分组，标题右侧显示美元现金，持仓列为标的、数量和整数估算占比，按未取整占比升序、同额按代码排序。
- 展示占比使用持仓数量乘以完整历史中的最近成交价，两家券商共享参考价格，分母为各自证券估算总额。该计算用于终端展示，现金单列。
- 默认突出本次变化、TV 累计品种、合并现金及需要执行的导入操作。`--verbose` 展示来源和核对明细，无写入检查使用预计输出措辞。

## 协作约定

- 仓库收敛后只保留 `main` 分支。
- 当前仓库不使用隔离 worktree。
- 不主动提交 Git；只有任务明确要求时再提交，提交说明正文使用中文。
- 上传到 GitHub 的导出文件仅保留 `data/tradingview/full/` 与 `data/wealthfolio/full/` 下的全量文件（含最后一个完整月份的月末全量快照），原始交易流水仅保留两份全量基准文件（`data/transactions/charles_schwab/Individual_XXX389_Transactions_20260302-211123.csv` 与脱敏后的 `data/transactions/ibkr/U1XXXXX77.TRANSACTIONS.1Y.csv`）；`data/tradingview/increment/`、`data/wealthfolio/increment/` 等短时增量文件及其他滚动原始流水均不纳入 Git（已在 `.gitignore` 忽略），避免冗余与账号泄露。
- 修改数据规则时，同步检查 `README.md`、本文件和 `docs/plans/tradingview-sync-plan.md`。
- 完成修改后至少运行相关测试、`--help`，并用当前数据执行一次无写入的同步检查。
