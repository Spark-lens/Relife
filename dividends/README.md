# 备兑期权 ETF 分红数据

> **在线交互模拟看板（TradingView 风格）**：[点击打开（需开启 GitHub Pages）](https://spark-lens.github.io/Relife/dividends/) · 本地可直接打开 [index.html](index.html)，更新 Excel 后运行 `python3 scripts/export_dividends_html.py` 即可同步刷新。

[备兑期权ETF - 分红数据统计.xlsx](<备兑期权ETF - 分红数据统计.xlsx>) 收录 GPIX、GPIQ、QQQI、SPYI 自各自上市起至 **2026 年 12 月 8 日美股收盘**的现金分红。工作表依次为 **备兑期权 - 模拟收益、年汇总、GPIX汇总、GPIQ汇总、QQQI汇总、SPYI汇总**。年汇总按 **GPIX、GPIQ、SPYI、QQQI** 分组，每组内按年份升序排列。

## 月表字段

| 字段 | 含义 |
|---|---|
| 月份、除息日 | 月份按美东除息日期归属。 |
| 取价日（除息日前一个交易日收盘价） | 此列填写日期。遇到周末或休市日，向前找到除息日前最近一个交易日。 |
| 标的价格（未复权收盘价） | 取价日的日线 `Close`，不因现金分红调整。这是分红比例的分母。 |
| 除息日收盘价 | 除息日的日线 `Close`，用于对照除息前后的两个收盘时点。两者的差额同时反映除息和市场价格变动。 |
| 分红金额（月）、分红比例（月） | 金额为当月每股现金分红之和。各笔分红比例分别计算后相加。 |
| 分红次数、派息日、备注 | 次数为当月已除息的笔数。派息日是基金安排付款的日期。备注用于说明同月多笔、日期核对、无除息或待除息。 |

## 计算和归属

- 单笔分红比例 = 每股分红金额 ÷ 除息日前一个交易日的未复权收盘价。月度和年度比例均以未四舍五入的逐笔结果相加，最后显示到百分比小数点后四位。比例只统计现金分红，股价涨跌、再投资和税费均未计入。
- 「分红比例（年）」等于该标的当年各月「分红比例（月）」之和，反映当年按除息日归属的实际累计分红比例。以 GPIX 2023 年为例，按两笔除息各自的取价计算，`0.30308 ÷ 42.948 + 0.31301 ÷ 44.226 ≈ 1.4134%`。
- 「分红比例（年化率）」等于同行「分红比例（月平均）」× 12，用于在上市首年、跨年提前除息年份（如 GPIX/GPIQ 2024 年仅 11 次除息）或未满完整自然年（如 SPYI/QQQI 2026 年截至 12 月 8 日仅 11 次）横向对比真实年化分红强度，避免按日历天数硬算导致异常放大或缩小。
- 年汇总按自然年归属。完整年度截至 12 月 31 日，上市首年从首个上市交易日起算，2026 年统计到 12 月 8 日。分红金额按每股汇总，部分年度按实际发生额和实际笔数列示。
- 年表中的「分红金额（月平均）」和「分红比例（月平均）」按实际派息日归集，以当年截至统计日实际发放的正常分红次数作分母。若发行人将同一期正常分红拆成多笔，逐笔计算后合并为一次。现金金额低于通常水平时，查发行人公告和同一期的其他记录，确认是否有拆分或特别分派。单元格批注列出计入的次数和派息日。
- 跨年派息在上述两列中归入实际付款年份。比如 GPIX 和 GPIQ 在 2023 年 12 月 28 日除息、2024 年 1 月 4 日支付的那笔，计入 2023 年的年度分红合计和 2024 年的派息月平均。2026 年截至统计日，GPIX、GPIQ 各实际发放 12 次正常分红，SPYI、QQQI 各发放 11 次。
- 同月有多笔时，日期和价格按除息顺序列在同一行，分红金额和比例显示月合计。备注列保留逐笔金额，分红比例单元格的批注列出逐笔计算。
- 2023 年 12 月，GPIX 和 GPIQ 各有两笔分红。高盛日程将它们分别标为 11 月和 12 月分红：常规节奏下 12 月期分红本应在次年 1 月初除息，因年末税务分派安排，该笔除息日提前至 2023 年 12 月 28 日（派息日仍为 2024 年 1 月 4 日），从而导致 2023 年 12 月有两笔除息、2024 年 1 月无除息。按除息年归属两笔均计入 2023 年「分红比例（年）」，第二笔按实际派息日归入 2024 年派息月平均与年化率。 [高盛 2023 年分派日程](https://www.gsam.com/content/dam/gsam/pdfs/us/en/tax-information/2023/EI-51%20Cap%20End_Distribution-2023%20ETF.pdf?rd=n&sa=n#page=2)
- 已结束且无除息的月份，金额和比例记为 0，日期和价格留空。QQQI、SPYI 在统计截止日仍待 2026 年 12 月除息，因此这两张表的当月金额和比例留空，次数为 0。 [QQQI 日程](https://neosfunds.com/qqqi/#distributions) · [SPYI 日程](https://neosfunds.com/spyi/#distributions)

## 备兑期权 - 模拟收益

- 本表用于按不同配置比例、右侧参数区的模拟本金（默认 `$100`，`L5` 单元格）与税务假设（分红预扣税率默认 `10%`，`L6` 单元格；各标的退税后有效税率位于 `C` 列），测算组合的税前/税后理论收益率与月度/年度收益金额。交互看板默认配置已对齐 `S31_50` 主策略近 10–17 年回测约 50% 的长期常态风险仓位（双标 1:1 对称，其余停泊 `BOXX`）：高盛备兑（GPIX 25%、GPIQ 25%、BOXX 50%）与 NEOS 备兑（SPYI 25%、QQQI 25%、BOXX 50%）。
- 收益率数据来源：
  - 备兑 ETF（GPIX、GPIQ、SPYI、QQQI）：「收益率（月）」动态引用各自月表自上市以来全部正常分红的逐笔分红率均值（样本次数依次为 37、37、51、34 次），「收益率（年）」按 12 次折算。高盛 2023 年 12 月两笔除息各对应一个正常分红期间；NEOS 2025 年 4 月的低额记录中，SPYI 每股 0.46160、QQQI 每股 0.53090，发行人均列为当期正常月度分红，统计各记一次。 [高盛 2023 年分派日程](https://www.gsam.com/content/dam/gsam/pdfs/us/en/tax-information/2023/EI-51%20Cap%20End_Distribution-2023%20ETF.pdf?rd=n&sa=n#page=2) · [SPYI 2025 年 4 月公告](https://neosfunds.com/wp-content/uploads/SPYI-19a1-Notice-4.23.25-Confidential.pdf#page=1) · [QQQI 分派历史](https://neosfunds.com/qqqi/#distributions)
  - BOXX（价格增值）：不计分红因素，仅按上市首日 2022 年 12 月 28 日参考价 100.03 与统计截止日 2026 年 12 月 8 日收盘价 119.34（跨度 1,441 天）复利折算「收益率（年）」4.5754% 与「收益率（月）」0.3735%（2024 年 8 月 13 日 `$0.291`/股属罕见一次性资本利得分派，不纳入模拟）。 [BOXX 发行人分派记录](https://funds.alphaarchitect.com/boxetf/#distributions) · [BOXX 两个价格时点](https://morfit.com/etfs/boxx/)
- 税务模拟口径（面向非美国税务居民、盈透账户持仓）：
  - 当月派息时按右侧 `L6`（默认 10%）预扣税款，次年年初盈透按发行人 1099-DIV / Form 8937 公布的 ROC 比例自动退税；表中 `C` 列「有效税率」默认假设高盛 1.5%（对应约 85% ROC 退税）、NEOS 0.5%（对应约 95% ROC 退税）、BOXX 价格增值 0%（资本利得免美股税），可按实际退税比例自行调整。
  - 表内将单标的自身收益率（「收益率（月）」「收益率（年）」）与组合加权贡献（「组合收益贡献（月）」「组合收益贡献（年）」）分列，并在每个组合底部同列上下对照给出：**「组合合计（税前）」**、**「组合合计（税后含退税）」**、**「其中：现金分红（含退税）」**与**「其中：现金分红（税后，当月扣10%税）」**。
- 备兑 ETF 仅计现金分红，股价涨跌、分红再投资未计入；金额按两位小数展示时，分项之和与合计可能存在 `$0.01` 四舍五入尾差。各标的按自身上市日起算历史均值（共同观察期 2024 年 2 月至 2026 年 11 月对组合现金分红年化均值影响小于 0.015%/年）。

## 数据来源

- 价格使用 Yahoo Finance 日线的 `Close`，两列收盘价口径一致。 [GPIX](https://finance.yahoo.com/quote/GPIX/history/) · [GPIQ](https://finance.yahoo.com/quote/GPIQ/history/) · [QQQI](https://finance.yahoo.com/quote/QQQI/history/) · [SPYI](https://finance.yahoo.com/quote/SPYI/history/)
- GPIX 和 GPIQ 的每股金额及历史日期以分派历史为基础，对照高盛的日程和公告核对。 [GPIX 分派历史](https://etfiq.com/funds/gpix/dividends/) · [GPIQ 分派历史](https://etfiq.com/funds/gpiq/dividends/) · [高盛 2026 年分派日程](https://am.gs.com/public-assets/documents/9e99d7a0-5007-11ef-a02c-11e72fe7a4eb#page=4) · [高盛 2026 年 12 月分派公告](https://am.gs.com/public-assets/documents/e9a1ba06-3d47-4bad-bd74-4a16bd8e1b96?view=true)
- QQQI 和 SPYI 的 2024 年初部分官网历史记录对调了除息日与登记日，表中以发行人 Form 8937 所列除息日为准。SPYI 的 2022 年 12 月分红保留公告精度 0.461475，2023 年 1 月的分红也按发行人文件纳入。 [QQQI 2024 Form 8937](https://neosfunds.com/wp-content/uploads/QQQI-Form-8937-05.31.24.pdf#page=3) · [SPYI 2024 Form 8937](https://neosfunds.com/wp-content/uploads/SPYI-Form-8937-05.31.24.pdf#page=3) · [SPYI 2023 Form 8937](https://neosfunds.com/wp-content/uploads/SPYI-Form-8937-05.31.23.pdf#page=3) · [SPYI 2022 年 12 月分派公告](https://neosfunds.com/wp-content/uploads/SPYI-19a1-Notice-12.22.22-Confidential.pdf#page=1)
