#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import io
import json
import os
import re
import sys
import tempfile
from collections import Counter, defaultdict
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Iterable

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)
import wealthfolio_export as wf_export

TV_HEADERS = ["Symbol", "Side", "Qty", "Fill Price", "Commission", "Closing Time"]
SCHWAB_HEADERS = [
    "Date",
    "Action",
    "Symbol",
    "Description",
    "Quantity",
    "Price",
    "Fees & Comm",
    "Amount",
]
BROKER_DEFAULT = "all"
BROKER_LABELS = {"charles_schwab": "嘉信", "ibkr": "盈透"}
DEFAULT_UNKNOWN_SYMBOL_EXCHANGE = ""
CASH_SYMBOL = "$CASH"
BROKER_DIRS = {
    "charles_schwab": "charles_schwab",
    "ibkr": "ibkr",
    "yinhe": "yinhe",
}
LATEST_FILENAME = "tradingview_full_latest.csv"
COMPACT_LATEST_FILENAME = "tradingview_compact_latest.csv"
LATEST_PATTERN = re.compile(r"^tradingview_full_latest_(\d{4}-\d{2}-\d{2})\.csv$")
COMPACT_LATEST_PATTERN = re.compile(r"^tradingview_compact_latest_(\d{4}-\d{2}-\d{2})\.csv$")
SNAPSHOT_PATTERN = re.compile(r"^tradingview_full_(\d{4}-\d{2}-\d{2})\.csv$")
LEGACY_PATTERN = re.compile(r"^tradingview_.*?(\d{4}-\d{2}-\d{2})\.csv$")
GENERIC_DATE_PATTERN = re.compile(r"(20\d{2}-\d{2}-\d{2}|20\d{6})(?:-\d{6})?")
DIVIDEND_ACTIONS = {"Cash Dividend", "Qualified Dividend", "Non-Qualified Div", "NRA Tax Adj"}
CASH_ACTIONS = {"Deposit", "Withdrawal", "Income", "Taxes and fees", "USD Funding"}
STATE_VERSION = 1
DEFAULT_COMPACT_HOLDING_LIMIT = 10


class ChineseArgumentParser(argparse.ArgumentParser):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("add_help", False)
        super().__init__(*args, **kwargs)
        positionals = getattr(self, "_positionals", None)
        optionals = getattr(self, "_optionals", None)
        if positionals is not None:
            positionals.title = "位置参数"
        if optionals is not None:
            optionals.title = "可选参数"
        self.add_argument("-h", "--help", action="help", help="显示此帮助信息并退出")

    def format_help(self) -> str:
        text = super().format_help()
        text = text.replace("usage:", "用法：", 1)
        text = text.replace("options:", "可选参数：", 1)
        text = text.replace("可选参数:\n", "可选参数：\n", 1)
        return text

    def format_usage(self) -> str:
        return super().format_usage().replace("usage:", "用法：", 1)

    def error(self, message: str) -> None:
        for original, translated in (
            ("unrecognized arguments:", "无法识别的参数："),
            ("expected one argument", "需要提供一个参数值"),
            ("invalid choice:", "无效选项："),
            ("choose from", "可选值"),
            ("argument ", "参数 "),
        ):
            message = message.replace(original, translated)
        self.print_usage(sys.stderr)
        self.exit(2, f"错误：{message}\n")


@dataclass(frozen=True)
class NormalizedTransaction:
    trade_date: date
    action: str
    symbol_raw: str
    description: str
    quantity: str
    price: str
    commission: str
    amount: str
    broker: str
    account: str = ""
    closing_time: str = ""


def parse_args() -> argparse.Namespace:
    parser = ChineseArgumentParser(description="将券商交易流水同步为 TradingView 与 Wealthfolio 可导入的 CSV 文件。")
    parser.add_argument(
        "--broker",
        default=BROKER_DEFAULT,
        choices=["all", *sorted(BROKER_DIRS)],
        help="默认 all 同步嘉信和盈透；指定单家时只刷新该券商，保留账本中的其他券商。",
    )
    parser.add_argument(
        "--template-dir",
        default="data/templates/tradingview",
        help="TradingView 模板目录，默认 data/templates/tradingview。",
    )
    parser.add_argument(
        "--template-name",
        default="tradingview_template.csv",
        help="模板文件名，默认 tradingview_template.csv。",
    )
    parser.add_argument(
        "--symbol-map-name",
        default="symbol_map.json",
        help="symbol 映射配置文件名，默认 symbol_map.json。",
    )
    parser.add_argument(
        "--unknown-symbol-exchange",
        default=DEFAULT_UNKNOWN_SYMBOL_EXCHANGE,
        help="显式允许未知标的统一补充的 TradingView 交易所前缀；默认不猜测，未配置映射时停止同步。",
    )
    parser.add_argument(
        "--transactions-dir",
        default="data/transactions",
        help="交易原始文件根目录，默认 data/transactions。",
    )
    parser.add_argument(
        "--transactions",
        help="指定单个交易文件，须同时指定 --broker；默认读取所选券商目录内全部 CSV。",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="只检查和预览同步结果，所有文件均不写入。"
    )
    parser.add_argument(
        "--verbose", action="store_true", help="显示来源文件、精确金额、报表核对及折算明细。"
    )
    parser.add_argument(
        "--tradingview-dir",
        default="data/tradingview",
        help="TradingView 数据目录，默认 data/tradingview。",
    )
    parser.add_argument(
        "--output-dir",
        help="输出目录，默认与 tradingview-dir 相同。",
    )
    parser.add_argument(
        "--state-dir",
        help="同步账本与锁文件目录，默认 data/state；指定 --output-dir 或自定义 --tradingview-dir 且未指定本项时默认跟随输出目录。",
    )
    parser.add_argument(
        "--wealthfolio-dir",
        help="Wealthfolio 输出目录，默认 data/wealthfolio；指定 --output-dir 且未指定本项时默认输出到其 wealthfolio 子目录。",
    )
    parser.add_argument(
        "--wealthfolio-symbol-map",
        default="data/templates/wealthfolio/symbol_map.json",
        help="Wealthfolio 标的映射配置文件，默认 data/templates/wealthfolio/symbol_map.json。",
    )
    parser.add_argument(
        "--skip-full-maintenance",
        action="store_true",
        help="跳过全量文件自动维护；不传时默认自动维护全量文件。",
    )
    parser.add_argument(
        "--reset-tradingview-baseline",
        action="store_true",
        help="以本次兼容全量重新建立后续增量起点；本次须在 TradingView 替换全部交易历史。",
    )
    parser.add_argument(
        "--compact-holding-limit",
        type=int,
        default=DEFAULT_COMPACT_HOLDING_LIMIT,
        help=(
            "额外生成不超过该证券品种数的 TradingView 兼容文件，默认 10；"
            "已清仓品种净损益按该证券最后交易日汇总为现金，传 0 可禁用。"
        ),
    )
    args = parser.parse_args()
    if args.transactions and args.broker == "all":
        parser.error("使用 --transactions 时必须通过 --broker 指定单家券商。")
    if args.broker == "yinhe":
        parser.error("银河证券解析器尚未实现。")
    if args.compact_holding_limit < 0:
        parser.error("--compact-holding-limit 不能小于 0。")
    if args.reset_tradingview_baseline and (not args.compact_holding_limit or args.skip_full_maintenance):
        parser.error("--reset-tradingview-baseline 需要启用兼容全量维护。")
    return args


def ensure_headers(fieldnames: list[str] | None, expected: list[str], label: str) -> None:
    if fieldnames != expected:
        raise ValueError(f"{label} 表头不匹配：期望 {expected}，实际为 {fieldnames}")


def read_csv_rows(path: Path, expected_headers: list[str], label: str) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        ensure_headers(reader.fieldnames, expected_headers, label)
        return list(reader)


def atomic_write_text(path: Path, text: str, *, encoding: str = "utf-8") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = text.encode(encoding)
    if path.exists() and path.read_bytes() == content:
        return
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".sync-", delete=False) as handle:
            temporary_path = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def write_csv_rows(path: Path, rows: Iterable[dict[str, str]]) -> None:
    handle = io.StringIO(newline="")
    writer = csv.DictWriter(handle, fieldnames=TV_HEADERS)
    writer.writeheader()
    writer.writerows(rows)
    atomic_write_text(path, handle.getvalue(), encoding="utf-8-sig")


def load_symbol_overrides(path: Path) -> dict[str, str]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"symbol_map 文件必须是 JSON 对象：{path}")

    overrides: dict[str, str] = {}
    for raw_symbol, tv_symbol in data.items():
        if not isinstance(raw_symbol, str) or not isinstance(tv_symbol, str):
            raise ValueError(f"symbol_map 的键和值都必须是字符串：{path}")
        clean_raw_symbol = raw_symbol.strip()
        clean_tv_symbol = tv_symbol.strip()
        if clean_tv_symbol != CASH_SYMBOL:
            exchange, separator, ticker = clean_tv_symbol.partition(":")
            if not separator or not exchange.strip() or not ticker.strip():
                raise ValueError(
                    f"symbol_map 的 TradingView 代码必须使用“交易所:代码”格式："
                    f"{clean_raw_symbol}={clean_tv_symbol}"
                )
        overrides[clean_raw_symbol] = clean_tv_symbol
    return overrides


def write_symbol_overrides(path: Path, overrides: dict[str, str]) -> None:
    atomic_write_text(path, json.dumps(dict(sorted(overrides.items())), ensure_ascii=False, indent=2) + "\n")


def clean_number(value: str, *, default: str = "") -> str:
    raw = (value or "").strip()
    if not raw:
        return default
    raw = raw.replace("$", "").replace(",", "")
    if raw.startswith("(") and raw.endswith(")"):
        raw = f"-{raw[1:-1]}"
    return raw


def normalize_number(value: str, *, default: str = "") -> str:
    cleaned = clean_number(value, default=default)
    if cleaned == "":
        return ""
    try:
        dec = Decimal(cleaned)
    except InvalidOperation as exc:
        raise ValueError(f"无效的数值字段：{value!r}") from exc
    if not dec.is_finite():
        raise ValueError(f"无效的数值字段：{value!r}")
    return format(dec.normalize(), "f") if dec != dec.to_integral() else str(dec.quantize(Decimal("1")))


def parse_tv_datetime(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%d %H:%M:%S")


def format_tv_datetime(value: date) -> str:
    return f"{value.isoformat()} 00:00:00"


def parse_schwab_row(row: dict[str, str], broker: str) -> NormalizedTransaction:
    action = row["Action"].strip()
    amount = clean_number(row["Amount"])
    if action in {"MoneyLink Transfer", "Wire Funds", "Funds Received", "Funds Paid"}:
        action = "Deposit" if decimal_value(amount) > 0 else "Withdrawal"
    elif action in {"Bank Interest", "Credit Interest", "Debit Interest", "Service Fee", "Foreign Tax Paid"}:
        action = "Income" if decimal_value(amount) > 0 else "Taxes and fees"
    return NormalizedTransaction(
        trade_date=datetime.strptime(row["Date"], "%m/%d/%Y").date(),
        action=action,
        symbol_raw=row["Symbol"].strip(),
        description=row["Description"].strip(),
        quantity=clean_number(row["Quantity"]),
        price=clean_number(row["Price"]),
        commission=clean_number(row["Fees & Comm"], default="0"),
        amount=amount,
        broker=broker,
    )


def select_candidate_transactions(
    transactions: Iterable[NormalizedTransaction], cutoff: date
) -> list[NormalizedTransaction]:
    return [tx for tx in transactions if tx.trade_date >= cutoff]


def resolve_transactions_path(root: Path, broker: str, supplied: str | None) -> Path:
    broker_dir = root / BROKER_DIRS[broker]
    if supplied:
        supplied_path = Path(supplied)
        candidates = [supplied_path]
        if not supplied_path.is_absolute():
            candidates.append(broker_dir / supplied_path)
        for candidate in candidates:
            if candidate.exists():
                return candidate.resolve()
        raise FileNotFoundError(f"未找到交易流水文件：{supplied}")

    csv_files = sorted((path for path in broker_dir.glob("*.csv")), key=transaction_sort_key, reverse=True)
    if not csv_files:
        raise FileNotFoundError(f"券商目录下未找到 CSV 文件：{broker_dir}")
    return csv_files[0].resolve()


def transaction_sort_key(path: Path) -> tuple[int, str]:
    maybe_date = extract_date_from_name(path.name)
    if maybe_date:
        return (int(maybe_date.strftime("%Y%m%d")), path.name)
    return (0, path.name)


def extract_date_from_name(name: str) -> date | None:
    match = GENERIC_DATE_PATTERN.search(name)
    if not match:
        return None
    raw = match.group(1)
    fmt = "%Y-%m-%d" if "-" in raw else "%Y%m%d"
    return datetime.strptime(raw, fmt).date()


def tv_full_dir(output_dir: Path) -> Path:
    return output_dir / "full"


def tv_increment_dir(output_dir: Path) -> Path:
    return output_dir / "increment"


def resolve_current_full_path(tradingview_dir: Path) -> Path:
    search_dirs = [tv_full_dir(tradingview_dir), tradingview_dir]
    for directory in search_dirs:
        if not directory.exists():
            continue
        fixed_latest = directory / LATEST_FILENAME
        if fixed_latest.exists():
            return fixed_latest.resolve()

        latest_candidates = collect_dated_files(directory, LATEST_PATTERN)
        if latest_candidates:
            return latest_candidates[-1][1].resolve()

        snapshot_candidates = collect_dated_files(directory, SNAPSHOT_PATTERN)
        if snapshot_candidates:
            return snapshot_candidates[-1][1].resolve()

        legacy_candidates = collect_dated_files(directory, LEGACY_PATTERN, exclude_prefixes=("tradingview_increment_",))
        if legacy_candidates:
            return legacy_candidates[-1][1].resolve()

    raise FileNotFoundError(f"无法在 {tradingview_dir} 中找到当前 TradingView 全量文件。")


def collect_dated_files(
    directory: Path,
    pattern: re.Pattern[str],
    *,
    exclude_prefixes: tuple[str, ...] = (),
) -> list[tuple[date, Path]]:
    matches: list[tuple[date, Path]] = []
    for path in directory.glob("*.csv"):
        if any(path.name.startswith(prefix) for prefix in exclude_prefixes):
            continue
        match = pattern.match(path.name)
        if not match:
            continue
        matches.append((datetime.strptime(match.group(1), "%Y-%m-%d").date(), path))
    matches.sort(key=lambda item: (item[0], item[1].name))
    return matches


def build_symbol_map(current_rows: list[dict[str, str]], symbol_overrides: dict[str, str]) -> dict[str, str]:
    symbol_map: dict[str, str] = {}
    for row in current_rows:
        symbol = row["Symbol"]
        bare = symbol.split(":", 1)[-1]
        symbol_map.setdefault(bare, symbol)
    symbol_map.update(symbol_overrides)
    return symbol_map


def infer_tradingview_symbol(raw_symbol: str, default_exchange: str | None) -> str:
    symbol = raw_symbol.strip()
    exchange = (default_exchange or "").strip().upper()
    if not symbol:
        raise ValueError("无法为空标的自动生成 TradingView 映射。")
    if ":" in symbol:
        return symbol
    if not exchange:
        raise ValueError(f"未显式指定标的 {symbol} 的 TradingView 交易所。")
    return f"{exchange}:{symbol}"


def ensure_symbol_map_for_transactions(
    current_rows: list[dict[str, str]],
    symbol_overrides: dict[str, str],
    symbol_map_path: Path,
    transactions: Iterable[NormalizedTransaction],
    *,
    default_exchange: str | None,
    write: bool = True,
) -> tuple[dict[str, str], dict[str, str]]:
    symbol_map = build_symbol_map(current_rows, symbol_overrides)
    transaction_list = list(transactions)
    unknown_symbols = sorted(
        {
            tx.symbol_raw
            for tx in transaction_list
            if tx.action not in CASH_ACTIONS | {"Journal"} and tx.symbol_raw and tx.symbol_raw not in symbol_map
        }
    )
    exchange = (default_exchange or "").strip().upper()
    if unknown_symbols and not exchange:
        symbols = "、".join(unknown_symbols)
        raise ValueError(
            f"发现未配置的 TradingView 标的：{symbols}。请在 {symbol_map_path} 中配置为“交易所:代码”；"
            "确认交易所后也可显式传入 --unknown-symbol-exchange。"
        )

    additions: dict[str, str] = {}
    for tx in transaction_list:
        if tx.action in CASH_ACTIONS | {"Journal"} or not tx.symbol_raw or tx.symbol_raw in symbol_map:
            continue
        tv_symbol = infer_tradingview_symbol(tx.symbol_raw, exchange)
        symbol_map[tx.symbol_raw] = tv_symbol
        additions[tx.symbol_raw] = tv_symbol

    if additions and write:
        write_symbol_overrides(symbol_map_path, {**symbol_overrides, **additions})

    return symbol_map, additions


def tv_row_key(row: dict[str, str]) -> tuple[str, str, str, str, str, str]:
    trade_date = row["Closing Time"].split(" ", 1)[0]
    bare_symbol = row["Symbol"].split(":", 1)[-1]
    return (
        trade_date,
        row["Side"],
        bare_symbol,
        normalize_number(row["Qty"]),
        normalize_number(row["Fill Price"]),
        normalize_number(row["Commission"]),
    )


def convert_transaction(
    tx: NormalizedTransaction,
    symbol_map: dict[str, str],
) -> tuple[dict[str, str] | None, str | None]:
    if tx.action in {"Journal", "Security Transfer"}:
        return None, tx.action.lower()
    if tx.symbol_raw not in symbol_map:
        raise ValueError(f"未知的 TradingView 标的映射：{tx.symbol_raw}。请更新 symbol_map.json。")

    symbol = symbol_map[tx.symbol_raw]
    if tx.action in {"Buy", "Sell"}:
        if not tx.quantity or not tx.price:
            raise ValueError(f"交易记录缺少数量或价格：{tx}")
        return {
            "Symbol": symbol,
            "Side": tx.action,
            "Qty": tx.quantity,
            "Fill Price": tx.price,
            "Commission": tx.commission or "0",
            "Closing Time": format_tv_datetime(tx.trade_date),
        }, None
    if tx.action in DIVIDEND_ACTIONS:
        if not tx.amount:
            raise ValueError(f"分红记录缺少金额：{tx}")
        return {
            "Symbol": symbol,
            "Side": "Dividend",
            "Qty": tx.amount,
            "Fill Price": "",
            "Commission": "",
            "Closing Time": format_tv_datetime(tx.trade_date),
        }, None

    raise ValueError(f"暂不支持的交易动作：{tx.action}")


def previous_month_end(today: date) -> date:
    return today.replace(day=1) - timedelta(days=1)


def sort_tv_rows_desc(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    return sorted(rows, key=lambda row: parse_tv_datetime(row["Closing Time"]), reverse=True)


def decimal_value(value: str, *, default: str = "0") -> Decimal:
    return Decimal(normalize_number(value, default=default))


def cash_row(amount: Decimal, trade_date: date, *, income: bool = False) -> dict[str, str]:
    side = "Deposit" if amount > 0 else "Withdrawal"
    if income:
        side = "Income" if amount > 0 else "Taxes and fees"
    return {
        "Symbol": CASH_SYMBOL,
        "Side": side,
        "Qty": normalize_number(str(abs(amount))),
        "Fill Price": "",
        "Commission": "",
        "Closing Time": format_tv_datetime(trade_date),
    }


def project_transaction(tx: NormalizedTransaction, symbol_map: dict[str, str]) -> list[dict[str, str]]:
    if tx.action in {"Journal", "Security Transfer"}:
        return []
    if tx.action in CASH_ACTIONS:
        amount = decimal_value(tx.amount)
        if tx.action in {"Withdrawal", "Taxes and fees"}:
            amount = -abs(amount)
        if not amount:
            return []
        return [cash_row(amount, tx.trade_date, income=tx.action in {"Income", "Taxes and fees"})]
    if tx.action == "Dividend":
        tx = NormalizedTransaction(**{**asdict(tx), "action": "Cash Dividend"})
    if tx.action in DIVIDEND_ACTIONS and decimal_value(tx.amount) < 0:
        return [cash_row(decimal_value(tx.amount), tx.trade_date, income=True)]

    # TradingView accepts paid commission. Rebates and settlement rounding are cash entries.
    fee = decimal_value(tx.commission)
    paid_fee = max(fee, Decimal(0))
    converted, _ = convert_transaction(
        NormalizedTransaction(**{**asdict(tx), "commission": str(paid_fee)}), symbol_map
    )
    if converted is None:
        return []
    if tx.closing_time:
        converted["Closing Time"] = tx.closing_time
    rows = [converted]
    if tx.action in {"Buy", "Sell"}:
        quantity = decimal_value(tx.quantity)
        price = decimal_value(tx.price)
        if quantity <= 0 or price <= 0:
            raise ValueError(f"成交数量和价格必须大于零：{tx}")
        direction = Decimal(-1) if tx.action == "Buy" else Decimal(1)
        calculated = direction * quantity * price - paid_fee
        settled = decimal_value(tx.amount) if tx.amount else direction * quantity * price - fee
        if not tx.amount and tx.broker == "charles_schwab":
            settled = settled.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        difference = settled - calculated
        if difference:
            rows.append(cash_row(difference, tx.trade_date, income=True))
    return rows


def portfolio_totals(rows: Iterable[dict[str, str]]) -> dict[str, Any]:
    cash = Decimal(0)
    positions: dict[str, Decimal] = defaultdict(Decimal)
    for row in rows:
        quantity = decimal_value(row["Qty"])
        fee = decimal_value(row["Commission"])
        side = row["Side"]
        if side in {"Buy", "Sell"}:
            direction = Decimal(1) if side == "Buy" else Decimal(-1)
            positions[row["Symbol"]] += direction * quantity
            cash -= direction * quantity * decimal_value(row["Fill Price"]) + fee
        elif side in {"Deposit", "Income", "Dividend"}:
            cash += quantity
        elif side in {"Withdrawal", "Taxes and fees"}:
            cash -= quantity
        else:
            raise ValueError(f"暂不支持的 TradingView 方向：{side}")
    return {"cash": cash, "positions": {symbol: qty for symbol, qty in sorted(positions.items()) if qty}}


def serialize_transaction(tx: NormalizedTransaction) -> dict[str, str]:
    return {**asdict(tx), "trade_date": tx.trade_date.isoformat()}


def report_transactions(report: dict[str, Any]) -> list[NormalizedTransaction]:
    return [
        NormalizedTransaction(**{**row, "trade_date": date.fromisoformat(row["trade_date"])})
        for row in report["transactions"]
    ]


def mask_ibkr_account(value: str, mask_char: str = "*") -> str:
    """将盈透账号（如 U12345678）脱敏为前两位+掩码+后两位（U1*****78 或文件名 U1XXXXX78）。"""
    return re.sub(
        r"\b(U\d)(\d{3,})(\d{2})\b",
        lambda m: f"{m.group(1)}{mask_char * len(m.group(2))}{m.group(3)}",
        value,
    )


def ibkr_number(value: str, *, default: str = "0") -> str:
    return normalize_number("" if value.strip() == "-" else value, default=default)


IBKR_COLUMN_NAMES = {
    "日期": "Date", "账户": "Account", "说明": "Description", "交易类型": "Transaction Type",
    "代码": "Symbol", "数量": "Quantity", "价格": "Price", "总额": "Gross Amount",
    "佣金": "Commission", "净额": "Net Amount", "汇率": "Exchange Rate",
    "交易费用": "Transaction Fees", "子类型": "Sub Type", "乘数": "Multiplier",
}
IBKR_REQUIRED_COLUMNS = {
    "Date", "Account", "Description", "Transaction Type", "Symbol", "Quantity", "Price",
    "Price Currency", "Commission", "Net Amount", "Exchange Rate", "Multiplier",
}


def parse_ibkr_transaction(row: dict[str, str]) -> tuple[NormalizedTransaction | None, str]:
    action = row["Transaction Type"].strip()
    symbol = row["Symbol"].strip()
    description = row["Description"].strip()
    trade_date = date.fromisoformat(row["Date"].strip())
    quantity = ibkr_number(row["Quantity"])
    price = ibkr_number(row["Price"])
    fee = -decimal_value(ibkr_number(row["Commission"]))
    amount = ibkr_number(row["Net Amount"])
    normalized_action = action
    if action in {"买", "卖", "Buy", "Sell"}:
        if row["Price Currency"].strip() != "USD":
            raise ValueError(f"盈透证券交易目前只支持美元计价：{trade_date} {symbol}")
        if decimal_value(ibkr_number(row["Multiplier"], default="1")) != 1:
            raise ValueError(f"盈透证券乘数尚不支持：{trade_date} {symbol}")
        normalized_action = {"买": "Buy", "卖": "Sell"}.get(action, action)
        quantity = str(abs(decimal_value(quantity)))
    elif action in {"外汇交易组成部分", "Forex Trade Component"}:
        base, separator, quote = symbol.partition(".")
        if not separator:
            raise ValueError(f"盈透兑汇记录缺少货币对：{symbol}")
        if base == "USD":
            dollars = decimal_value(quantity)
        elif quote == "USD":
            dollars = -decimal_value(quantity) * decimal_value(price)
        else:
            return None, "非美元兑汇"
        # IBKR commissions in this report are already expressed in the USD base currency.
        amount = str(dollars - fee)
        normalized_action = "USD Funding"
        symbol = CASH_SYMBOL
    elif action in {"存款", "取款", "Deposit", "Withdrawal"}:
        if decimal_value(ibkr_number(row["Exchange Rate"])) != 1:
            return None, "原币资金（美元到账时入账）"
        normalized_action = "Deposit" if action in {"存款", "Deposit"} else "Withdrawal"
        symbol = CASH_SYMBOL
    elif action in {"调整", "Adjustment"} and description == "FX Translations P&L":
        return None, "汇率折算损益"
    elif action in {"股息", "分红", "Dividend"}:
        if decimal_value(ibkr_number(row["Exchange Rate"])) != 1:
            raise ValueError(f"盈透非美元分红尚不支持：{trade_date} {symbol}")
        normalized_action = "Cash Dividend"
    elif action in {"利息", "Interest", "Withholding Tax", "预扣税", "外国预扣税", "Fee", "费用"}:
        if decimal_value(ibkr_number(row["Exchange Rate"])) != 1:
            raise ValueError(f"盈透非美元现金收支尚不支持：{trade_date} {action}")
        cash_amount = decimal_value(amount)
        if action == "外国预扣税" and cash_amount < 0:
            normalized_action = "NRA Tax Adj"
            if symbol in {"-", CASH_SYMBOL}:
                symbol = ""
        else:
            normalized_action = "Income" if cash_amount > 0 else "Taxes and fees"
            symbol = CASH_SYMBOL
    else:
        raise ValueError(f"暂不支持的盈透交易动作：{action}（{trade_date} {description}）")
    return NormalizedTransaction(
        trade_date, normalized_action, symbol, description, quantity, price, str(fee), amount,
        "ibkr", mask_ibkr_account(row["Account"].strip()),
    ), ""


def ibkr_period_dates(value: str) -> list[str]:
    iso_dates = re.findall(r"\d{4}-\d{2}-\d{2}", value)
    if len(iso_dates) == 2:
        return [date.fromisoformat(part).isoformat() for part in iso_dates]
    months = ["一月", "二月", "三月", "四月", "五月", "六月", "七月", "八月", "九月", "十月", "十一月", "十二月"]
    month_numbers = {name: index for index, name in enumerate(months, 1)}
    for number in range(1, 13):
        month_date = date(2000, number, 1)
        month_numbers[month_date.strftime("%B")] = number
        month_numbers[month_date.strftime("%b")] = number
    matches = re.findall(r"([^\s,]+)\s+(\d{1,2}),\s*(\d{4})", value)
    if len(matches) != 2 or any(month not in month_numbers for month, _, _ in matches):
        raise ValueError(f"无法解析盈透报表期间：{value}")
    return [date(int(year), month_numbers[month], int(day)).isoformat() for month, day, year in matches]


def infer_ibkr_deposit_currency(
    trade_date: date,
    exchange_rate: Decimal,
    fx_rate_hints: list[tuple[date, str, Decimal, Decimal]],
) -> str:
    if exchange_rate == Decimal(1):
        return "USD"
    same_day: list[tuple[Decimal, str]] = []
    any_day: list[tuple[Decimal, str]] = []
    for hint_date, currency, row_rate, implied_rate in fx_rate_hints:
        diffs = [
            abs(exchange_rate - candidate) / abs(exchange_rate)
            for candidate in (row_rate, implied_rate)
            if candidate > 0
        ]
        if not diffs:
            continue
        rel_diff = min(diffs)
        if hint_date == trade_date and rel_diff <= Decimal("0.02"):
            same_day.append((rel_diff, currency))
        if rel_diff <= Decimal("0.05"):
            any_day.append((rel_diff, currency))
    if same_day:
        return min(same_day, key=lambda item: item[0])[1]
    if any_day:
        return min(any_day, key=lambda item: item[0])[1]
    if Decimal("0.120") <= exchange_rate <= Decimal("0.133"):
        return "HKD"
    if Decimal("0.134") <= exchange_rate <= Decimal("0.165"):
        return "CNH"
    raise ValueError(
        f"无法识别盈透非美元资金币种（日期 {trade_date.isoformat()}，汇率 {exchange_rate}），"
        "请确认报表包含对应外汇兑换记录。"
    )


def extract_ibkr_cash_events(raw_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    fx_rate_hints: list[tuple[date, str, Decimal, Decimal]] = []
    for row in raw_rows:
        action = row["Transaction Type"].strip()
        if action not in {"外汇交易组成部分", "Forex Trade Component"}:
            continue
        symbol = row["Symbol"].strip()
        base, separator, quote = symbol.partition(".")
        if not separator:
            continue
        trade_date = date.fromisoformat(row["Date"].strip())
        price = decimal_value(ibkr_number(row["Price"]))
        row_rate = decimal_value(ibkr_number(row["Exchange Rate"], default="1"))
        if base == "USD" and price > 0:
            fx_rate_hints.append((trade_date, quote, row_rate, Decimal(1) / price))
        elif quote == "USD" and price > 0:
            fx_rate_hints.append((trade_date, base, row_rate, price))

    events: list[dict[str, str]] = []
    for row in raw_rows:
        action = row["Transaction Type"].strip()
        trade_date = date.fromisoformat(row["Date"].strip())
        account = mask_ibkr_account(row["Account"].strip())
        description = row["Description"].strip()
        if action in {"存款", "取款", "Deposit", "Withdrawal"}:
            rate = decimal_value(ibkr_number(row["Exchange Rate"], default="1"))
            usd_net = decimal_value(ibkr_number(row["Net Amount"]))
            currency = infer_ibkr_deposit_currency(trade_date, rate, fx_rate_hints)
            if currency == "USD":
                original_amount = usd_net
            else:
                original_amount = (usd_net / rate).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            events.append({
                "trade_date": trade_date.isoformat(),
                "account": account,
                "event_type": "deposit" if action in {"存款", "Deposit"} else "withdrawal",
                "currency": currency,
                "amount": normalize_number(str(original_amount)),
                "usd_amount": normalize_number(str(usd_net)),
                "exchange_rate": normalize_number(str(rate)),
                "description": description,
            })
        elif action in {"外汇交易组成部分", "Forex Trade Component"}:
            symbol = row["Symbol"].strip()
            base, separator, quote = symbol.partition(".")
            if not separator:
                continue
            quantity = decimal_value(ibkr_number(row["Quantity"]))
            price = decimal_value(ibkr_number(row["Price"]))
            fee_usd = -decimal_value(ibkr_number(row["Commission"]))
            rate = decimal_value(ibkr_number(row["Exchange Rate"], default="1"))
            if base == "USD":
                usd_amount = quantity
                other_currency = quote
                other_amount = -quantity * price
            elif quote == "USD":
                usd_amount = -quantity * price
                other_currency = base
                other_amount = quantity
            else:
                continue
            events.append({
                "trade_date": trade_date.isoformat(),
                "account": account,
                "event_type": "fx",
                "pair": symbol,
                "other_currency": other_currency,
                "other_amount": normalize_number(str(other_amount)),
                "usd_amount": normalize_number(str(usd_amount)),
                "commission_usd": normalize_number(str(fee_usd)),
                "price": normalize_number(str(price)),
                "exchange_rate": normalize_number(str(rate)),
                "description": description,
            })
    return events


def load_broker_report(path: Path, broker: str) -> dict[str, Any]:
    transactions = []
    ibkr_cash_events: list[dict[str, str]] = []
    skipped: Counter[str] = Counter()
    summary: dict[str, str] = {}
    covered_dates = []
    accounts = set()
    if broker == "charles_schwab":
        rows = read_csv_rows(path, SCHWAB_HEADERS, "嘉信交易流水")
        account_match = re.search(r"Individual_(.+?)_Transactions", path.name)
        account = account_match.group(1) if account_match else "schwab"
        for row in rows:
            tx = parse_schwab_row(row, broker)
            transactions.append(NormalizedTransaction(**{**asdict(tx), "account": account}))
            covered_dates.append(tx.trade_date)
        accounts.add(account)
        file_date = extract_date_from_name(path.name)
        if file_date:
            summary["generated_at"] = file_date.isoformat()
        file_timestamp = re.search(r"(20\d{6})-(\d{6})(?:\.|$)", path.name)
        if file_timestamp:
            generated = datetime.strptime("".join(file_timestamp.groups()), "%Y%m%d%H%M%S")
            summary["generated_at"] = generated.isoformat(sep=" ")
    elif broker == "ibkr":
        headers = None
        raw_ibkr_rows: list[dict[str, str]] = []
        with path.open(encoding="utf-8-sig", newline="") as handle:
            for line_number, cells in enumerate(csv.reader(handle), 1):
                if not cells:
                    continue
                if cells[:2] == ["Transaction History", "Header"]:
                    headers = [IBKR_COLUMN_NAMES.get(value, value) for value in cells[2:]]
                    if not IBKR_REQUIRED_COLUMNS.issubset(headers):
                        raise ValueError(f"盈透流水表头缺少字段：{path}:{line_number}")
                elif cells[:2] == ["Transaction History", "Data"]:
                    if headers is None or len(cells[2:]) != len(headers):
                        raise ValueError(f"盈透流水列数或表头异常：{path}:{line_number}")
                    row = dict(zip(headers, cells[2:]))
                    raw_ibkr_rows.append(row)
                    covered_dates.append(date.fromisoformat(row["Date"].strip()))
                    accounts.add(mask_ibkr_account(row["Account"].strip()))
                    tx, reason = parse_ibkr_transaction(row)
                    if tx is not None:
                        transactions.append(tx)
                    else:
                        skipped[reason] += 1
                elif len(cells) >= 4 and cells[1] == "Data":
                    name, value = cells[2:4]
                    summary_key = {
                        "基础货币": "base_currency", "Base Currency": "base_currency",
                        "期初现金": "opening_cash", "Starting Cash": "opening_cash",
                        "期末现金": "closing_cash", "Ending Cash": "closing_cash",
                        "WhenGenerated": "generated_at", "Period": "period",
                    }.get(name)
                    if summary_key:
                        summary[summary_key] = value
        if headers is None:
            raise ValueError(f"未找到盈透 Transaction History 分区：{path}")
        if summary.get("base_currency") != "USD":
            raise ValueError(f"盈透报表基础货币必须为美元 USD：{path}")
        ibkr_cash_events = extract_ibkr_cash_events(raw_ibkr_rows)
    else:
        raise ValueError(f"券商解析器尚未实现：{broker}")
    coverage = [min(covered_dates).isoformat(), max(covered_dates).isoformat()] if covered_dates else []
    if broker == "ibkr" and summary.get("period"):
        coverage = ibkr_period_dates(summary["period"])
        if coverage[0] > coverage[1] or any(not coverage[0] <= day.isoformat() <= coverage[1] for day in covered_dates):
            raise ValueError(f"盈透报表期间与流水日期不一致：{path}")
    source_name = mask_ibkr_account(path.name, mask_char="X") if broker == "ibkr" else path.name
    report: dict[str, Any] = {
        "broker": broker, "source": f"{broker}/{source_name}", "summary": summary,
        "accounts": sorted(accounts),
        "coverage": coverage,
        "skipped": dict(skipped), "transactions": [serialize_transaction(tx) for tx in transactions],
    }
    if broker == "ibkr":
        report["ibkr_cash_events"] = ibkr_cash_events
    return report


def transaction_identity(tx: NormalizedTransaction) -> str:
    fields = asdict(tx)
    # Descriptions and numeric formatting can change between overlapping reports.
    fields.pop("description")
    fields.pop("closing_time")
    fields["trade_date"] = tx.trade_date.isoformat()
    for key in ("quantity", "price", "commission", "amount"):
        fields[key] = normalize_number(fields[key], default="0")
    return json.dumps(fields, sort_keys=True, ensure_ascii=False)


def report_generation(report: dict[str, Any]) -> str:
    return report["summary"].get("generated_at", "").replace(",", "")[:19]


def report_is_newer(other: dict[str, Any], report: dict[str, Any]) -> bool:
    if report_generation(other) != report_generation(report):
        return report_generation(other) > report_generation(report)
    return other["source"] == report["source"] and other.get("revision", 0) > report.get("revision", 0)


def merge_report_transactions(reports: dict[str, Any]) -> list[dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}

    for source, report in sorted(reports.items()):
        occurrences: Counter[str] = Counter()
        for tx in report_transactions(report):
            # A newer export owns its overlapping days, including corrections and removals.
            newer_reports = [
                other for other in reports.values()
                if other["broker"] == tx.broker and tx.account in other["accounts"]
                and other["coverage"] and other["coverage"][0] <= tx.trade_date.isoformat() <= other["coverage"][1]
                and report_is_newer(other, report)
            ]
            if newer_reports:
                continue
            identity = transaction_identity(tx)
            occurrences[identity] += 1
            key = f"{identity}#{occurrences[identity]}"
            if key not in records:
                records[key] = {"transaction": serialize_transaction(tx), "sources": []}
            records[key]["sources"].append(source)
    return [records[key] for key in sorted(records)]


def ibkr_cash_event_identity(event: dict[str, str]) -> str:
    fields = dict(event)
    fields.pop("description", None)
    for key in ("amount", "usd_amount", "exchange_rate", "other_amount", "commission_usd", "price"):
        if key in fields:
            fields[key] = normalize_number(fields[key], default="0")
    return json.dumps(fields, sort_keys=True, ensure_ascii=False)


def merge_ibkr_cash_events(reports: dict[str, Any]) -> list[dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for source, report in sorted(reports.items()):
        if report.get("broker") != "ibkr":
            continue
        events = report.get("ibkr_cash_events")
        if not events:
            continue
        occurrences: Counter[str] = Counter()
        for event in events:
            trade_date = event["trade_date"]
            account = event["account"]
            newer_reports = [
                other for other in reports.values()
                if other["broker"] == "ibkr" and account in other["accounts"]
                and other.get("ibkr_cash_events") is not None
                and other["coverage"] and other["coverage"][0] <= trade_date <= other["coverage"][1]
                and report_is_newer(other, report)
            ]
            if newer_reports:
                continue
            identity = ibkr_cash_event_identity(event)
            occurrences[identity] += 1
            key = f"{identity}#{occurrences[identity]}"
            if key not in records:
                records[key] = {"event": dict(event), "sources": []}
            records[key]["sources"].append(source)
    return [records[key] for key in sorted(records)]


def sync_transfers(state: dict[str, Any], records: list[dict[str, Any]]) -> None:
    existing = list(state.get("transfers", []))
    manual_transfers = [t for t in existing if t.get("source") != "broker_report"]

    per_broker_counts: dict[tuple[str, str, str, str, str], Counter[str]] = defaultdict(Counter)
    for record in records:
        tx = report_transactions({"transactions": [record["transaction"]]})[0]
        if tx.action != "Security Transfer":
            continue
        quantity = decimal_value(tx.quantity)
        if not quantity or not tx.symbol_raw:
            raise ValueError(f"证券转仓记录缺少标的或数量：{tx}")
        if tx.broker == "charles_schwab":
            from_broker = "ibkr" if quantity > 0 else "charles_schwab"
            to_broker = "charles_schwab" if quantity > 0 else "ibkr"
        elif tx.broker == "ibkr":
            from_broker = "charles_schwab" if quantity > 0 else "ibkr"
            to_broker = "ibkr" if quantity > 0 else "charles_schwab"
        else:
            raise ValueError(f"暂不支持券商 {tx.broker} 的证券转仓：{tx}")
        key = (
            tx.trade_date.isoformat(),
            from_broker,
            to_broker,
            tx.symbol_raw,
            normalize_number(str(abs(quantity))),
        )
        per_broker_counts[key][tx.broker] += 1

    report_transfers: list[dict[str, Any]] = []
    for key in sorted(per_broker_counts):
        transfer_date, from_broker, to_broker, symbol_raw, qty_str = key
        count = max(per_broker_counts[key].values())
        for _ in range(count):
            report_transfers.append({
                "from_broker": from_broker,
                "to_broker": to_broker,
                "symbol_raw": symbol_raw,
                "quantity": qty_str,
                "date": transfer_date,
                "source": "broker_report",
                "reason": "券商流水识别的跨券商股票转仓；合并导出中抵消",
            })

    remaining_manual: list[dict[str, Any]] = []
    matched_indices: set[int] = set()
    for manual in manual_transfers:
        matched = False
        for index, rep in enumerate(report_transfers):
            if index in matched_indices:
                continue
            if (
                manual.get("from_broker") == rep["from_broker"]
                and manual.get("to_broker") == rep["to_broker"]
                and manual.get("symbol_raw") == rep["symbol_raw"]
                and normalize_number(str(manual.get("quantity", ""))) == rep["quantity"]
                and (manual.get("date") is None or manual.get("date") == rep["date"])
            ):
                matched_indices.add(index)
                matched = True
                break
        if not matched:
            remaining_manual.append(manual)

    state["transfers"] = sorted(
        remaining_manual + report_transfers,
        key=lambda item: (
            item.get("date") or "",
            item["from_broker"],
            item["to_broker"],
            item["symbol_raw"],
            item["quantity"],
        ),
    )


def legacy_transactions(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    result = []
    for row in rows:
        side = row["Side"]
        quantity = row["Qty"]
        amount = quantity if side in CASH_ACTIONS | {"Dividend"} else ""
        tx = NormalizedTransaction(
            parse_tv_datetime(row["Closing Time"]).date(), side, row["Symbol"].split(":", 1)[-1],
            "旧全量历史", quantity, row["Fill Price"], row["Commission"], amount,
            "charles_schwab", "legacy", row["Closing Time"],
        )
        result.append(serialize_transaction(tx))
    return result


def migrate_seed(state: dict[str, Any], records: list[dict[str, Any]]) -> None:
    transactions = report_transactions({"transactions": [record["transaction"] for record in records]})
    seed = report_transactions({"transactions": state["seed"]})
    if not state["transfers"]:
        # This exact opening pair was confirmed by the owner as the IBKR transfer placeholder.
        buys = [tx for tx in seed if tx.action == "Buy" and tx.symbol_raw == "BOXX"
                and tx.trade_date == date(2026, 2, 3) and decimal_value(tx.quantity) == 26
                and decimal_value(tx.price) == Decimal("115.5")]
        deposits = [tx for tx in seed if tx.action == "Deposit" and tx.trade_date == date(2026, 2, 3)
                    and decimal_value(tx.amount) == Decimal("3037.72")]
        original_quantity = sum(
            (decimal_value(tx.quantity) for tx in transactions if tx.broker == "ibkr"
             and tx.action == "Buy" and tx.symbol_raw == "BOXX"
             and tx.trade_date == date(2026, 2, 3) and decimal_value(tx.price) == Decimal("115.5")),
            Decimal(0),
        )
        if buys and deposits and original_quantity == 26:
            seed.remove(buys[0])
            seed.remove(deposits[0])
            state["transfers"] = [{
                "from_broker": "ibkr", "to_broker": "charles_schwab", "symbol_raw": "BOXX",
                "quantity": "26", "date": None,
                "reason": "用户确认的股票转仓；实际转仓日期未提供，合并导出中抵消",
            }]
    # The broker export is authoritative during its covered dates. Preserve earlier legacy history.
    schwab_dates = [tx.trade_date for tx in transactions if tx.broker == "charles_schwab"]
    if schwab_dates:
        first, last = min(schwab_dates), max(schwab_dates)
        seed = [tx for tx in seed if not first <= tx.trade_date <= last]
    state["seed"] = [serialize_transaction(tx) for tx in seed]


def build_projection(state: dict[str, Any], symbol_map: dict[str, str]) -> list[dict[str, Any]]:
    records = merge_report_transactions(state["reports"])
    records += [{"transaction": tx, "sources": ["legacy"]} for tx in state["seed"]]
    funding: dict[tuple[str, str, date], dict[str, Any]] = {}
    entries = []
    for record in records:
        tx = report_transactions({"transactions": [record["transaction"]]})[0]
        if tx.action == "USD Funding":
            key = (tx.broker, tx.account, tx.trade_date)
            group = funding.setdefault(key, {"amount": Decimal(0), "sources": set()})
            group["amount"] += decimal_value(tx.amount)
            group["sources"].update(record["sources"])
            continue
        for index, row in enumerate(project_transaction(tx, symbol_map)):
            entries.append({
                "broker": tx.broker, "account": tx.account, "sources": record["sources"],
                "reason": "成交结算差额（含返佣与分位舍入）" if index else tx.action,
                "row": row,
            })
    for (broker, account, trade_date), group in sorted(funding.items()):
        if group["amount"]:
            entries.append({
                "broker": broker, "account": account, "sources": sorted(group["sources"]),
                "reason": "兑汇发生日的美元净到账（含美元费用）",
                "row": cash_row(group["amount"], trade_date),
            })
    # Date-only exports contain legitimate identical fills. Stable second offsets keep them importable.
    occupied = set()
    for entry in entries:
        row = entry["row"]
        timestamp = parse_tv_datetime(row["Closing Time"])
        key = row_signature(row)[:-1]
        while (key, timestamp) in occupied:
            timestamp += timedelta(seconds=1)
        if timestamp.date() != parse_tv_datetime(row["Closing Time"]).date():
            raise ValueError("同日相同参数记录过多，无法生成唯一导入时间。")
        occupied.add((key, timestamp))
        row["Closing Time"] = timestamp.strftime("%Y-%m-%d %H:%M:%S")
    return sorted(entries, key=lambda entry: (entry["row"]["Closing Time"], tuple(entry["row"].values())), reverse=True)


def build_compact_projection(
    entries: list[dict[str, Any]], max_symbols: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    totals = portfolio_totals(entry["row"] for entry in entries)
    active_symbols = set(totals["positions"])
    if len(active_symbols) > max_symbols:
        symbols = "、".join(sorted(active_symbols))
        raise ValueError(
            f"当前持仓品种数为 {len(active_symbols)}，超过 TradingView 兼容上限 {max_symbols}：{symbols}"
        )

    compact_entries: list[dict[str, Any]] = []
    omitted: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in entries:
        row = entry["row"]
        symbol = row["Symbol"]
        if symbol == CASH_SYMBOL or symbol in active_symbols:
            compact_entries.append({**entry, "row": dict(row)})
        else:
            omitted[symbol].append(entry)

    omitted_cash = Decimal(0)
    for symbol, symbol_entries in sorted(omitted.items()):
        trade_cash = Decimal(0)
        trade_dates = []
        sources = set()
        for entry in symbol_entries:
            row = entry["row"]
            quantity = decimal_value(row["Qty"])
            fee = decimal_value(row["Commission"])
            if row["Side"] == "Buy":
                trade_cash -= quantity * decimal_value(row["Fill Price"]) + fee
                trade_dates.append(parse_tv_datetime(row["Closing Time"]).date())
            elif row["Side"] == "Sell":
                trade_cash += quantity * decimal_value(row["Fill Price"]) - fee
                trade_dates.append(parse_tv_datetime(row["Closing Time"]).date())
            elif row["Side"] == "Dividend":
                dividend_date = parse_tv_datetime(row["Closing Time"]).date()
                compact_entries.append({
                    "broker": "tradingview_compact",
                    "account": "",
                    "sources": list(entry["sources"]),
                    "reason": "持仓上限兼容：已清仓品种分红折算",
                    "row": cash_row(quantity, dividend_date, income=True),
                })
                omitted_cash += quantity
            else:
                raise ValueError(f"兼容组合无法折算交易方向 {row['Side']}：{symbol}")
            sources.update(entry["sources"])
        if trade_cash:
            compact_entries.append({
                "broker": "tradingview_compact",
                "account": "",
                "sources": sorted(sources),
                "reason": "持仓上限兼容：已清仓品种已实现现金损益折算",
                "row": cash_row(trade_cash, max(trade_dates), income=True),
            })
            omitted_cash += trade_cash

    occupied = set()
    for entry in compact_entries:
        row = entry["row"]
        timestamp = parse_tv_datetime(row["Closing Time"])
        key = row_signature(row)[:-1]
        while (key, timestamp) in occupied:
            timestamp += timedelta(seconds=1)
        if timestamp.date() != parse_tv_datetime(row["Closing Time"]).date():
            raise ValueError("兼容组合同日相同参数记录过多，无法生成唯一导入时间。")
        occupied.add((key, timestamp))
        row["Closing Time"] = timestamp.strftime("%Y-%m-%d %H:%M:%S")

    compact_entries.sort(
        key=lambda entry: (entry["row"]["Closing Time"], tuple(entry["row"].values())),
        reverse=True,
    )
    return compact_entries, {
        "active_symbols": sorted(active_symbols),
        "omitted_symbols": sorted(omitted),
        "omitted_cash": omitted_cash,
    }


def validate_compact_projection(
    full_rows: list[dict[str, str]], compact_rows: list[dict[str, str]], max_symbols: int
) -> None:
    full_totals = portfolio_totals(full_rows)
    compact_totals = portfolio_totals(compact_rows)
    if compact_totals["positions"] != full_totals["positions"]:
        raise ValueError("兼容文件校验失败：持仓数量与完整全量不一致。")
    if compact_totals["cash"] != full_totals["cash"]:
        raise ValueError(
            f"兼容文件校验失败：现金 {compact_totals['cash']} 与完整全量 {full_totals['cash']} 不一致。"
        )

    active_symbols = set(full_totals["positions"])
    compact_symbols = {row["Symbol"] for row in compact_rows if row["Symbol"] != CASH_SYMBOL}
    if compact_symbols != active_symbols:
        raise ValueError("兼容文件校验失败：证券集合与当前持仓不一致。")
    if len(compact_symbols) > max_symbols:
        raise ValueError(f"兼容文件校验失败：证券品种数超过兼容上限 {max_symbols}。")

    full_active = Counter(row_signature(row) for row in full_rows if row["Symbol"] in active_symbols)
    compact_active = Counter(row_signature(row) for row in compact_rows if row["Symbol"] in active_symbols)
    if compact_active != full_active:
        raise ValueError("兼容文件校验失败：当前持仓证券的原始交易与完整全量不一致。")

    full_cash = [row for row in full_rows if row["Symbol"] == CASH_SYMBOL]
    compact_cash = [row for row in compact_rows if row["Symbol"] == CASH_SYMBOL]
    full_funding = Counter(row_signature(row) for row in full_cash if row["Side"] in {"Deposit", "Withdrawal"})
    compact_funding = Counter(row_signature(row) for row in compact_cash if row["Side"] in {"Deposit", "Withdrawal"})
    if compact_funding != full_funding:
        raise ValueError("兼容文件校验失败：出入金日期或金额与完整全量不一致。")
    if row_difference(full_cash, compact_cash):
        raise ValueError("兼容文件校验失败：原始现金收支的日期或金额发生变化。")

    omitted_rows = [row for row in full_rows if row["Symbol"] not in active_symbols | {CASH_SYMBOL}]
    expected_cash = portfolio_totals(omitted_rows)["cash"]
    folded_cash = portfolio_totals(row_difference(compact_cash, full_cash))["cash"]
    if folded_cash != expected_cash:
        raise ValueError("兼容文件校验失败：已清仓证券的现金折算金额不一致。")


@contextmanager
def sync_lock(output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / ".tradingview_sync.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def row_signature(row: dict[str, str]) -> tuple[str, ...]:
    return (
        row["Symbol"], row["Side"],
        normalize_number(row["Qty"], default="0"),
        normalize_number(row["Fill Price"], default="0"),
        normalize_number(row["Commission"], default="0"),
        row["Closing Time"],
    )


def row_difference(rows: list[dict[str, str]], previous: list[dict[str, str]]) -> list[dict[str, str]]:
    counts = Counter(row_signature(row) for row in previous)
    result = []
    for row in rows:
        key = row_signature(row)
        if counts[key]:
            counts[key] -= 1
        else:
            result.append(row)
    return result


def write_increment(path: Path, added_rows: list[dict[str, str]]) -> None:
    previous_rows = read_csv_rows(path, TV_HEADERS, "已有增量文件") if path.exists() else []
    merged = previous_rows + row_difference(added_rows, previous_rows)
    write_csv_rows(path, sort_tv_rows_desc(merged))


def prepare_tradingview_increment(
    baseline: list[dict[str, str]], added: list[dict[str, str]],
    removed: list[dict[str, str]], full_rows: list[dict[str, str]],
    compact_rows: list[dict[str, str]], max_symbols: int, *, reset: bool = False,
) -> dict[str, Any]:
    merged = [dict(row) for row in baseline]
    occupied = {row_signature(row) for row in merged}
    incremental = []
    for original in added:
        row = dict(original)
        timestamp = parse_tv_datetime(row["Closing Time"])
        original_date = timestamp.date()
        while row_signature(row) in occupied:
            timestamp += timedelta(seconds=1)
            if timestamp.date() != original_date:
                raise ValueError("增量同日相同参数记录过多，无法生成唯一导入时间。")
            row["Closing Time"] = timestamp.strftime("%Y-%m-%d %H:%M:%S")
        occupied.add(row_signature(row))
        incremental.append(row)
        merged.append(row)

    symbols = {row["Symbol"] for row in merged if row["Symbol"] != CASH_SYMBOL}
    folded_dates: dict[str, str] = {}
    for row in row_difference(full_rows, baseline + added):
        if row["Side"] in {"Buy", "Sell"}:
            symbol = row["Symbol"]
            folded_dates[symbol] = max(folded_dates.get(symbol, ""), row["Closing Time"][:10])
    folded_backfill = any(
        row["Side"] in {"Buy", "Sell"}
        and row["Closing Time"][:10] <= folded_dates.get(row["Symbol"], "")
        for row in added
    )
    reason = ""
    if reset:
        reason = "已指定重建 TradingView 增量起点"
    elif removed:
        reason = "完整历史存在修正或移除"
    elif not baseline:
        reason = "首次建立 TradingView 导入起点"
    elif folded_backfill:
        reason = "历史补录涉及已折算证券，需要恢复逐笔成本"
    elif len(symbols) > max_symbols:
        reason = f"追加后累计证券为 {len(symbols)} 个，超过上限 {max_symbols}"
    elif portfolio_totals(merged) != portfolio_totals(full_rows):
        reason = "增量起点与当前完整账本的持仓或现金存在差异"
    if reason:
        return {"rows": compact_rows, "added": [], "requires_replace": True, "reason": reason}
    return {"rows": sort_tv_rows_desc(merged), "added": incremental, "requires_replace": False, "reason": ""}


def incremental_path(output_dir: Path, change: dict[str, Any]) -> Path:
    start = min(row["Closing Time"][:10] for row in change["added"])
    end = max(row["Closing Time"][:10] for row in change["added"])
    generation = change.get("generation")
    suffix = f"_tv{generation}" if generation is not None else ""
    return tv_increment_dir(output_dir) / f"tradingview_increment_{start}_{end}{suffix}.csv"


def write_outputs(
    output_dir: Path,
    state: dict[str, Any],
    rows: list[dict[str, str]],
    compact_rows: list[dict[str, str]],
    tradingview_rows: list[dict[str, str]] | None = None,
    *,
    state_dir: Path | None = None,
    wealthfolio_dir: Path | None = None,
    wf_rows_by_broker: dict[str, list[dict[str, str]]] | None = None,
    wf_changes: dict[str, dict[str, Any]] | None = None,
    wf_portfolio_events: dict[str, Any] | None = None,
) -> list[Path]:
    written = []
    effective_state_dir = state_dir or output_dir
    full_dir = tv_full_dir(output_dir)
    # The ledger is committed first. Retrying regenerates any missing or stale CSV from it.
    atomic_write_text(effective_state_dir / "sync_state.json", json.dumps(state, ensure_ascii=False, indent=2) + "\n")
    end_date = max(row["Closing Time"][:10] for row in rows)
    latest_path = full_dir / LATEST_FILENAME
    write_csv_rows(latest_path, rows)
    written.append(latest_path)
    compact_path = None
    if compact_rows:
        compact_path = full_dir / COMPACT_LATEST_FILENAME
        write_csv_rows(compact_path, compact_rows)
        written.append(compact_path)
    change = state["last_tv_change"] if tradingview_rows is not None else state["last_change"]
    if change["added"] and not change["requires_replace"]:
        path = incremental_path(output_dir, change)
        write_increment(path, change["added"])
        written.append(path)
    for path in full_dir.glob("tradingview_full_latest_*.csv"):
        if LATEST_PATTERN.match(path.name) and path != latest_path:
            path.unlink()
    if compact_path is not None:
        for path in full_dir.glob("tradingview_compact_latest_*.csv"):
            if COMPACT_LATEST_PATTERN.match(path.name) and path != compact_path:
                path.unlink()
    month_end = previous_month_end(date.fromisoformat(end_date))
    snapshot_path = full_dir / f"tradingview_full_{month_end.isoformat()}.csv"
    month_rows = [row for row in rows if row["Closing Time"][:10] <= month_end.isoformat()]
    if month_rows and not snapshot_path.exists():
        write_csv_rows(snapshot_path, month_rows)
        written.append(snapshot_path)
    if wealthfolio_dir is not None and wf_rows_by_broker is not None and wf_changes is not None:
        wf_written = wf_export.write_wealthfolio_outputs(
            wealthfolio_dir, wf_rows_by_broker, wf_changes, atomic_write_text
        )
        written.extend(wf_written)
    # Advance the exported baseline only after every derived file is available.
    state["exported_rows"] = rows
    if tradingview_rows is not None:
        state["tv_exported_rows"] = tradingview_rows
    if wf_rows_by_broker is not None:
        if not wf_portfolio_events or wf_portfolio_events["rows_fingerprint"] != wf_export.fingerprint(wf_rows_by_broker):
            raise ValueError("Wealthfolio 回放元数据与导出记录不一致。")
        state["wealthfolio_exported_rows"] = wf_rows_by_broker
        state["wealthfolio_portfolio_events"] = wf_portfolio_events
    atomic_write_text(effective_state_dir / "sync_state.json", json.dumps(state, ensure_ascii=False, indent=2) + "\n")
    return written


def collect_broker_totals(state: dict[str, Any], symbol_map: dict[str, str]) -> dict[str, Any]:
    by_broker = {}
    for broker in BROKER_LABELS:
        totals = portfolio_totals(entry["row"] for entry in state["projection"] if entry["broker"] == broker)
        for transfer in state["transfers"]:
            symbol = symbol_map[transfer["symbol_raw"]]
            quantity = decimal_value(transfer["quantity"])
            if broker == transfer["from_broker"]:
                totals["positions"][symbol] = totals["positions"].get(symbol, Decimal(0)) - quantity
            if broker == transfer["to_broker"]:
                totals["positions"][symbol] = totals["positions"].get(symbol, Decimal(0)) + quantity
        totals["positions"] = {symbol: qty for symbol, qty in totals["positions"].items() if qty}
        by_broker[broker] = totals
    return by_broker


def latest_trade_prices(rows: list[dict[str, str]]) -> dict[str, Decimal]:
    prices: dict[str, Decimal] = {}
    for row in sort_tv_rows_desc(rows):
        if row["Side"] in {"Buy", "Sell"}:
            price = decimal_value(row["Fill Price"])
            if price > 0:
                prices.setdefault(row["Symbol"], price)
    return prices


def estimate_holding_weights(
    positions: dict[str, Decimal], prices: dict[str, Decimal]
) -> list[tuple[str, Decimal, Decimal | None]]:
    amounts = {symbol: quantity * prices.get(symbol, Decimal(0)) for symbol, quantity in positions.items() if quantity}
    total = sum(amounts.values(), Decimal(0))
    can_estimate = total > 0 and all(prices.get(symbol, Decimal(0)) > 0 for symbol in amounts)
    symbols = sorted(amounts, key=lambda symbol: (prices.get(symbol, Decimal(0)) <= 0, amounts[symbol], symbol))
    return [
        (symbol, positions[symbol], amounts[symbol] / total if can_estimate else None)
        for symbol in symbols
    ]


def print_account_holdings(by_broker: dict[str, Any], prices: dict[str, Decimal]) -> None:
    for broker, label in BROKER_LABELS.items():
        totals = by_broker[broker]
        print(f"\n{label} | 现金 ${totals['cash']:.2f}")
        holdings = estimate_holding_weights(totals["positions"], prices)
        if not holdings:
            print("暂无持仓")
            continue
        table = []
        for symbol, quantity, weight in holdings:
            percentage = "—"
            if weight is not None:
                percentage = f"{(weight * 100).quantize(Decimal('1'), rounding=ROUND_HALF_UP)}%"
            table.append((symbol.split(":", 1)[-1], normalize_number(str(quantity)), percentage))
        symbol_width = max(4, max(len(symbol) for symbol, _, _ in table))
        quantity_width = max(4, max(len(quantity) for _, quantity, _ in table))
        weight_width = max(8, max(len(weight) for _, _, weight in table))
        # The Chinese column labels occupy two terminal columns per character.
        header = [
            "标的" + " " * (symbol_width - 4),
            " " * (quantity_width - 4) + "数量",
            " " * (weight_width - 8) + "估算占比",
        ]
        print("  ".join(header))
        for symbol, quantity, percentage in table:
            print(f"{symbol:<{symbol_width}}  {quantity:>{quantity_width}}  {percentage:>{weight_width}}")


def display_path(path: Path) -> str:
    root = Path.cwd()
    return str(path.relative_to(root)) if path.is_relative_to(root) else str(path)


def resolve_wealthfolio_dir(args: argparse.Namespace, output_dir: Path) -> Path:
    if args.wealthfolio_dir:
        return (Path.cwd() / args.wealthfolio_dir).resolve()
    if args.output_dir:
        return (output_dir / "wealthfolio").resolve()
    return (Path.cwd() / "data/wealthfolio").resolve()


def resolve_state_dir(args: argparse.Namespace, output_dir: Path) -> Path:
    if args.state_dir:
        return (Path.cwd() / args.state_dir).resolve()
    if args.output_dir or args.tradingview_dir != "data/tradingview":
        return output_dir
    return (Path.cwd() / "data/state").resolve()


def print_verbose_details(
    state: dict[str, Any], by_broker: dict[str, Any], loaded_paths: list[Path],
    additions: dict[str, str], compact_summary: dict[str, Any] | None,
    written_files: list[Path],
    wf_rows_by_broker: dict[str, list[dict[str, str]]] | None = None,
    wf_replayed: dict[str, dict[str, Any]] | None = None,
) -> None:
    print("\n详细信息")
    for path in loaded_paths:
        print(f"- 交易流水：{path}")
    print(f"- 全量记录数：{len(state['projection'])}")
    for broker, label in BROKER_LABELS.items():
        print(f"- {label}现金精确值：{by_broker[broker]['cash']}")
    combined = portfolio_totals(entry["row"] for entry in state["projection"])
    print(f"- 合并现金精确值：{combined['cash']}")
    for source, report in sorted(state["reports"].items()):
        if report["broker"] == "ibkr" and "closing_cash" in report["summary"]:
            actual = by_broker["ibkr"]["cash"]
            reported = decimal_value(report["summary"]["closing_cash"])
            print(f"- 盈透报表核对 {source}：期末现金 {reported}，当前账本与其差额 {actual - reported}")
    if wf_rows_by_broker is not None and wf_replayed is not None:
        for broker, label in BROKER_LABELS.items():
            cash_parts = ", ".join(
                f"{ccy} {amt}" for ccy, amt in sorted(wf_replayed[broker]["cash_by_currency"].items())
            )
            print(f"- Wealthfolio {label}：记录数 {len(wf_rows_by_broker[broker])}，分币种现金 {cash_parts}")
        print("- Wealthfolio 校验：各券商持仓、美元现金及盈透多币种现金一致。")
    if compact_summary is not None:
        omitted_symbols = "、".join(compact_summary["omitted_symbols"]) or "无"
        print(f"- 兼容文件已清仓折算品种：{omitted_symbols}")
        print(f"- 兼容文件折算现金：{compact_summary['omitted_cash']} 美元")
        print("- 兼容校验：持仓、现金、原始交易、出入金及折算金额一致。")
        print("- 精度口径：已清仓损益按该证券最后交易日汇总，历史曲线及时间加权收益率采用简化估值。")
        print("- 现金分类：Taxes and fees 包含已清仓证券的折算亏损。")
    print("- 估算占比：数量 × 最近成交价，占该账户全部证券估算金额的比例。")
    if additions:
        print(f"- 自动补充的 Symbol 映射：{additions}")
    for path in written_files:
        print(f"- 输出文件：{path}")


def project_wealthfolio_state(
    state: dict[str, Any], records: list[dict[str, Any]], wf_overrides: dict[str, str],
) -> tuple[dict[str, list[dict[str, str]]], dict[str, Any], list[dict[str, Any]]]:
    """Project saved sources identically during sync and read-only legacy replay."""
    ibkr_cash_events = merge_ibkr_cash_events(state["reports"])
    ibkr_multiccy_coverages = [
        report["coverage"]
        for report in state["reports"].values()
        if report.get("broker") == "ibkr" and report.get("ibkr_cash_events") is not None and report.get("coverage")
    ]
    wf_rows_by_broker, wf_meta = wf_export.build_wealthfolio_projections(
        records,
        state["seed"],
        state["transfers"],
        ibkr_cash_events,
        wf_overrides,
        ibkr_multiccy_coverages=ibkr_multiccy_coverages,
    )
    return wf_rows_by_broker, wf_meta, ibkr_cash_events


def run_sync(args: argparse.Namespace, output_dir: Path, state_dir: Path | None = None) -> int:
    root = Path.cwd()
    effective_state_dir = state_dir or resolve_state_dir(args, output_dir)
    template_dir = (root / args.template_dir).resolve()
    tradingview_dir = (root / args.tradingview_dir).resolve()
    transactions_dir = (root / args.transactions_dir).resolve()
    wealthfolio_dir = resolve_wealthfolio_dir(args, output_dir)
    template_path = template_dir / args.template_name
    symbol_map_path = template_dir / args.symbol_map_name
    wf_symbol_map_path = (root / args.wealthfolio_symbol_map).resolve()
    read_csv_rows(template_path, TV_HEADERS, "TradingView 模板")
    overrides = load_symbol_overrides(symbol_map_path)
    wf_overrides = wf_export.load_wealthfolio_symbol_overrides(wf_symbol_map_path)
    state_path = effective_state_dir / "sync_state.json"
    if not state_path.exists():
        fallbacks: list[Path] = []
        if args.tradingview_dir == "data/tradingview":
            fallbacks.append((root / "data/state/sync_state.json").resolve())
        fallbacks.append(tradingview_dir / "sync_state.json")
        for candidate in fallbacks:
            if candidate != state_path and candidate.exists():
                state_path = candidate
                break
    state_exists = state_path.exists()
    if state_exists:
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("version") != STATE_VERSION:
            raise ValueError(f"不支持的同步账本版本：{state_path}")
        previous_rows = state.get("exported_rows", [entry["row"] for entry in state["projection"]])
    else:
        try:
            current_path = resolve_current_full_path(tradingview_dir)
            previous_rows = read_csv_rows(current_path, TV_HEADERS, "当前全量文件")
        except FileNotFoundError:
            previous_rows = []
        state = {
            "version": STATE_VERSION, "seed": legacy_transactions(previous_rows), "reports": {},
            "transfers": [], "projection": [], "last_change": {"added": [], "requires_replace": False},
            "exported_rows": previous_rows,
        }
    brokers = ["charles_schwab", "ibkr"] if args.broker == "all" else [args.broker]
    loaded_paths = []
    for broker in brokers:
        if args.transactions:
            paths = [resolve_transactions_path(transactions_dir, broker, args.transactions)]
        else:
            paths = sorted((transactions_dir / BROKER_DIRS[broker]).glob("*.csv"))
        if not paths:
            raise FileNotFoundError(f"券商目录下未找到 CSV 文件：{transactions_dir / BROKER_DIRS[broker]}")
        for path in paths:
            report = load_broker_report(path, broker)
            previous_report = state["reports"].get(report["source"])
            if previous_report:
                report["revision"] = previous_report.get("revision", 0)
                if report != previous_report:
                    # Rolling exports reuse filenames. Keep older coverage available to the ledger.
                    fingerprint = hashlib.sha256(json.dumps(previous_report, sort_keys=True).encode()).hexdigest()[:16]
                    state["reports"].setdefault(f"{report['source']}@{fingerprint}", previous_report)
                    report["revision"] += 1
            else:
                report["revision"] = 0
            state["reports"][report["source"]] = report
            loaded_paths.append(path)
    records = merge_report_transactions(state["reports"])
    migrate_seed(state, records)
    sync_transfers(state, records)
    all_transactions = report_transactions({"transactions": state["seed"] + [r["transaction"] for r in records]})
    symbol_map, additions = ensure_symbol_map_for_transactions(
        previous_rows, overrides, symbol_map_path, all_transactions,
        default_exchange=args.unknown_symbol_exchange, write=False,
    )
    state["projection"] = build_projection(state, symbol_map)
    rows = [entry["row"] for entry in state["projection"]]
    if not rows:
        raise ValueError("没有可导出的美元交易或现金记录。")
    by_broker = collect_broker_totals(state, symbol_map)
    wf_rows_by_broker, wf_meta, ibkr_cash_events = project_wealthfolio_state(state, records, wf_overrides)
    wf_replayed = wf_export.validate_wealthfolio_projections(
        wf_rows_by_broker,
        by_broker,
        ibkr_cash_events,
        wf_overrides,
    )
    wf_changes = wf_export.plan_wealthfolio_changes(
        wf_rows_by_broker,
        state.get("wealthfolio_exported_rows"),
    )
    if (
        any(change["added"] or change["removed"] or change["requires_replace"] for change in wf_changes.values())
        or "wealthfolio_last_change" not in state
    ):
        state["wealthfolio_last_change"] = wf_changes
    compact_rows = []
    compact_summary = None
    if args.compact_holding_limit:
        compact_entries, compact_summary = build_compact_projection(
            state["projection"], args.compact_holding_limit
        )
        compact_rows = [entry["row"] for entry in compact_entries]
        validate_compact_projection(rows, compact_rows, args.compact_holding_limit)
    added = row_difference(rows, previous_rows)
    removed = row_difference(previous_rows, rows)
    if added or removed:
        state["last_change"] = {"added": added, "requires_replace": bool(removed)}
    tv_change = None
    if compact_summary is not None:
        baseline = state.get("tv_exported_rows")
        if baseline is None:
            old_entries = [
                {"row": row, "sources": [], "broker": "legacy", "account": "", "reason": "旧导出起点"}
                for row in previous_rows
            ]
            old_positions = portfolio_totals(previous_rows)["positions"]
            baseline = []
            if len(old_positions) <= args.compact_holding_limit:
                old_compact, _ = build_compact_projection(old_entries, args.compact_holding_limit)
                baseline = [entry["row"] for entry in old_compact]
            state["tv_exported_rows"] = baseline
            state["tv_export_generation"] = 1
        tv_change = prepare_tradingview_increment(
            baseline, added, removed, rows, compact_rows, args.compact_holding_limit,
            reset=args.reset_tradingview_baseline,
        )
        generation = state.get("tv_export_generation", 1)
        if tv_change["requires_replace"]:
            generation += 1
        if added or removed or tv_change["requires_replace"] or "last_tv_change" not in state:
            state["last_tv_change"] = {
                "added": tv_change["added"], "requires_replace": tv_change["requires_replace"],
                "reason": tv_change["reason"], "generation": generation,
            }
        state["tv_export_generation"] = generation
    written_files = []
    if not args.dry_run:
        if additions:
            write_symbol_overrides(symbol_map_path, {**overrides, **additions})
        if args.skip_full_maintenance:
            incremental_change = state["last_tv_change"] if tv_change is not None else state["last_change"]
            if incremental_change["added"] and not incremental_change["requires_replace"]:
                path = incremental_path(output_dir, incremental_change)
                write_increment(path, incremental_change["added"])
                written_files.append(path)
            written_files.extend(
                wf_export.write_wealthfolio_outputs(
                    wealthfolio_dir,
                    wf_rows_by_broker,
                    wf_changes,
                    atomic_write_text,
                    skip_full_maintenance=True,
                )
            )
        else:
            tradingview_rows = tv_change["rows"] if tv_change is not None else None
            written_files = write_outputs(
                output_dir,
                state,
                rows,
                compact_rows,
                tradingview_rows,
                state_dir=effective_state_dir,
                wealthfolio_dir=wealthfolio_dir,
                wf_rows_by_broker=wf_rows_by_broker,
                wf_changes=wf_changes,
                wf_portfolio_events=wf_meta["portfolio_events"],
            )
    status = "检查完成" if args.dry_run else "同步完成"
    change_label = "预计新增" if args.dry_run else "新增"
    headline = f"{status} · {change_label} {len(added)} 条"
    if removed:
        headline += f" · 历史修正 {len(removed)} 条"
    print(headline)
    print_account_holdings(by_broker, latest_trade_prices(rows))
    combined = portfolio_totals(rows)
    print()
    if tv_change is not None:
        tv_symbols = {row["Symbol"] for row in tv_change["rows"] if row["Symbol"] != CASH_SYMBOL}
        print(f"TV 累计品种 {len(tv_symbols)}/{args.compact_holding_limit} · 合并现金 ${combined['cash']:.2f}")
    else:
        print(f"合并现金 ${combined['cash']:.2f}")
    print(f"输出目录  {display_path(output_dir).rstrip('/')}/")
    print(f"Wealthfolio 目录  {display_path(wealthfolio_dir).rstrip('/')}/")

    import_change = tv_change if tv_change is not None else {
        "added": added, "requires_replace": bool(removed), "reason": "完整历史存在修正或移除",
    }
    if import_change["requires_replace"]:
        name = "兼容全量" if tv_change is not None else "完整全量"
        print(f"\n需要{name}替换 · {import_change['reason']}")
        if args.skip_full_maintenance:
            print(f"请常规同步生成{name}后，勾选“替换全部交易历史”导入。")
        else:
            filename = COMPACT_LATEST_FILENAME if tv_change is not None else LATEST_FILENAME
            action = f"预计生成{name}" if args.dry_run else f"上传{name}"
            print(f"{action}，勾选“替换全部交易历史”")
            print(display_path(tv_full_dir(output_dir) / filename))
    elif import_change["added"]:
        change = state["last_tv_change"] if tv_change is not None else state["last_change"]
        action = "预计生成增量文件" if args.dry_run else "上传增量文件"
        print(f"\n{action}，保留现有交易历史合并导入")
        print(display_path(incremental_path(output_dir, change)))

    wf_hints: list[str] = []
    for broker, label in BROKER_LABELS.items():
        broker_rows = wf_rows_by_broker[broker]
        if not broker_rows:
            continue
        change = wf_changes[broker]
        if change["requires_replace"]:
            if args.skip_full_maintenance:
                wf_hints.append(f"- {label}：{change['reason']}，请常规同步生成全量文件后导入")
            else:
                latest_path = wf_export.wf_full_latest_path(wealthfolio_dir, broker, broker_rows)
                assert latest_path is not None
                verb = "预计生成全量" if args.dry_run else "导入全量"
                wf_hints.append(f"- {label}（{change['reason']}）：{verb} {display_path(latest_path)}")
        elif change["added"]:
            inc_path = wf_export.wf_increment_path(wealthfolio_dir, broker, change["added"])
            verb = "预计生成增量" if args.dry_run else "导入增量"
            wf_hints.append(f"- {label}（新增 {len(change['added'])} 条）：{verb} {display_path(inc_path)}")
    if wf_hints:
        print("\nWealthfolio 导入提示")
        for line in wf_hints:
            print(line)

    if args.verbose:
        print_verbose_details(
            state,
            by_broker,
            loaded_paths,
            additions,
            compact_summary,
            written_files,
            wf_rows_by_broker=wf_rows_by_broker,
            wf_replayed=wf_replayed,
        )
    return 0


def main() -> int:
    args = parse_args()
    output_dir = (Path.cwd() / (args.output_dir or args.tradingview_dir)).resolve()
    state_dir = resolve_state_dir(args, output_dir)
    with nullcontext() if args.dry_run else sync_lock(state_dir):
        return run_sync(args, output_dir, state_dir)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # pragma: no cover
        print(f"错误：{exc}", file=sys.stderr)
        raise SystemExit(1)
