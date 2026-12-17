#!/usr/bin/env python3

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from collections import Counter, defaultdict, deque
from datetime import date, datetime, timedelta
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Callable, Iterable

WF_HEADERS = [
    "date",
    "symbol",
    "instrumentType",
    "quantity",
    "activityType",
    "unitPrice",
    "currency",
    "fee",
    "tax",
    "amount",
    "fxRate",
    "subtype",
    "comment",
]
DEFAULT_WF_SYMBOL_OVERRIDES = {"BRKB": "BRK-B"}
WF_FULL_LATEST_PATTERN = re.compile(r"^wealthfolio_([a-z0-9_]+)_full_latest_(\d{4}-\d{2}-\d{2})\.csv$")
BROKER_LABELS = {"charles_schwab": "嘉信", "ibkr": "盈透"}
DIVIDEND_ACTIONS = {"Cash Dividend", "Qualified Dividend", "Non-Qualified Div", "NRA Tax Adj", "Dividend"}
RATE_QUANT = Decimal("0.00000001")


def _clean_number(value: str, *, default: str = "") -> str:
    raw = (value or "").strip()
    if not raw:
        return default
    raw = raw.replace("$", "").replace(",", "")
    if raw.startswith("(") and raw.endswith(")"):
        raw = f"-{raw[1:-1]}"
    return raw


def normalize_number(value: str, *, default: str = "") -> str:
    cleaned = _clean_number(value, default=default)
    if cleaned == "":
        return ""
    try:
        dec = Decimal(cleaned)
    except InvalidOperation as exc:
        raise ValueError(f"无效的数值字段：{value!r}") from exc
    if not dec.is_finite():
        raise ValueError(f"无效的数值字段：{value!r}")
    if dec == 0:
        return "0"
    return format(dec.normalize(), "f") if dec != dec.to_integral() else str(dec.quantize(Decimal("1")))


def decimal_value(value: str, *, default: str = "0") -> Decimal:
    return Decimal(normalize_number(value, default=default))


def load_wealthfolio_symbol_overrides(path: Path | None) -> dict[str, str]:
    overrides = dict(DEFAULT_WF_SYMBOL_OVERRIDES)
    if path is None or not path.exists():
        return overrides
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Wealthfolio symbol_map 文件必须是 JSON 对象：{path}")
    for raw_symbol, target_symbol in data.items():
        if not isinstance(raw_symbol, str) or not isinstance(target_symbol, str):
            raise ValueError(f"Wealthfolio symbol_map 的键和值都必须是字符串：{path}")
        clean_raw = raw_symbol.strip()
        clean_target = target_symbol.strip()
        if not clean_raw or not clean_target:
            raise ValueError(f"Wealthfolio symbol_map 包含空映射：{raw_symbol!r}={target_symbol!r}")
        overrides[clean_raw] = clean_target
    return overrides


def resolve_wf_symbol(raw_symbol: str, symbol_overrides: dict[str, str]) -> str:
    bare = raw_symbol.strip().split(":", 1)[-1]
    return symbol_overrides.get(bare, bare)


def parse_wf_datetime(value: str) -> datetime:
    if "T" in value:
        return datetime.strptime(value, "%Y-%m-%dT%H:%M:%S")
    if " " in value:
        return datetime.strptime(value, "%Y-%m-%d %H:%M:%S")
    return datetime.strptime(value, "%Y-%m-%d")


def format_wf_datetime(value: date) -> str:
    return f"{value.isoformat()}T00:00:00"


def wf_row(
    *,
    trade_date: date | str,
    activity_type: str,
    currency: str,
    amount: str,
    symbol: str = "",
    instrument_type: str = "",
    quantity: str = "",
    unit_price: str = "",
    fee: str = "0",
    tax: str = "0",
    fx_rate: str = "",
    subtype: str = "",
    comment: str = "",
) -> dict[str, str]:
    dt_str = trade_date if isinstance(trade_date, str) and "T" in trade_date else format_wf_datetime(
        date.fromisoformat(trade_date) if isinstance(trade_date, str) else trade_date
    )
    return {
        "date": dt_str,
        "symbol": symbol,
        "instrumentType": instrument_type,
        "quantity": normalize_number(quantity) if quantity != "" else "",
        "activityType": activity_type,
        "unitPrice": normalize_number(unit_price) if unit_price != "" else "",
        "currency": currency,
        "fee": normalize_number(fee, default="0") if fee != "" else "0",
        "tax": normalize_number(tax, default="0") if tax != "" else "0",
        "amount": normalize_number(amount, default="0"),
        "fxRate": normalize_number(fx_rate) if fx_rate != "" else "",
        "subtype": subtype,
        "comment": comment,
    }


def wf_row_signature(row: dict[str, str]) -> tuple[str, ...]:
    return (
        row["date"],
        row["symbol"],
        row["instrumentType"],
        normalize_number(row["quantity"], default="0"),
        row["activityType"],
        normalize_number(row["unitPrice"], default="0"),
        row["currency"],
        normalize_number(row["fee"], default="0"),
        normalize_number(row["tax"], default="0"),
        normalize_number(row["amount"], default="0"),
        normalize_number(row["fxRate"], default="0"),
        row["subtype"],
    )


def wf_row_key_without_time(row: dict[str, str]) -> tuple[str, ...]:
    return (row["date"][:10],) + wf_row_signature(row)[1:]


def wf_row_difference(rows: list[dict[str, str]], previous: list[dict[str, str]]) -> list[dict[str, str]]:
    counts = Counter(wf_row_signature(row) for row in previous)
    result: list[dict[str, str]] = []
    for row in rows:
        key = wf_row_signature(row)
        if counts[key]:
            counts[key] -= 1
        else:
            result.append(row)
    return result


def sort_wf_rows_desc(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    return sorted(rows, key=lambda row: (row["date"], wf_row_signature(row), row["comment"]), reverse=True)


def _trade_buy_cost_for_wf(tx: dict[str, Any]) -> Decimal:
    quantity = decimal_value(tx["quantity"])
    price = decimal_value(tx["price"])
    fee = decimal_value(tx["commission"])
    paid_fee = max(fee, Decimal(0))
    if fee < 0:
        return quantity * price
    if tx.get("amount"):
        return abs(decimal_value(tx["amount"]))
    gross = quantity * price + paid_fee
    if tx.get("broker") == "charles_schwab":
        return gross.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return gross


def resolve_transfers_with_fifo_cost(
    transactions: list[dict[str, Any]],
    transfers: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if not transfers:
        return []

    # Determine effective date for any legacy transfer lacking an explicit date.
    resolved_inputs: list[tuple[date, int, dict[str, Any]]] = []
    for index, transfer in enumerate(transfers):
        raw_date = transfer.get("date")
        if raw_date:
            eff_date = date.fromisoformat(raw_date)
        else:
            from_broker = transfer["from_broker"]
            symbol = transfer["symbol_raw"]
            source_buys = [
                date.fromisoformat(tx["trade_date"])
                for tx in transactions
                if tx["broker"] == from_broker and tx["action"] == "Buy" and tx["symbol_raw"] == symbol
            ]
            if source_buys:
                eff_date = max(source_buys)
            else:
                all_dates = [date.fromisoformat(tx["trade_date"]) for tx in transactions]
                eff_date = min(all_dates) if all_dates else date.today()
        resolved_inputs.append((eff_date, index, transfer))

    # Build chronological timeline: Buy (0) -> Transfer (1) -> Sell (2) on the same date.
    timeline: list[tuple[date, int, int, str, Any]] = []
    for idx, tx in enumerate(transactions):
        action = tx["action"]
        if action == "Buy":
            timeline.append((date.fromisoformat(tx["trade_date"]), 0, idx, "buy", tx))
        elif action == "Sell":
            timeline.append((date.fromisoformat(tx["trade_date"]), 2, idx, "sell", tx))
    for eff_date, idx, transfer in resolved_inputs:
        timeline.append((eff_date, 1, idx, "transfer", transfer))

    timeline.sort(key=lambda item: (item[0], item[1], item[2]))

    lots: dict[tuple[str, str], deque[list[Decimal]]] = defaultdict(deque)
    results_by_index: dict[int, dict[str, Any]] = {}

    for event_date, _, idx, kind, payload in timeline:
        if kind == "buy":
            qty = decimal_value(payload["quantity"])
            cost = _trade_buy_cost_for_wf(payload)
            unit_cost = cost / qty if qty > 0 else Decimal(0)
            lots[(payload["broker"], payload["symbol_raw"])].append([qty, unit_cost])
        elif kind == "sell":
            remaining = decimal_value(payload["quantity"])
            queue = lots[(payload["broker"], payload["symbol_raw"])]
            while remaining > 0 and queue:
                lot_qty, _ = queue[0]
                take = min(remaining, lot_qty)
                remaining -= take
                if take == lot_qty:
                    queue.popleft()
                else:
                    queue[0][0] -= take
        elif kind == "transfer":
            from_broker = payload["from_broker"]
            to_broker = payload["to_broker"]
            symbol = payload["symbol_raw"]
            transfer_qty = decimal_value(payload["quantity"])
            remaining = transfer_qty
            total_cost = Decimal(0)
            moved_lots: list[list[Decimal]] = []
            queue = lots[(from_broker, symbol)]
            while remaining > 0 and queue:
                lot_qty, lot_unit_cost = queue[0]
                take = min(remaining, lot_qty)
                remaining -= take
                total_cost += take * lot_unit_cost
                moved_lots.append([take, lot_unit_cost])
                if take == lot_qty:
                    queue.popleft()
                else:
                    queue[0][0] -= take
            for moved in moved_lots:
                lots[(to_broker, symbol)].append(moved)
            avg_unit = (total_cost / transfer_qty).quantize(RATE_QUANT, rounding=ROUND_HALF_UP) if transfer_qty > 0 else Decimal(0)
            total_norm = total_cost.quantize(RATE_QUANT, rounding=ROUND_HALF_UP)
            results_by_index[idx] = {
                **payload,
                "effective_date": event_date.isoformat(),
                "transfer_lots": [
                    {"quantity": normalize_number(str(qty)), "unitCost": normalize_number(str(cost))}
                    for qty, cost in moved_lots
                ],
                "unit_cost": normalize_number(str(avg_unit)),
                "total_cost": normalize_number(str(total_norm)),
            }

    return [results_by_index[idx] for idx in sorted(results_by_index)]


def _project_trade_or_cash_tx(
    tx: dict[str, Any],
    symbol_overrides: dict[str, str],
) -> list[dict[str, str]]:
    action = tx["action"]
    if action in {"Journal", "Security Transfer"}:
        return []

    trade_date = date.fromisoformat(tx["trade_date"])
    description = (tx.get("description") or "").strip()
    broker = tx["broker"]

    if action in {"Buy", "Sell"}:
        quantity = decimal_value(tx["quantity"])
        price = decimal_value(tx["price"])
        if quantity <= 0 or price <= 0:
            raise ValueError(f"Wealthfolio 导出失败，成交数量和价格必须大于零：{tx}")
        fee = decimal_value(tx["commission"])
        paid_fee = max(fee, Decimal(0))
        symbol = resolve_wf_symbol(tx["symbol_raw"], symbol_overrides)
        activity_type = "BUY" if action == "Buy" else "SELL"

        if fee < 0:
            # Rebate: keep trade fee=0 at gross price and emit a separate CREDIT/FEE row for net diff.
            trade_amount = quantity * price
            direction = Decimal(-1) if action == "Buy" else Decimal(1)
            settled = decimal_value(tx["amount"]) if tx.get("amount") else direction * quantity * price - fee
            diff = settled - direction * trade_amount
            rows = [
                wf_row(
                    trade_date=trade_date,
                    symbol=symbol,
                    instrument_type="EQUITY",
                    quantity=str(quantity),
                    activity_type=activity_type,
                    unit_price=str(price),
                    currency="USD",
                    fee="0",
                    tax="0",
                    amount=str(trade_amount),
                    comment=description,
                )
            ]
            if diff > 0:
                rows.append(
                    wf_row(
                        trade_date=trade_date,
                        activity_type="CREDIT",
                        currency="USD",
                        fee="0",
                        tax="0",
                        amount=str(diff),
                        comment=f"{BROKER_LABELS.get(broker, broker)}成交返佣 ({symbol})",
                    )
                )
            elif diff < 0:
                rows.append(
                    wf_row(
                        trade_date=trade_date,
                        activity_type="FEE",
                        currency="USD",
                        fee="0",
                        tax="0",
                        amount=str(abs(diff)),
                        comment=f"{BROKER_LABELS.get(broker, broker)}成交结算差额 ({symbol})",
                    )
                )
            return rows

        if tx.get("amount"):
            settled_abs = abs(decimal_value(tx["amount"]))
        else:
            raw_calc = quantity * price + paid_fee if action == "Buy" else quantity * price - paid_fee
            if broker == "charles_schwab":
                settled_abs = raw_calc.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            else:
                settled_abs = raw_calc
        return [
            wf_row(
                trade_date=trade_date,
                symbol=symbol,
                instrument_type="EQUITY",
                quantity=str(quantity),
                activity_type=activity_type,
                unit_price=str(price),
                currency="USD",
                fee=str(paid_fee),
                tax="0",
                amount=str(settled_abs),
                comment=description,
            )
        ]

    if action in DIVIDEND_ACTIONS:
        amount = decimal_value(tx["amount"])
        if amount == 0:
            return []
        symbol = resolve_wf_symbol(tx["symbol_raw"], symbol_overrides) if tx.get("symbol_raw") else ""
        instrument_type = "EQUITY" if symbol else ""
        if action == "NRA Tax Adj" or amount < 0:
            return [
                wf_row(
                    trade_date=trade_date,
                    symbol=symbol,
                    instrument_type=instrument_type,
                    activity_type="TAX",
                    currency="USD",
                    amount=str(abs(amount)),
                    comment=description,
                )
            ]
        return [
            wf_row(
                trade_date=trade_date,
                symbol=symbol,
                instrument_type=instrument_type,
                activity_type="DIVIDEND",
                currency="USD",
                amount=str(amount),
                comment=description,
            )
        ]

    if action in {"Deposit", "Withdrawal"}:
        amount = decimal_value(tx["amount"])
        if amount == 0:
            return []
        activity_type = "DEPOSIT" if (action == "Deposit" and amount > 0) else "WITHDRAWAL"
        return [
            wf_row(
                trade_date=trade_date,
                activity_type=activity_type,
                currency="USD",
                amount=str(abs(amount)),
                comment=description,
            )
        ]

    if action == "Income":
        amount = decimal_value(tx["amount"])
        if amount == 0:
            return []
        desc_lower = description.lower()
        activity_type = "INTEREST" if ("interest" in desc_lower or "利息" in description) else "CREDIT"
        return [
            wf_row(
                trade_date=trade_date,
                activity_type=activity_type,
                currency="USD",
                amount=str(abs(amount)),
                comment=description,
            )
        ]

    if action == "Taxes and fees":
        amount = decimal_value(tx["amount"])
        if amount == 0:
            return []
        desc_lower = description.lower()
        activity_type = "TAX" if any(token in desc_lower for token in ("tax", "withhold", "税")) else "FEE"
        return [
            wf_row(
                trade_date=trade_date,
                activity_type=activity_type,
                currency="USD",
                amount=str(abs(amount)),
                comment=description,
            )
        ]

    raise ValueError(f"Wealthfolio 导出暂不支持的交易动作：{action}")


ACTIVITY_TIME_SLOTS = {
    "DEPOSIT": (9, 0, 0),
    "TRANSFER_IN": (9, 0, 0),
    "BUY": (10, 0, 0),
    "DIVIDEND": (12, 0, 0),
    "INTEREST": (12, 0, 0),
    "CREDIT": (12, 0, 0),
    "SELL": (14, 0, 0),
    "TRANSFER_OUT": (16, 0, 0),
    "WITHDRAWAL": (16, 0, 0),
    "TAX": (16, 0, 0),
    "FEE": (16, 0, 0),
}


def _merge_same_day_identical_trades(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    # Wealthfolio's CSV idempotency key ignores time-of-day seconds and deduplicates
    # identical same-day trades. Merging same-day, same-price BUY/SELL fills preserves
    # exact share counts, cash impact, and FIFO cost basis without losing rows.
    grouped_trades: dict[tuple[str, ...], list[dict[str, str]]] = defaultdict(list)
    passthrough: list[dict[str, str]] = []
    for row in rows:
        if row["activityType"] in {"BUY", "SELL"}:
            key = (
                row["date"][:10],
                row["symbol"],
                row["instrumentType"],
                row["activityType"],
                normalize_number(row["unitPrice"], default="0"),
                row["currency"],
                normalize_number(row["fxRate"], default="0"),
                row["subtype"],
            )
            grouped_trades[key].append(row)
        else:
            passthrough.append(row)

    merged: list[dict[str, str]] = list(passthrough)
    for group in grouped_trades.values():
        if len(group) == 1:
            merged.append(group[0])
            continue
        first = dict(group[0])
        total_qty = sum((decimal_value(item["quantity"], default="0") for item in group), Decimal(0))
        total_fee = sum((decimal_value(item["fee"], default="0") for item in group), Decimal(0))
        total_tax = sum((decimal_value(item["tax"], default="0") for item in group), Decimal(0))
        total_amt = sum((decimal_value(item["amount"], default="0") for item in group), Decimal(0))
        first["quantity"] = normalize_number(str(total_qty))
        first["fee"] = normalize_number(str(total_fee), default="0")
        first["tax"] = normalize_number(str(total_tax), default="0")
        first["amount"] = normalize_number(str(total_amt), default="0")
        base_comment = first["comment"].strip()
        suffix = f"（合并同日同价 {len(group)} 笔）"
        first["comment"] = f"{base_comment}{suffix}" if base_comment else suffix
        merged.append(first)
    return merged


def _assign_unique_timestamps(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    # Assign deterministic intraday time slots so same-day inflows/buys always execute
    # before same-day sells/outflows in Wealthfolio's FIFO lot engine.
    merged = _merge_same_day_identical_trades(rows)
    ordered = sorted(
        merged,
        key=lambda row: (
            row["date"][:10],
            ACTIVITY_TIME_SLOTS.get(row["activityType"], (12, 0, 0)),
            wf_row_signature(row),
            row["comment"],
        ),
    )
    occupied: set[tuple[str, datetime]] = set()
    assigned: list[dict[str, str]] = []
    for original in ordered:
        row = dict(original)
        day = date.fromisoformat(row["date"][:10])
        hour, minute, second = ACTIVITY_TIME_SLOTS.get(row["activityType"], (12, 0, 0))
        ts = datetime(day.year, day.month, day.day, hour, minute, second)
        bucket_key = row["activityType"]
        while (bucket_key, ts) in occupied:
            ts += timedelta(seconds=1)
        if ts.date() != day:
            raise ValueError("Wealthfolio 同日记录过多，无法生成唯一时间戳。")
        occupied.add((bucket_key, ts))
        row["date"] = ts.strftime("%Y-%m-%dT%H:%M:%S")
        assigned.append(row)
    return sort_wf_rows_desc(assigned)


def fingerprint(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def portfolio_event_snapshot(
    exported_rows: dict[str, list[dict[str, str]]],
    event_rows: list[tuple[str, dict[str, str]]],
    resolved_transfers: list[dict[str, Any]],
) -> dict[str, Any]:
    # Stable sort preserves the same input order as resolve_transfers_with_fifo_cost.
    # Transfer rows arrive in adjacent OUT/IN pairs, in the resolver's input order.
    events: dict[str, list[dict[str, Any]]] = {broker: [] for broker in exported_rows}
    occurrences: Counter[str] = Counter()
    timeline = []
    transfers = iter(resolved_transfers)
    for broker, row in event_rows:
        key = fingerprint((broker, row))
        occurrences[key] += 1
        event_id = f"{key}:{occurrences[key]}"
        event = {**row, "broker": broker, "event_id": event_id}
        activity = row["activityType"]
        rank = {"BUY": 0, "SELL": 2}.get(activity, 3)
        if row["symbol"] and activity in {"TRANSFER_OUT", "TRANSFER_IN"}:
            rank = 1
            if activity == "TRANSFER_OUT":
                transfer = next(transfers)
                transfer_id = event_id
            event.update(transfer_id=transfer_id, transfer_lots=transfer["transfer_lots"])
        timeline.append((row["date"][:10], rank, event))
    for sequence, (_, _, event) in enumerate(sorted(timeline, key=lambda item: item[:2])):
        event["sequence"] = sequence
        events[event["broker"]].append(event)
    return {"schema_version": 1, "rows_fingerprint": fingerprint(exported_rows),
            "events_fingerprint": fingerprint(events), "events": events}


def build_wealthfolio_projections(
    records: list[dict[str, Any]],
    seed_transactions: list[dict[str, Any]],
    transfers: list[dict[str, Any]],
    ibkr_cash_events: list[dict[str, Any]],
    symbol_overrides: dict[str, str],
    *,
    ibkr_multiccy_coverages: list[list[str]] | None = None,
) -> tuple[dict[str, list[dict[str, str]]], dict[str, Any]]:
    all_txs = [record["transaction"] for record in records] + list(seed_transactions)
    resolved_transfers = resolve_transfers_with_fifo_cost(all_txs, transfers)

    by_broker_rows: dict[str, list[dict[str, str]]] = {broker: [] for broker in BROKER_LABELS}
    ibkr_has_multiccy_events = bool(ibkr_cash_events)

    def _date_in_multiccy(trade_date_str: str) -> bool:
        if not ibkr_has_multiccy_events:
            return False
        if not ibkr_multiccy_coverages:
            return True
        return any(cov and cov[0] <= trade_date_str <= cov[1] for cov in ibkr_multiccy_coverages)

    # Fallback USD funding grouping only for dates not covered by ibkr_cash_events.
    fallback_ibkr_funding: dict[tuple[str, str], Decimal] = defaultdict(Decimal)

    event_rows = []
    for tx in all_txs:
        broker = tx["broker"]
        if broker not in by_broker_rows:
            continue
        action = tx["action"]
        if broker == "ibkr" and action == "USD Funding":
            if not _date_in_multiccy(tx["trade_date"]):
                fallback_ibkr_funding[(tx.get("account", ""), tx["trade_date"])] += decimal_value(tx["amount"])
            continue
        if broker == "ibkr" and _date_in_multiccy(tx["trade_date"]) and action in {"Deposit", "Withdrawal"}:
            # Handled with full multi-currency fidelity by ibkr_cash_events below.
            continue
        projected = _project_trade_or_cash_tx(tx, symbol_overrides)
        by_broker_rows[broker].extend(projected)
        event_rows.extend((broker, row) for row in projected)

    # Additional FX and funding rows below belong exclusively to IBKR.
    ibkr_start = len(by_broker_rows["ibkr"])

    if ibkr_has_multiccy_events:
        fx_groups: dict[tuple[str, str, str], dict[str, Decimal]] = {}
        for wrapper in ibkr_cash_events:
            event = wrapper["event"] if "event" in wrapper else wrapper
            event_type = event["event_type"]
            trade_date = date.fromisoformat(event["trade_date"])
            if event_type in {"deposit", "withdrawal"}:
                currency = event["currency"]
                amount = decimal_value(event["amount"])
                if amount == 0:
                    continue
                is_deposit = event_type == "deposit" and amount > 0
                activity_type = "DEPOSIT" if is_deposit else "WITHDRAWAL"
                if currency != "USD":
                    comment = f"汇丰入金 ({currency})" if is_deposit else f"出金至汇丰 ({currency})"
                    fx_rate = event["exchange_rate"]
                else:
                    comment = event.get("description") or ("美元入金" if is_deposit else "美元出金")
                    fx_rate = ""
                by_broker_rows["ibkr"].append(
                    wf_row(
                        trade_date=trade_date,
                        activity_type=activity_type,
                        currency=currency,
                        amount=str(abs(amount)),
                        fx_rate=fx_rate,
                        comment=comment,
                    )
                )
            elif event_type == "fx":
                key = (event["account"], event["trade_date"], event["other_currency"])
                group = fx_groups.setdefault(
                    key,
                    {"usd_gross": Decimal(0), "other_net": Decimal(0), "commission_usd": Decimal(0)},
                )
                group["usd_gross"] += decimal_value(event["usd_amount"])
                group["other_net"] += decimal_value(event["other_amount"])
                group["commission_usd"] += decimal_value(event["commission_usd"])

        for (_, trade_date_str, other_currency), group in sorted(fx_groups.items()):
            trade_date = date.fromisoformat(trade_date_str)
            usd_gross = group["usd_gross"]
            other_net = group["other_net"].quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            commission_usd = group["commission_usd"]
            if other_net != 0 and usd_gross != 0:
                effective_fx = (abs(usd_gross) / abs(other_net)).quantize(RATE_QUANT, rounding=ROUND_HALF_UP)
                direction = f"{other_currency}→USD" if usd_gross > 0 else f"USD→{other_currency}"
                by_broker_rows["ibkr"].append(
                    wf_row(
                        trade_date=trade_date,
                        activity_type="TRANSFER_OUT" if other_net < 0 else "TRANSFER_IN",
                        currency=other_currency,
                        amount=str(abs(other_net)),
                        fx_rate=str(effective_fx),
                        comment=f"盈透外汇兑换 ({direction})",
                    )
                )
                by_broker_rows["ibkr"].append(
                    wf_row(
                        trade_date=trade_date,
                        activity_type="TRANSFER_IN" if usd_gross > 0 else "TRANSFER_OUT",
                        currency="USD",
                        amount=str(abs(usd_gross)),
                        comment=f"盈透外汇兑换 ({direction})",
                    )
                )
            elif usd_gross != 0:
                by_broker_rows["ibkr"].append(
                    wf_row(
                        trade_date=trade_date,
                        activity_type="DEPOSIT" if usd_gross > 0 else "WITHDRAWAL",
                        currency="USD",
                        amount=str(abs(usd_gross)),
                        comment=f"汇丰入金兑汇 (USD.{other_currency})",
                    )
                )
            if commission_usd > 0:
                by_broker_rows["ibkr"].append(
                    wf_row(
                        trade_date=trade_date,
                        activity_type="FEE",
                        currency="USD",
                        amount=str(commission_usd),
                        comment=f"盈透换汇佣金 (USD.{other_currency})",
                    )
                )
            elif commission_usd < 0:
                by_broker_rows["ibkr"].append(
                    wf_row(
                        trade_date=trade_date,
                        activity_type="CREDIT",
                        currency="USD",
                        amount=str(abs(commission_usd)),
                        comment=f"盈透换汇返佣 (USD.{other_currency})",
                    )
                )
    for (_, trade_date_str), amount in sorted(fallback_ibkr_funding.items()):
        if amount == 0:
            continue
        by_broker_rows["ibkr"].append(
            wf_row(
                trade_date=date.fromisoformat(trade_date_str),
                activity_type="DEPOSIT" if amount > 0 else "WITHDRAWAL",
                currency="USD",
                amount=str(abs(amount)),
                comment="汇丰入金兑汇 (USD)" if amount > 0 else "出金至汇丰 (USD)",
            )
        )

    # The CSV later merges fills and invents timestamps. Keep source order for FIFO.
    event_rows.extend(("ibkr", row) for row in by_broker_rows["ibkr"][ibkr_start:])
    for transfer in resolved_transfers:
        from_broker = transfer["from_broker"]
        to_broker = transfer["to_broker"]
        eff_date = date.fromisoformat(transfer["effective_date"])
        symbol = resolve_wf_symbol(transfer["symbol_raw"], symbol_overrides)
        qty = transfer["quantity"]
        unit_cost = transfer["unit_cost"]
        total_cost = transfer["total_cost"]
        if from_broker not in by_broker_rows or to_broker not in by_broker_rows or from_broker == to_broker:
            raise ValueError(f"{from_broker} → {to_broker} {symbol} {eff_date} 证券转仓券商无效")
        for broker, activity, comment in (
            (from_broker, "TRANSFER_OUT", f"转出至{BROKER_LABELS[to_broker]}（FIFO成本）"),
            (to_broker, "TRANSFER_IN", f"{BROKER_LABELS[from_broker]}转入（原成本）"),
        ):
            row = wf_row(
                trade_date=eff_date, symbol=symbol, instrument_type="EQUITY", quantity=qty,
                activity_type=activity, unit_price=unit_cost, currency="USD", amount=total_cost, comment=comment,
            )
            by_broker_rows[broker].append(row)
            event_rows.append((broker, row))

    final_rows = {broker: _assign_unique_timestamps(rows) for broker, rows in by_broker_rows.items()}
    meta = {
        "portfolio_events": portfolio_event_snapshot(final_rows, event_rows, resolved_transfers),
        "resolved_transfers": resolved_transfers,
        "ibkr_multiccy": ibkr_has_multiccy_events,
    }
    return final_rows, meta


def wealthfolio_account_totals(rows: Iterable[dict[str, str]]) -> dict[str, Any]:
    cash_by_currency: dict[str, Decimal] = defaultdict(Decimal)
    positions: dict[str, Decimal] = defaultdict(Decimal)
    for row in rows:
        activity_type = row["activityType"]
        currency = row["currency"]
        amount = decimal_value(row["amount"], default="0")
        fee = decimal_value(row["fee"], default="0")
        tax = decimal_value(row["tax"], default="0")
        symbol = row["symbol"].strip()
        if amount < 0 or fee < 0 or tax < 0:
            raise ValueError(f"Wealthfolio 记录金额或税费不能为负数：{row}")
        if activity_type == "BUY":
            qty = decimal_value(row["quantity"], default="0")
            if qty <= 0 or not symbol:
                raise ValueError(f"Wealthfolio 买入记录缺少标的或数量：{row}")
            positions[symbol] += qty
            cash_by_currency[currency] -= amount
        elif activity_type == "SELL":
            qty = decimal_value(row["quantity"], default="0")
            if qty <= 0 or not symbol:
                raise ValueError(f"Wealthfolio 卖出记录缺少标的或数量：{row}")
            positions[symbol] -= qty
            cash_by_currency[currency] += amount
        elif activity_type == "TRANSFER_IN":
            if symbol:
                qty = decimal_value(row["quantity"], default="0")
                if qty <= 0:
                    raise ValueError(f"Wealthfolio 证券转入数量必须大于零：{row}")
                positions[symbol] += qty
                cash_by_currency[currency] -= fee
            else:
                cash_by_currency[currency] += amount
        elif activity_type == "TRANSFER_OUT":
            if symbol:
                qty = decimal_value(row["quantity"], default="0")
                if qty <= 0:
                    raise ValueError(f"Wealthfolio 证券转出数量必须大于零：{row}")
                positions[symbol] -= qty
                cash_by_currency[currency] -= fee
            else:
                cash_by_currency[currency] -= amount
        elif activity_type in {"DIVIDEND", "INTEREST", "CREDIT", "DEPOSIT"}:
            cash_by_currency[currency] += amount
        elif activity_type in {"WITHDRAWAL", "FEE", "TAX"}:
            cash_by_currency[currency] -= amount
        else:
            raise ValueError(f"Wealthfolio 校验暂不支持的活动类型：{activity_type}")

    clean_positions = {sym: qty for sym, qty in sorted(positions.items()) if qty != 0}
    clean_cash = {ccy: amt for ccy, amt in sorted(cash_by_currency.items()) if amt != 0 or ccy == "USD"}
    if "USD" not in clean_cash:
        clean_cash["USD"] = Decimal(0)
    return {"cash_by_currency": clean_cash, "positions": clean_positions}


def expected_ibkr_non_usd_cash(ibkr_cash_events: list[dict[str, Any]]) -> dict[str, Decimal]:
    balances: dict[str, Decimal] = defaultdict(Decimal)
    fx_other_groups: dict[tuple[str, str, str], Decimal] = defaultdict(Decimal)
    for wrapper in ibkr_cash_events:
        event = wrapper["event"] if "event" in wrapper else wrapper
        event_type = event["event_type"]
        if event_type in {"deposit", "withdrawal"}:
            currency = event["currency"]
            if currency != "USD":
                balances[currency] += decimal_value(event["amount"])
        elif event_type == "fx":
            currency = event["other_currency"]
            if currency != "USD":
                key = (event["account"], event["trade_date"], currency)
                fx_other_groups[key] += decimal_value(event["other_amount"])
    for (_, _, currency), grouped_other in fx_other_groups.items():
        balances[currency] += grouped_other.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return {ccy: amt for ccy, amt in sorted(balances.items()) if amt != 0}


def validate_wealthfolio_projections(
    wf_rows_by_broker: dict[str, list[dict[str, str]]],
    expected_by_broker: dict[str, Any],
    ibkr_cash_events: list[dict[str, Any]],
    symbol_overrides: dict[str, str],
) -> dict[str, dict[str, Any]]:
    replayed: dict[str, dict[str, Any]] = {}
    for broker, rows in wf_rows_by_broker.items():
        totals = wealthfolio_account_totals(rows)
        replayed[broker] = totals
        expected = expected_by_broker[broker]
        expected_positions = {
            resolve_wf_symbol(sym, symbol_overrides): qty
            for sym, qty in sorted(expected["positions"].items())
            if qty != 0
        }
        if totals["positions"] != expected_positions:
            raise ValueError(
                f"Wealthfolio {BROKER_LABELS.get(broker, broker)} 持仓校验失败："
                f"导出 {totals['positions']} 与账本 {expected_positions} 不一致。"
            )
        expected_usd_cash = expected["cash"]
        actual_usd_cash = totals["cash_by_currency"].get("USD", Decimal(0))
        if actual_usd_cash != expected_usd_cash:
            raise ValueError(
                f"Wealthfolio {BROKER_LABELS.get(broker, broker)} 美元现金校验失败："
                f"导出 {actual_usd_cash} 与账本 {expected_usd_cash} 不一致。"
            )
        if broker == "ibkr" and ibkr_cash_events:
            expected_non_usd = expected_ibkr_non_usd_cash(ibkr_cash_events)
            actual_non_usd = {
                ccy: amt
                for ccy, amt in totals["cash_by_currency"].items()
                if ccy != "USD" and amt != 0
            }
            if actual_non_usd != expected_non_usd:
                raise ValueError(
                    f"Wealthfolio 盈透非美元现金校验失败：导出 {actual_non_usd} 与原始流水 {expected_non_usd} 不一致。"
                )
    return replayed


def plan_wealthfolio_changes(
    wf_rows_by_broker: dict[str, list[dict[str, str]]],
    previous_exported: dict[str, list[dict[str, str]]] | None,
) -> dict[str, dict[str, Any]]:
    prev_map = previous_exported or {}
    changes: dict[str, dict[str, Any]] = {}
    for broker, current_rows in wf_rows_by_broker.items():
        if broker not in prev_map:
            changes[broker] = {
                "added": list(current_rows),
                "removed": [],
                "requires_replace": True,
                "reason": "首次生成 Wealthfolio 导入文件",
            }
            continue
        prev_rows = prev_map[broker]
        added = wf_row_difference(current_rows, prev_rows)
        removed = wf_row_difference(prev_rows, current_rows)
        if removed:
            changes[broker] = {
                "added": added,
                "removed": removed,
                "requires_replace": True,
                "reason": "历史记录存在修正或移除",
            }
        else:
            changes[broker] = {
                "added": added,
                "removed": [],
                "requires_replace": False,
                "reason": "",
            }
    return changes


def wf_full_dir(wealthfolio_dir: Path) -> Path:
    return wealthfolio_dir / "full"


def wf_increment_dir(wealthfolio_dir: Path) -> Path:
    return wealthfolio_dir / "increment"


def wf_full_latest_path(wealthfolio_dir: Path, broker: str, rows: list[dict[str, str]]) -> Path | None:
    if not rows:
        return None
    end_date = max(row["date"][:10] for row in rows)
    return wf_full_dir(wealthfolio_dir) / f"wealthfolio_{broker}_full_latest_{end_date}.csv"


def wf_increment_path(wealthfolio_dir: Path, broker: str, added_rows: list[dict[str, str]]) -> Path:
    start_date = min(row["date"][:10] for row in added_rows)
    end_date = max(row["date"][:10] for row in added_rows)
    return wf_increment_dir(wealthfolio_dir) / f"wealthfolio_{broker}_increment_{start_date}_{end_date}.csv"


def read_wf_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != WF_HEADERS:
            raise ValueError(f"Wealthfolio CSV 表头不匹配：期望 {WF_HEADERS}，实际为 {reader.fieldnames}")
        return list(reader)


def write_wf_csv_rows(
    path: Path,
    rows: Iterable[dict[str, str]],
    atomic_writer: Callable[..., None],
) -> None:
    handle = io.StringIO(newline="")
    writer = csv.DictWriter(handle, fieldnames=WF_HEADERS)
    writer.writeheader()
    writer.writerows(rows)
    atomic_writer(path, handle.getvalue(), encoding="utf-8-sig")


def write_wealthfolio_outputs(
    wealthfolio_dir: Path,
    wf_rows_by_broker: dict[str, list[dict[str, str]]],
    wf_changes: dict[str, dict[str, Any]],
    atomic_writer: Callable[..., None],
    *,
    skip_full_maintenance: bool = False,
) -> list[Path]:
    written: list[Path] = []
    for broker, rows in wf_rows_by_broker.items():
        if not rows:
            continue
        change = wf_changes[broker]
        if not skip_full_maintenance:
            latest_path = wf_full_latest_path(wealthfolio_dir, broker, rows)
            assert latest_path is not None
            write_wf_csv_rows(latest_path, rows, atomic_writer)
            written.append(latest_path)
            for existing in wf_full_dir(wealthfolio_dir).glob(f"wealthfolio_{broker}_full_latest_*.csv"):
                match = WF_FULL_LATEST_PATTERN.match(existing.name)
                if match and match.group(1) == broker and existing != latest_path:
                    existing.unlink()
        if change["added"] and not change["requires_replace"]:
            inc_path = wf_increment_path(wealthfolio_dir, broker, change["added"])
            previous_inc = read_wf_csv_rows(inc_path) if inc_path.exists() else []
            merged_inc = previous_inc + wf_row_difference(change["added"], previous_inc)
            write_wf_csv_rows(inc_path, sort_wf_rows_desc(merged_inc), atomic_writer)
            written.append(inc_path)
    return written
