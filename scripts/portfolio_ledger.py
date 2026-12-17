"""Read the last successful Wealthfolio export without advancing the sync state."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import wealthfolio_export as wf


def _rebuild(state: dict[str, Any]) -> dict[str, Any]:
    import tradingview_sync as sync

    reports = state["reports"]
    overrides = wf.load_wealthfolio_symbol_overrides(
        Path(__file__).resolve().parents[1] / "data/templates/wealthfolio/symbol_map.json"
    )
    _, meta, _ = sync.project_wealthfolio_state(state, sync.merge_report_transactions(reports), overrides)
    return meta["portfolio_events"]


def _from_rows(rows: dict[str, list[dict[str, str]]]) -> dict[str, Any]:
    """Standalone rows have no source order. Accept only unambiguous FIFO histories."""
    plain, outgoing, incoming, trades = [], [], [], []
    buys = set()
    for broker, account in rows.items():
        for row in account:
            activity, symbol, day = row["activityType"], row["symbol"], row["date"][:10]
            if symbol and activity in {"TRANSFER_OUT", "TRANSFER_IN"}:
                (outgoing if activity == "TRANSFER_OUT" else incoming).append((broker, row))
                continue
            plain.append((broker, row))
            if activity in {"BUY", "SELL"}:
                if activity == "BUY":
                    key = (broker, day, symbol)
                    if key in buys or "合并同日同价" in row.get("comment", ""):
                        raise ValueError(f"{broker} {symbol} {day} 缺少原始成交顺序")
                    buys.add(key)
                trades.append(dict(broker=broker, trade_date=day, action=activity.title(), symbol_raw=symbol,
                                   quantity=row["quantity"], price=row["unitPrice"], commission=row.get("fee", "0"),
                                   amount=row["amount"]))
    transfers = []
    seen = set()
    for broker, row in outgoing:
        symbol, day = row["symbol"], row["date"][:10]
        matches = [(dest, leg) for dest, leg in incoming
                   if dest != broker and leg["symbol"] == symbol and leg["date"][:10] == day
                   and all(wf.decimal_value(leg[k]) == wf.decimal_value(row[k]) for k in ("quantity", "amount"))]
        if len(matches) != 1 or (day, symbol) in seen:
            raise ValueError(f"{broker} {symbol} {day} 转仓配对或数量不一致")
        seen.add((day, symbol))
        incoming.remove(matches[0])
        plain.extend([(broker, row), matches[0]])
        transfers.append(dict(date=day, from_broker=broker, to_broker=matches[0][0],
                              symbol_raw=symbol, quantity=row["quantity"]))
    if incoming:
        broker, row = incoming[0]
        raise ValueError(f"{broker} {row['symbol']} {row['date'][:10]} 缺少证券转出")
    resolved = wf.resolve_transfers_with_fifo_cost(trades, transfers)
    for (broker, row), transfer in zip(outgoing, resolved, strict=True):
        if wf.decimal_value(row["amount"]) != wf.decimal_value(transfer["total_cost"]):
            raise ValueError(f"{broker} {row['symbol']} {row['date'][:10]} 转仓成本不一致")
    return wf.portfolio_event_snapshot(rows, plain, resolved)


def _validate_transfer_pairs(events: dict[str, list[dict[str, Any]]], *, check_lots: bool = True) -> None:
    pending = {}
    legs = [event for account in events.values() for event in account
            if event["symbol"] and event["activityType"] in {"TRANSFER_OUT", "TRANSFER_IN"}]
    for leg in sorted(legs, key=lambda item: item["sequence"]):
        context = f"{leg['broker']} {leg['symbol']} {leg['date'][:10]}"
        pair = leg["transfer_id"]
        if leg["activityType"] == "TRANSFER_OUT":
            qty = sum(wf.decimal_value(lot["quantity"]) for lot in leg["transfer_lots"])
            if check_lots and (qty <= 0 or qty != wf.decimal_value(leg["quantity"])):
                raise ValueError(f"{context} 转仓库存不足或数量不符")
            pending[pair] = leg
        else:
            out = pending.pop(pair, None)
            if (not out or leg["broker"] == out["broker"] or leg["date"][:10] != out["date"][:10]
                    or leg["symbol"] != out["symbol"] or leg["transfer_lots"] != out["transfer_lots"]
                    or any(wf.decimal_value(leg[k]) != wf.decimal_value(out[k]) for k in ("quantity", "amount"))):
                raise ValueError(f"{context} 转仓配对或数量不一致")
    if pending:
        out = next(iter(pending.values()))
        raise ValueError(f"{out['broker']} {out['symbol']} {out['date'][:10]} 缺少证券转入")


def load_portfolio_events(state: dict[str, Any], *, check_lots: bool = True) -> dict[str, list[dict[str, Any]]]:
    try:
        rows = state["wealthfolio_exported_rows"]
        snapshot = state.get("wealthfolio_portfolio_events")
        if snapshot is None:
            standalone = not any(key in state for key in ("reports", "seed", "transfers", "version"))
            snapshot = _from_rows(rows) if standalone else _rebuild(state)
        if snapshot["schema_version"] != 1 or snapshot["rows_fingerprint"] != wf.fingerprint(rows):
            raise ValueError("回放版本与已导出的记录不一致")
        events = snapshot["events"]
        _validate_transfer_pairs(events, check_lots=check_lots)
        if snapshot["events_fingerprint"] != wf.fingerprint(events):
            raise ValueError("回放事件校验失败")
        return events
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Wealthfolio 回放失败，请运行常规同步刷新基线。{exc}") from exc
