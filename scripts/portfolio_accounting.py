"""从已导出的账本快照计算持仓、现金、收益及日度估值。"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from calendar import monthrange
from collections import defaultdict, deque
from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP
from typing import Any

from portfolio_market import is_session
from wealthfolio_export import decimal_value, wealthfolio_account_totals


BROKERS = ("charles_schwab", "ibkr")
ZERO = Decimal(0)
ONE = Decimal(1)
CENT = Decimal("0.01")
LOT_TOLERANCE = Decimal("0.0000001")


def number(value: object) -> Decimal:
    return decimal_value(str(value if value is not None else ""), default="0")


def money(value: Decimal) -> float:
    return float(value.quantize(CENT, rounding=ROUND_HALF_UP))


def percentage(numerator: Decimal, denominator: Decimal) -> float | None:
    return money(numerator / denominator * 100) if denominator > 0 else None


def take_lots(lots: deque[tuple[Decimal, Decimal]], quantity: Decimal, label: str) -> list[tuple[Decimal, Decimal]]:
    moved = []
    while quantity > 0 and lots:
        available, unit_cost = lots.popleft()
        take = min(quantity, available)
        quantity -= take
        moved.append((take, unit_cost))
        if available > take:
            lots.appendleft((available - take, unit_cost))
    if quantity > LOT_TOLERANCE:
        raise ValueError(f"FIFO 库存不足：{label} 缺 {quantity} 股")
    return moved


def lot_cost(lots) -> Decimal:
    return sum((qty * unit_cost for qty, unit_cost in lots), ZERO)


def split_factor(splits: dict[str, Decimal], day: str, *, through: str | None = None) -> Decimal:
    factor = ONE
    for effective, ratio in splits.items():
        if day < effective and (through is None or effective <= through):
            factor *= ratio
    return factor


def is_dividend_tax(row: dict[str, Any]) -> bool:
    description = (row.get("comment", "") + " " + row.get("subtype", "")).lower()
    return bool(row.get("symbol")) or any(word in description for word in ("withhold", "nra", "预扣"))


def activity_fx_rate(row: dict[str, Any]) -> Decimal | None:
    rate = number(row.get("fxRate"))
    return rate if rate.is_finite() and rate > 0 else None


def historical_fx_lookup(rows_by_broker, fallback_rates):
    """用同日已知换汇或流水汇率，缺日沿用此前最后一个观测。"""
    observed: dict[str, dict[str, tuple[bool, str, Decimal]]] = defaultdict(dict)
    for rows in rows_by_broker.values():
        for row in rows:
            currency = row["currency"]
            if currency == "USD" or not row.get("fxRate"):
                continue
            rate = activity_fx_rate(row)
            if rate is None:
                continue
            day = row["date"][:10]
            exchange = not row.get("symbol") and row["activityType"] in {"TRANSFER_IN", "TRANSFER_OUT"}
            entry = (exchange, row["date"], rate)
            if day not in observed[currency] or entry > observed[currency][day]:
                observed[currency][day] = entry
    dates = {currency: sorted(days) for currency, days in observed.items()}

    def lookup(currency, day):
        days = dates.get(currency, [])
        i = bisect_right(days, day)
        return observed[currency][days[i - 1]][2] if i else number(fallback_rates[currency])

    return lookup


def portfolio_return_series(
    values: list[Decimal | None],
    opening_flows: list[Decimal],
    closing_flows: list[Decimal],
) -> tuple[list[Decimal | None], list[Decimal | None], list[float | None], list[int | None]]:
    """按日初/日末现金流约定链结收益，零资本和缺价日使用明确缺口。"""
    gains: list[Decimal | None] = []
    rates: list[Decimal | None] = []
    twr: list[float | None] = []
    segments: list[int | None] = []
    previous: Decimal | None = ZERO
    nav = ONE
    segment = 0
    needs_reset = False
    for value, opening, closing in zip(values, opening_flows, closing_flows, strict=True):
        gain = value - previous - opening - closing if value is not None and previous is not None else None
        base = previous + opening if previous is not None else ZERO
        rate = gain / base if gain is not None and base > 0 else None
        if rate is not None:
            if needs_reset:
                segment += 1
                nav = ONE
            nav *= ONE + rate
            twr.append(float((nav - ONE) * 100))
            segments.append(segment)
            needs_reset = nav <= 0
        else:
            twr.append(None)
            segments.append(None)
            if value is None or previous is None:
                needs_reset = True
        gains.append(gain)
        rates.append(rate)
        previous = value
    return gains, rates, twr, segments


def compute_account_view(
    account_key: str,
    rows_by_broker: dict[str, list[dict[str, Any]]],
    prices: dict[str, list[dict[str, Any]]],
    fx_rates: dict[str, float],
    trading_days: list[str],
    *,
    splits: dict[str, dict[str, Any]] | None = None,
    dividends: dict[str, dict[str, Any]] | None = None,
    reconciled_transfers: dict[str, list[tuple[Decimal, Decimal]]] | None = None,
    end_fx_rates: dict[str, float] | None = None,
) -> dict[str, Any]:
    brokers = BROKERS if account_key == "all" else (("charles_schwab",) if account_key == "schwab" else ("ibkr",))
    lookup_fx = historical_fx_lookup(rows_by_broker, fx_rates)
    end_fx_rates = end_fx_rates or {}
    splits = {sym: {d: number(r) for d, r in events.items()} for sym, events in (splits or {}).items()}
    dividends = dividends or {}
    if reconciled_transfers is None:
        reconciled_transfers = {}
    as_of = trading_days[-1]
    quotes = {sym: {bar["time"]: number(bar["close"]) for bar in bars} for sym, bars in prices.items()}
    events: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    pending = 0
    for broker in brokers:
        for row in rows_by_broker.get(broker, []):
            effective = bisect_left(trading_days, row["date"][:10])
            if effective == len(trading_days):
                pending += 1
            else:
                events[trading_days[effective]].append((broker, row))
    first = min(events, default=as_of)
    lots: dict[tuple[str, str], deque[tuple[Decimal, Decimal]]] = defaultdict(deque)
    positions: dict[tuple[str, str], Decimal] = defaultdict(Decimal)
    cash: dict[str, Decimal] = defaultdict(Decimal)
    statement_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    realized = realized_cost = fx_pnl = gross_dividends = withheld_tax = other_pnl = transfer_adjustment = ZERO
    anonymous_withholding = ZERO
    opening: list[Decimal] = []
    closing: list[Decimal] = []
    values: list[Decimal | None] = []
    dates = [day for day in trading_days if day >= first]
    labels: dict[str, str] = {}
    trades: dict[str, list[dict[str, Any]]] = defaultdict(list)
    shares_on_ex_date: dict[tuple[str, str, str], Decimal] = {}
    paid_distributions: dict[tuple[str, str, str], dict[str, Decimal]] = defaultdict(lambda: defaultdict(Decimal))
    last_marks: dict[str, Decimal] = {}
    day_security_gain: dict[str, Decimal] = {}
    day_security_base: dict[str, Decimal] = {}
    last_cash_details: list[dict[str, Any]] = []
    day_dividend = day_dividend_tax = ZERO
    prior_marks: dict[str, Decimal] | None = {}
    schedule = defaultdict(list)
    for sym, actions in splits.items():
        for day, ratio in actions.items():
            schedule[day].append((sym, ratio))
    dividend_schedule = defaultdict(list)
    for sym, actions in dividends.items():
        for day in actions:
            dividend_schedule[day].append(sym)

    previous_cash_value = ZERO
    for day in dates:
        external_open = external_close = day_dividend = day_dividend_tax = ZERO
        day_cash_details: list[dict[str, Any]] = []
        day_event_labels: list[str] = []
        security_cash: dict[str, Decimal] = defaultdict(Decimal)
        purchase_cost: dict[str, Decimal] = defaultdict(Decimal)
        non_exchange_cash = ZERO
        for sym, ratio in schedule[day]:
            if ratio <= 0:
                raise ValueError(f"{day} {sym} 拆并股比例无效")
            for broker in brokers:
                key = (broker, sym)
                positions[key] *= ratio
                lots[key] = deque((qty * ratio, unit / ratio) for qty, unit in lots[key])
        for sym in dividend_schedule[day]:
            for broker in brokers:
                shares_on_ex_date[(broker, sym, day)] = positions[(broker, sym)]

        day_rows = sorted(events.get(day, []), key=lambda entry: (
            entry[1]["date"][:10], entry[1].get("sequence", 0), entry[1]["date"], entry[0],
        ))
        for broker, row in day_rows:
            raw_day = row["date"][:10]
            action, sym, currency = row["activityType"], row["symbol"].strip(), row["currency"]
            quantity, amount, fee = map(number, (row.get("quantity"), row.get("amount"), row.get("fee")))
            if currency not in fx_rates:
                raise ValueError(f"{raw_day} {broker} 无法折算币种 {currency}")
            rate = (activity_fx_rate(row) or lookup_fx(currency, raw_day)) if currency != "USD" else ONE
            cash_delta = ZERO
            usd_amount = amount * rate
            key = (broker, sym)
            label = f"{raw_day} {broker} {sym}"
            if action in {"BUY", "SELL"}:
                if quantity <= 0 or not sym:
                    raise ValueError(f"{label} 末尾存在无效成交数量")
                signed_qty = quantity if action == "BUY" else -quantity
                positions[key] += signed_qty
                cash_delta = -amount if action == "BUY" else amount
                security_cash[sym] += cash_delta * rate
                if action == "BUY":
                    lots[key].append((quantity, usd_amount / quantity))
                    purchase_cost[sym] += usd_amount
                else:
                    cost = lot_cost(take_lots(lots[key], quantity, label))
                    realized_cost += cost
                    realized += usd_amount - cost
                factor = split_factor(splits.get(sym, {}), day)
                trades[sym].append({"date": day, "side": action[0], "qty": float(quantity * factor),
                                    "price": float(number(row["unitPrice"]) / factor)})
            elif action in {"TRANSFER_IN", "TRANSFER_OUT"}:
                direction = ONE if action == "TRANSFER_IN" else -ONE
                if sym:
                    if quantity <= 0:
                        raise ValueError(f"{label} 转仓数量无效")
                    positions[key] += direction * quantity
                    transfer_id = row.get("transfer_id")
                    if direction > 0:
                        moved = row.get("transfer_lots")
                        incoming = [(number(lot["quantity"]), number(lot["unitCost"])) for lot in moved] if moved is not None else [(quantity, usd_amount / quantity)]
                        incoming = reconciled_transfers.get(transfer_id, incoming)
                        if abs(sum((q for q, _ in incoming), ZERO) - quantity) > LOT_TOLERANCE:
                            raise ValueError(f"{label} 转入批次数量不符")
                        lots[key].extend(incoming)
                        transfer_cost = lot_cost(incoming)
                    else:
                        source_lots = take_lots(lots[key], quantity, label)
                        transfer_cost = lot_cost(source_lots)
                        if account_key == "all" and transfer_id and any(ex <= day for ex in splits.get(sym, {})):
                            reconciled_transfers[transfer_id] = source_lots
                    target_cost = lot_cost(reconciled_transfers[transfer_id]) if transfer_id in reconciled_transfers else usd_amount
                    if row.get("transfer_lots") is not None and abs(transfer_cost - target_cost) > LOT_TOLERANCE:
                        raise ValueError(f"{label} 转仓批次成本与账本不符")
                    if account_key != "all":
                        close = quotes.get(sym, {}).get(day)
                        if close is None:
                            raise ValueError(f"{label} 转仓估值缺少 {day} 收盘价")
                        market_flow = direction * quantity * close
                        external_close += market_flow
                        security_cash[sym] -= market_flow
                        transfer_adjustment += direction * transfer_cost - market_flow
                        day_event_labels.append(f"转仓{'转入' if direction > 0 else '转出'} {sym} {quantity:g} 股")
                    else:
                        day_event_labels.append(f"跨券商转仓 {sym} {quantity:g} 股")
                    cash_delta = -fee
                    if fee:
                        charge = -fee * rate
                        other_pnl += charge
                        day_cash_details.append({"label": "证券转仓费用", "amount": charge})
                else:
                    cash_delta = direction * amount
            elif action in {"DEPOSIT", "WITHDRAWAL"}:
                cash_delta = amount if action == "DEPOSIT" else -amount
                if action == "DEPOSIT":
                    external_open += usd_amount
                else:
                    external_close -= usd_amount
                day_event_labels.append(f"{'入金' if action == 'DEPOSIT' else '出金'} {currency} {amount:,.2f}")
            elif action == "DIVIDEND":
                cash_delta = amount
                gross_dividends += usd_amount
                day_dividend += usd_amount
                if sym:
                    paid_distributions[(broker, sym, day)]["gross"] += usd_amount
            elif action == "TAX" and is_dividend_tax(row):
                cash_delta = -amount
                withheld_tax += usd_amount
                day_dividend_tax += usd_amount
                if sym:
                    paid_distributions[(broker, sym, day)]["tax"] += usd_amount
                else:
                    anonymous_withholding += usd_amount
            elif action in {"FEE", "CREDIT", "INTEREST", "TAX"}:
                cash_delta = -amount if action in {"FEE", "TAX"} else amount
                change = cash_delta * rate
                other_pnl += change
                day_cash_details.append({"label": row.get("comment") or "现金收支", "amount": change})
            else:
                raise ValueError(f"{label} 暂不支持的账本活动 {action}")
            cash[currency] += cash_delta
            if sym or action not in {"TRANSFER_IN", "TRANSFER_OUT"}:
                non_exchange_cash += cash_delta * rate
            if sym and action in {"BUY", "SELL", "TRANSFER_IN", "TRANSFER_OUT"}:
                quantity_at_close = quantity * split_factor(splits.get(sym, {}), day, through=as_of)
                row = {**row, "quantity": str(quantity_at_close)}
            statement_rows[broker].append(row)

        cash_value = sum((amount * (number(end_fx_rates[currency]) if day == as_of and currency in end_fx_rates
                                    else lookup_fx(currency, day)) for currency, amount in cash.items()), ZERO)
        fx_day = cash_value - previous_cash_value - non_exchange_cash
        previous_cash_value = cash_value
        fx_pnl += fx_day
        if fx_day:
            day_cash_details.append({"label": "汇兑及外币现金估值损益", "amount": fx_day})
        shares: dict[str, Decimal] = defaultdict(Decimal)
        for (_, sym), qty in positions.items():
            shares[sym] += qty
        marks: dict[str, Decimal] | None = {}
        for sym, qty in shares.items():
            if not qty:
                continue
            close = quotes.get(sym, {}).get(day)
            if close is None:
                marks = None
                break
            marks[sym] = qty * close
        if day == as_of:
            if marks is None:
                raise ValueError(f"缺少 {as_of} 持仓估值所需的收盘价")
            last_marks = marks
            last_cash_details = day_cash_details
            if prior_marks is not None:
                for sym in set(marks) | set(prior_marks) | set(security_cash):
                    day_security_gain[sym] = marks.get(sym, ZERO) - prior_marks.get(sym, ZERO) + security_cash[sym]
                    day_security_base[sym] = prior_marks.get(sym, ZERO) + purchase_cost[sym]
        values.append(sum(marks.values(), ZERO) + cash_value if marks is not None else None)
        prior_marks = marks
        opening.append(external_open)
        closing.append(external_close)
        if day_event_labels:
            labels[day] = "；".join(dict.fromkeys(day_event_labels))

    statement_cash: dict[str, Decimal] = defaultdict(Decimal)
    for broker in brokers:
        statement = wealthfolio_account_totals(statement_rows[broker])
        expected = statement["positions"]
        symbols = {sym for b, sym in positions if b == broker} | expected.keys()
        for sym in symbols:
            key = (broker, sym)
            quantity = positions[key]
            fifo_qty = sum((q for q, _ in lots[key]), ZERO)
            if abs(quantity - expected.get(sym, ZERO)) > LOT_TOLERANCE or abs(quantity - fifo_qty) > LOT_TOLERANCE:
                raise ValueError(f"{as_of} {broker} {sym} 持仓数量与 FIFO 或账本不符")
        for currency, amount in statement["cash_by_currency"].items():
            statement_cash[currency] += amount
    if any(cash[c] != statement_cash[c] for c in cash.keys() | statement_cash.keys()):
        raise ValueError(f"{as_of} {account_key} 分币种现金对账失败")

    gains, rates, twr, segments = portfolio_return_series(values, opening, closing)
    value = values[-1]
    assert value is not None
    security_value = sum(last_marks.values(), ZERO)
    invested = sum(opening, ZERO) + sum(closing, ZERO)
    total_cost = sum((qty * unit for queue in lots.values() for qty, unit in queue), ZERO)
    unrealized = security_value - total_cost
    dividend_net = gross_dividends - withheld_tax
    total = value - invested
    components = unrealized + realized + dividend_net + fx_pnl + other_pnl + transfer_adjustment
    if abs(total - components) > LOT_TOLERANCE:
        raise ValueError(f"{as_of} {account_key} 总收益对账失败，差额 {total - components:.8f} USD")
    last_gain = gains[-1]
    day_div_net = day_dividend - day_dividend_tax
    cash_day_pnl = sum((item["amount"] for item in last_cash_details), ZERO)
    if last_gain is not None and abs(last_gain - sum(day_security_gain.values(), ZERO) - day_div_net - cash_day_pnl) > LOT_TOLERANCE:
        raise ValueError(f"{as_of} {account_key} 当日盈亏与持仓及现金分项不符")
    for item in last_cash_details:
        item["amount"] = money(item["amount"])

    holding_rows, closed_rows = [], []
    distributions = dividend_details(paid_distributions, shares_on_ex_date, dividends, splits, quotes, as_of)
    for sym in sorted(last_marks.keys() | day_security_gain.keys()):
        schwab_qty = positions[("charles_schwab", sym)]
        ibkr_qty = positions[("ibkr", sym)]
        qty = schwab_qty + ibkr_qty
        close = quotes.get(sym, {}).get(as_of, ZERO)
        cost = sum((q * unit for broker in brokers for q, unit in lots[(broker, sym)]), ZERO)
        mv = last_marks.get(sym, ZERO)
        average = cost / qty if qty else ZERO
        recent = [trade for trade in trades[sym] if trade["date"] == as_of]
        row = {
            "id": sym, "qty": float(qty), "schwabQty": float(schwab_qty), "ibkrQty": float(ibkr_qty),
            "close": float(close), "avgCost": float(average), "mv": money(mv),
            "chartAvgCost": float(average / split_factor(splits.get(sym, {}), as_of)),
            "weight": float(mv / value * 100) if value > 0 else None,
            "dayGain": money(day_security_gain[sym]) if sym in day_security_gain else None,
            "dayPct": percentage(day_security_gain[sym], day_security_base[sym]) if sym in day_security_base else None,
            "unrealized": money(mv - cost), "unrealizedPct": percentage(mv - cost, cost),
            "lastDiv": distributions.get(sym),
            "boughtToday": any(t["side"] == "B" for t in recent),
            "soldToday": any(t["side"] == "S" for t in recent),
            "divToday": any(k[1:] == (sym, as_of) and amounts["gross"] for k, amounts in paid_distributions.items()),
            "isClosed": not qty,
        }
        (holding_rows if qty else closed_rows).append(row)

    if last_gain is not None:
        shown = sum((number(row["dayGain"]) for row in holding_rows + closed_rows if row["dayGain"] is not None), ZERO)
        shown += number(money(day_div_net)) + sum((number(x["amount"]) for x in last_cash_details), ZERO)
        difference = number(money(last_gain)) - shown
        if difference:
            last_cash_details.append({"label": "美分舍入调整", "amount": float(difference)})

    return {
        "totalValue": money(value), "secTotal": money(security_value), "secPct": percentage(security_value, value),
        "cashBalances": {c: money(cash[c]) for c in fx_rates}, "cashUsdEquiv": money(value - security_value),
        "cashWeight": float((value - security_value) / value * 100) if value > 0 else None,
        "unrealized": money(unrealized), "unrealizedPct": percentage(unrealized, total_cost),
        "dayPnl": None if last_gain is None else money(last_gain),
        "dayPnlPct": None if rates[-1] is None else money(rates[-1] * 100),
        "lastDayDivGross": money(day_dividend), "lastDayDivTax": money(day_dividend_tax),
        "lastDayDivNet": money(day_div_net), "lastDayCashFees": last_cash_details,
        "totalReturn": money(total), "totalReturnPct": percentage(total, invested), "netFlows": money(invested),
        "realizedGain": money(realized), "realizedPct": percentage(realized, realized_cost),
        "fxPnl": money(fx_pnl), "otherCashPnl": money(other_pnl), "transferBasisAdjustment": money(transfer_adjustment),
        "totalDivNet": money(dividend_net),
        "divTaxUnmatched": money(unmatched_dividend_tax(paid_distributions) + anonymous_withholding),
        "holdings": holding_rows, "closedToday": closed_rows, "pendingEvents": pending,
        "series": {
            "dates": dates, "values": [None if v is None else money(v) for v in values],
            "openingFlows": [money(v) for v in opening], "closingFlows": [money(v) for v in closing],
            "extFlows": [money(a + b) for a, b in zip(opening, closing)],
            "returnRates": [None if r is None else float(r) for r in rates], "twr": twr,
            "twrSegments": segments,
            "pnl": [None if v is None else money(v) for v in gains], "events": labels,
        },
        "bsTrades": {row["id"]: trades[row["id"]] for row in holding_rows + closed_rows},
    }


def unmatched_dividend_tax(paid: dict[tuple[str, str, str], dict[str, Decimal]]) -> Decimal:
    return sum((v["tax"] for v in paid.values() if not v["gross"]), ZERO)


def month_number(day: str) -> int:
    return int(day[:4]) * 12 + int(day[5:7]) - 1


def _is_month_complete(end_date: date) -> bool:
    month_end = date(end_date.year, end_date.month, monthrange(end_date.year, end_date.month)[1])
    if end_date >= month_end:
        return True
    cur = end_date + timedelta(days=1)
    while cur <= month_end:
        try:
            if is_session(cur.isoformat()):
                return False
        except ValueError:
            if cur.weekday() < 5:
                return False
        cur += timedelta(days=1)
    return True


def dividend_details(
    paid: dict[tuple[str, str, str], dict[str, Decimal]],
    shares_on_ex_date: dict[tuple[str, str, str], Decimal],
    dividends: dict[str, dict[str, Any]],
    splits: dict[str, dict[str, Decimal]],
    quotes: dict[str, dict[str, Decimal]],
    as_of: str,
) -> dict[str, dict[str, Any]]:
    totals: dict[str, dict[str, dict[str, Decimal]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(Decimal)))
    posted: dict[tuple[str, str], str] = {}
    unmatched_tax_keys = {
        (broker, sym)
        for (broker, sym, _), amounts in paid.items()
        if not amounts["gross"] and amounts["tax"] > 0
    }
    for (broker, sym, day), amounts in paid.items():
        if not amounts["gross"]:
            continue
        cutoff = (date.fromisoformat(day) - timedelta(days=65)).isoformat()
        candidates = []
        for ex_day, declared in dividends.get(sym, {}).items():
            if not cutoff <= ex_day <= day:
                continue
            qty = shares_on_ex_date.get((broker, sym, ex_day), ZERO)
            if qty and abs(qty * number(declared) - amounts["gross"]) <= CENT:
                candidates.append((ex_day, qty))
        distribution = candidates[0][0] if len(candidates) == 1 else day
        payout = totals[sym][distribution]
        payout["gross"] += amounts["gross"]
        payout["tax"] += amounts["tax"]
        if amounts["tax"] == 0 and (broker, sym) in unmatched_tax_keys:
            payout["tax_unconfirmed"] += ONE
        posted[(sym, distribution)] = max(day, posted.get((sym, distribution), ""))
        if len(candidates) != 1:
            payout["unconfirmed"] += ONE
            continue
        ex_day, qty = candidates[0]
        payout["qty"] += qty * split_factor(splits.get(sym, {}), ex_day, through=as_of)

    results = {}
    for sym in totals.keys() | dividends.keys():
        by_day = totals[sym]
        last = max(by_day, default=None)
        payout = by_day[last] if last is not None else None
        current = quotes.get(sym, {}).get(as_of, ZERO)
        confirmed = {d: v for d, v in by_day.items() if not v["unconfirmed"] and v["qty"]}
        per_share = {d: number(amount) / split_factor(splits.get(sym, {}), d, through=as_of)
                     for d, amount in dividends.get(sym, {}).items() if d <= as_of and number(amount) > 0}
        if not per_share:
            per_share = {d: v["gross"] / v["qty"] for d, v in confirmed.items()}
        end_date = date.fromisoformat(as_of)
        latest_month = month_number(as_of)
        month_complete = _is_month_complete(end_date)
        if not month_complete and not any(month_number(d) == latest_month for d in per_share):
            latest_month -= 1
        first_month = max(latest_month - 11, min(map(month_number, per_share), default=latest_month))
        samples = {d: v for d, v in per_share.items() if first_month <= month_number(d) <= latest_month}
        month_count = latest_month - first_month + 1 if samples else 0
        gross_month = sum(samples.values(), ZERO) / month_count if month_count else None
        matched = [
            v for d, v in confirmed.items()
            if not v["tax_unconfirmed"] and first_month <= month_number(d) <= latest_month
        ]
        matched_gross = sum((v["gross"] / v["qty"] for v in matched), ZERO)
        matched_tax = sum((v["tax"] / v["qty"] for v in matched), ZERO)
        net_month = gross_month * (1 - matched_tax / matched_gross) if gross_month is not None and matched_gross else None
        results[sym] = {
            "date": posted[(sym, last)] if last else None,
            "gross": money(payout["gross"]) if payout else None, "tax": money(payout["tax"]) if payout else None,
            "net": money(payout["gross"] - payout["tax"]) if payout else None,
            "entitledQty": float(payout["qty"]) if payout and not payout["unconfirmed"] else None,
            "monthlyGrossYield": percentage(gross_month, current) if gross_month is not None else None,
            "monthlyNetYield": percentage(net_month, current) if net_month is not None else None,
            "yieldCoverageStart": f"{first_month // 12:04d}-{first_month % 12 + 1:02d}" if samples else None,
            "sampleCount": len(samples), "monthCount": month_count,
        }
    return results
