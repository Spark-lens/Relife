#!/usr/bin/env python3
"""从 Wealthfolio 导出基线和美股收盘行情生成本地持仓看板。"""

from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
from datetime import date, datetime, timedelta
from decimal import Decimal
import fcntl
import hashlib
import html
import json
import math
from pathlib import Path
import re
import sys
from typing import Any
from zoneinfo import ZoneInfo

from portfolio_accounting import BROKERS, compute_account_view, historical_fx_lookup, number, split_factor
from portfolio_ledger import load_portfolio_events
from portfolio_market import BENCHMARK_SYMBOLS, is_session, load_market_snapshot
from tradingview_sync import atomic_write_text
from wealthfolio_export import wealthfolio_account_totals


ROOT = Path(__file__).resolve().parent.parent
STATE_PATH = ROOT / "data" / "state" / "sync_state.json"
CACHE_PATH = ROOT / "data" / "cache" / "market_prices.json"
PORTFOLIO_DIR = ROOT / "portfolio"
VENDOR_LWC_PATH = PORTFOLIO_DIR / "vendor" / "lightweight-charts.standalone.production.js"
VENDOR_SHA256 = "c0992580867c4912cc9385b3c2728315bcc1a76c7f1087dca908430fccdf31d7"
OUTPUT_HTML_PATH = PORTFOLIO_DIR / "index.html"
TEMPLATE_TOKEN = re.compile(r"@@([A-Z_]+)@@")
BEIJING_TZ = ZoneInfo("Asia/Shanghai")


def format_beijing_time(value: str) -> str:
    text = (value or "").strip()
    if not text:
        return ""
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return text
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=BEIJING_TZ)
    else:
        dt = dt.astimezone(BEIJING_TZ)
    return f"{dt.strftime('%Y-%m-%d %H:%M:%S')} (北京时间)"


def load_sync_state(path: Path = STATE_PATH) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"找不到账本文件：{path}，请先运行 scripts/tradingview_sync.py")
    return json.loads(path.read_text(encoding="utf-8"))


DEFAULT_FX_RATES = {"USD": 1.0, "CNH": 0.1498, "HKD": 1 / 7.8}


def _ledger_dates(state: dict[str, Any], as_of: str) -> dict[str, dict[str, str]]:
    metadata = {}
    rows = state["wealthfolio_exported_rows"]
    for broker in BROKERS:
        dates = [row["date"][:10] for row in rows.get(broker, [])]
        last = max(dates, default="")
        reports = [r for r in state.get("reports", {}).values() if r.get("broker") == broker and r.get("coverage")]
        coverage = max((r["coverage"][-1] for r in reports), default="")
        metadata[broker] = {"coverageEnd": coverage, "lastActivity": last, "asOf": as_of}
    return metadata


def _verify_trade_price_basis(events: dict, prices: dict, as_of: str) -> None:
    quotes = {sym: {bar["time"]: bar for bar in bars} for sym, bars in prices.items()}
    for broker, rows in events.items():
        for row in rows:
            day = row["date"][:10]
            if day > as_of or row["activityType"] not in {"BUY", "SELL"}:
                continue
            symbol = row["symbol"]
            bar = quotes.get(symbol, {}).get(day)
            if bar is None:
                continue
            fill = number(row["unitPrice"])
            if fill * 3 < number(bar["low"]) or fill > number(bar["high"]) * 3:
                raise ValueError(f"{day} {broker} {symbol} 成交价与日线数量级不符，请核对拆并股后刷新行情")


def build_portfolio_payload(
    state: dict[str, Any],
    prices: dict[str, list[dict[str, Any]]],
    fx_rates: dict[str, float],
    fetched_at: str,
    *,
    trading_days: list[str] | None = None,
    events: dict[str, list[dict[str, Any]]] | None = None,
    chart_prices: dict[str, list[dict[str, Any]]] | None = None,
    splits: dict[str, dict[str, Any]] | None = None,
    dividends: dict[str, dict[str, Any]] | None = None,
    quality_flags: list[str] | None = None,
    end_fx_rates: dict[str, float] | None = None,
    fx_source: str | None = None,
    fx_as_of: str | None = None,
) -> dict[str, Any]:
    days = trading_days if trading_days is not None else sorted({bar["time"] for bars in prices.values() for bar in bars})
    if not days:
        raise ValueError("行情和日历未提供估值交易日")
    as_of = days[-1]
    events = events if events is not None else load_portfolio_events(state, check_lots=False)
    _verify_trade_price_basis(events, prices, as_of)
    reconciled_transfers = {}
    accounts = {
        key: compute_account_view(key, events, prices, fx_rates, days, splits=splits, dividends=dividends,
                                  reconciled_transfers=reconciled_transfers, end_fx_rates=end_fx_rates)
        for key in ("all", "schwab", "ibkr")
    }
    # 单券商视角汇总已在同一批次重放。将两家数量补到合并行，避免转仓合成顺序影响展示。
    quantities = {
        key: {row["id"]: row["qty"] for row in accounts[key]["holdings"]}
        for key in ("schwab", "ibkr")
    }
    for row in accounts["all"]["holdings"] + accounts["all"]["closedToday"]:
        row["schwabQty"] = quantities["schwab"].get(row["id"], 0)
        row["ibkrQty"] = quantities["ibkr"].get(row["id"], 0)
    needed = {row["id"] for account in accounts.values() for row in account["holdings"] + account["closedToday"]}
    chart_prices = chart_prices if chart_prices is not None else prices
    ledger = _ledger_dates(state, as_of)
    history_fx = historical_fx_lookup(events, fx_rates)
    closing_fx = {c: float(history_fx(c, as_of)) for c in fx_rates}
    closing_fx.update(end_fx_rates or {})
    first_port_day = min((acc["series"]["dates"][0] for acc in accounts.values() if acc["series"]["dates"]), default=as_of)
    benchmarks = {
        sym: [[bar["time"], float(bar["close"])] for bar in chart_prices[sym] if first_port_day <= bar["time"] <= as_of]
        for sym in BENCHMARK_SYMBOLS if sym in chart_prices
    }
    payload = {
        "asOfDate": as_of, "ledgerAsOf": max((entry["lastActivity"] for entry in ledger.values()), default=""),
        "fetchedAt": format_beijing_time(fetched_at), "ledgerByBroker": ledger, "qualityFlags": quality_flags or [],
        "fxRates": closing_fx, "fxSource": fx_source or "账本参考汇率", "fxAsOf": fx_as_of or as_of,
        "accounts": accounts, "benchmarks": benchmarks,
        "candles": {
            sym: [[bar[field] for field in ("time", "open", "high", "low", "close")]
                  for bar in chart_prices[sym] if bar["time"] <= as_of]
            for sym in sorted(needed & chart_prices.keys())
        },
    }
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    payload["snapshotId"] = hashlib.sha256(encoded).hexdigest()[:20]
    return payload


def render_portfolio_html(payload: dict[str, Any], vendor_lwc_path: Path = VENDOR_LWC_PATH) -> str:
    vendor = vendor_lwc_path.read_bytes()
    if hashlib.sha256(vendor).hexdigest() != VENDOR_SHA256:
        raise ValueError("离线图表脚本校验失败，请恢复仓库内固定版本")
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    as_of, fetched = payload["asOfDate"], payload["fetchedAt"] or "未知"
    fields = {
        "DATA": data, "VENDOR": vendor.decode("utf-8"),
        "CSS": (PORTFOLIO_DIR / "portfolio.css").read_text(encoding="utf-8"),
        "JS": (PORTFOLIO_DIR / "portfolio.js").read_text(encoding="utf-8"),
        "AS_OF": html.escape(as_of), "SESSION_SHORT": html.escape(as_of[5:]),
        "FETCHED_AT": html.escape(fetched),
        "CNH": f"{1 / payload['fxRates']['CNH']:.2f}", "HKD": f"{1 / payload['fxRates']['HKD']:.2f}",
    }
    template = (PORTFOLIO_DIR / "template.html").read_text(encoding="utf-8")
    return TEMPLATE_TOKEN.sub(lambda match: fields[match[1]], template)


def _valuation_inputs(events: dict[str, list[dict[str, Any]]]):
    rows = [row for broker in BROKERS for row in events.get(broker, [])]
    positions = {}
    trading_symbols: dict[str, set[str]] = {}
    first_date = min((row["date"][:10] for row in rows), default=None)
    sides = {"BUY": 1, "SELL": -1, "TRANSFER_IN": 1, "TRANSFER_OUT": -1}
    for row in rows:
        symbol, action = row["symbol"].strip(), row["activityType"]
        if not symbol or action not in sides:
            continue
        session = date.fromisoformat(row["date"][:10])
        while not is_session(session.isoformat()):
            session += timedelta(days=1)
        day = session.isoformat()
        trading_symbols.setdefault(day, set()).add(symbol)
        by_symbol = positions.setdefault(day, {})
        by_symbol[symbol] = by_symbol.get(symbol, Decimal(0)) + sides[action] * number(row["quantity"])

    def required(session: str, splits: dict[str, dict[str, Decimal]]) -> set[str]:
        quantities: dict[str, Decimal] = {}
        for day, increments in positions.items():
            if day <= session:
                for symbol, qty in increments.items():
                    factor = split_factor(splits.get(symbol, {}), day, through=session)
                    quantities[symbol] = quantities.get(symbol, Decimal(0)) + qty * factor
        return {symbol for symbol, qty in quantities.items() if qty} | trading_symbols.get(session, set())

    all_symbols = set().union(*trading_symbols.values())
    return all_symbols, first_date, required


def positive_rate(text: str) -> float:
    value = float(text)
    if not math.isfinite(value) or value <= 0 or not math.isfinite(1 / value):
        raise argparse.ArgumentTypeError("估值汇率必须是有限正数")
    return value


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="刷新美股收盘行情并生成离线持仓看板")
    parser.add_argument("--no-fetch", action="store_true", help="仅使用本地缓存")
    parser.add_argument("--dry-run", action="store_true", help="核对并预演渲染，全程无写入")
    parser.add_argument("--cnh-rate", type=positive_rate, help="指定最终估值日 CNH 到 USD 汇率")
    parser.add_argument("--hkd-rate", type=positive_rate, help="指定最终估值日 HKD 到 USD 汇率")
    parser.add_argument("--output", type=Path, help="输出 HTML 路径")
    return parser.parse_args(argv)


@contextmanager
def refresh_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def _output_path(args: argparse.Namespace) -> Path:
    output = (args.output or OUTPUT_HTML_PATH).resolve()
    reserved = {STATE_PATH.resolve(), CACHE_PATH.resolve(), CACHE_PATH.with_name(".portfolio_refresh.lock").resolve()}
    if output in reserved or output.suffix.lower() not in {".html", ".htm"}:
        raise ValueError("输出路径冲突，须指定独立的 HTML 文件，避免覆盖账本、缓存或锁")
    return output


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        output = _output_path(args)
        lock = nullcontext() if args.dry_run else refresh_lock(CACHE_PATH.with_name(".portfolio_refresh.lock"))
        with lock:
            state = load_sync_state()
            # 分拆后的批次由合并视角按真实股本重放，随后供两个分账户使用。
            events = load_portfolio_events(state, check_lots=False)
            symbols, first_date, required = _valuation_inputs(events)
            active = set().union(*(wealthfolio_account_totals(rows)["positions"].keys() for rows in events.values()))
            market = load_market_snapshot(
                symbols, cache_path=CACHE_PATH, fetch=not args.no_fetch, dry_run=args.dry_run,
                active_symbols=active, first_date=first_date, required_symbols=required,
                benchmark_symbols=BENCHMARK_SYMBOLS, fetch_fx=True,
            )
            end_rates = dict(market.fx_rates)
            fx_source = "Yahoo CNH=X" if "CNH" in market.fx_rates else "账本参考汇率"
            fx_as_of = market.fx_as_of
            for c, rate in (("CNH", args.cnh_rate), ("HKD", args.hkd_rate)):
                if rate is not None:
                    end_rates[c] = rate
                    if c == "CNH":
                        fx_source = "命令行指定"
            payload = build_portfolio_payload(
                state, market.prices, DEFAULT_FX_RATES, market.fetched_at, trading_days=market.trading_days,
                events=events, chart_prices=market.chart_prices, splits=market.splits, dividends=market.dividends,
                quality_flags=market.quality_flags, end_fx_rates=end_rates, fx_source=fx_source, fx_as_of=fx_as_of,
            )
            result = render_portfolio_html(payload)
            if not args.dry_run:
                if not args.no_fetch:
                    market.cache_payload["snapshot_id"] = payload["snapshotId"]
                    atomic_write_text(CACHE_PATH, json.dumps(market.cache_payload, ensure_ascii=False, allow_nan=False))
                atomic_write_text(output, result)
        print(f"美东收盘 {payload['asOfDate']} · 行情更新 {payload['fetchedAt'] or '未知'}")
        for key, label in (("all", "合并"), ("schwab", "嘉信"), ("ibkr", "盈透")):
            view = payload["accounts"][key]
            day = "—" if view["dayPnl"] is None else f"{view['dayPnl']:+,.2f}"
            print(f"{label} | 组合价值 ${view['totalValue']:,.2f} · 当日 {day} · 总收益 {view['totalReturn']:+,.2f}"
                  + (f" · 待纳入 {view['pendingEvents']} 条" if view["pendingEvents"] else ""))
        for flag in payload["qualityFlags"]:
            print(f"[提示] {flag}", file=sys.stderr)
        print("无写入检查完成。" if args.dry_run else f"已生成看板：{output}")
        return 0
    except (OSError, TypeError, ValueError, RuntimeError, KeyError, ArithmeticError) as exc:
        print(f"持仓看板生成失败：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
