"""美股常规会话、Yahoo Finance 日线与按标的维护的本地缓存。所有写入由调用方发布。"""
from __future__ import annotations

import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Callable, Iterable
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
DAY = timedelta(days=1)
# https://www.nyse.com/trade/hours-calendars
# 休市日包括 2025-01-09 全国哀悼日。显式限定覆盖年份，避免假设未来休市日。
_CLOSED = {
    2021: "0101 0118 0215 0402 0531 0705 0906 1125 1224",
    2022: "0117 0221 0415 0530 0620 0704 0905 1124 1226",
    2023: "0102 0116 0220 0407 0529 0619 0704 0904 1123 1225",
    2024: "0101 0115 0219 0329 0527 0619 0704 0902 1128 1225",
    2025: "0101 0109 0120 0217 0418 0526 0619 0704 0901 1127 1225",
    2026: "0101 0119 0216 0403 0525 0619 0703 0907 1126 1225",
    2027: "0101 0118 0215 0326 0531 0618 0705 0906 1125 1224",
    2028: "0117 0221 0414 0529 0619 0704 0904 1123 1225",
}
_EARLY = set("""
2021-11-26 2022-11-25 2023-07-03 2023-11-24 2024-07-03 2024-11-29 2024-12-24
2025-07-03 2025-11-28 2025-12-24 2026-11-27 2026-12-24 2027-11-26 2028-07-03 2028-11-24
""".split())
# 仅用于旧版无公司行动缓存，按新股数 / 旧股数记录。
# https://infomemo.theocc.com/infomemos?number=58364
# https://www.direxion.com/press-release/direxion-to-split-nine-etfs
_VERIFIED = {"SOXS": {"2026-03-05": Decimal("0.05"), "2026-07-15": Decimal("0.1")}}
_FIELDS = ("open", "high", "low", "close")
BENCHMARK_SYMBOLS = ("SPY", "QQQ")


def is_session(day: str) -> bool:
    d = date.fromisoformat(day)
    if d.year not in _CLOSED:
        raise ValueError(f"NYSE 交易日历仅覆盖 2021–2028 年，请更新日历后再处理 {day}")
    return d.weekday() < 5 and d.strftime("%m%d") not in _CLOSED[d.year].split()


def latest_completed_session(now: datetime | None = None) -> str:
    now = now or datetime.now(ET)
    if now.utcoffset() is None:
        raise ValueError("判断收盘时间需要带时区的时间")
    local = now.astimezone(ET)
    d = local.date()
    while True:
        day = d.isoformat()
        if is_session(day) and (d < local.date() or local.hour >= (13 if day in _EARLY else 16)):
            return day
        d -= DAY


def _sessions(first: str, last: str) -> list[str]:
    start, stop = date.fromisoformat(first), date.fromisoformat(last)
    result = []
    while start <= stop:
        if is_session(start.isoformat()):
            result.append(start.isoformat())
        start += DAY
    return result


def split_factor(splits_for_symbol: dict[str, Decimal], day: str) -> Decimal:
    return math.prod((ratio for ex, ratio in splits_for_symbol.items() if ex > day), start=Decimal(1))


@dataclass
class Quotes:
    bars: list[dict]
    splits: dict[str, Decimal]
    dividends: dict[str, Decimal]


@dataclass
class MarketSnapshot:
    as_of_date: str
    trading_days: list[str]
    prices: dict[str, list[dict]]
    chart_prices: dict[str, list[dict]]
    splits: dict[str, dict[str, Decimal]]
    dividends: dict[str, dict[str, Decimal]]
    fetched_at: str
    fetched_by_symbol: dict[str, str]
    latest_session: str
    quality_flags: list[str]
    cache_payload: dict
    fx_rates: dict[str, float] = field(default_factory=dict)
    fx_as_of: str | None = None


def _valid_ohlc(values):
    return (all(math.isfinite(v) and v > 0 for v in values.values())
            and values["low"] == min(values.values())
            and values["high"] == max(values.values()))


def _bars(symbol, rows, through):
    by_date = {}
    for row in rows:
        day = row["time"]
        if day > through or not is_session(day):
            continue
        values = {k: float(row[k]) for k in _FIELDS}
        if not _valid_ohlc(values):
            raise ValueError(f"{symbol} {day} 的开高低收价格异常")
        by_date[day] = dict(time=day, **values)
    bars = [by_date[d] for d in sorted(by_date)]
    for prev, curr in zip(bars, bars[1:]):
        ratio = curr["open"] / prev["close"]
        if (ratio >= 5 or ratio <= 0.2) and len(_sessions(prev["time"], curr["time"])) == 2:
            raise ValueError(f"{symbol} {curr['time']} 图表报价跳变，无法核实拆并股口径")
    return bars


def _positive(value, symbol, day):
    number = Decimal(str(value))
    if not number.is_finite() or number <= 0:
        raise ValueError(f"{symbol} {day} 公司行动数值无效")
    return number


def _parse_yahoo(symbol, node, end_date):
    meta = node.get("meta", {})
    if meta.get("currency", "USD") != "USD" or meta.get("symbol", symbol).upper() != symbol.upper():
        raise ValueError(f"{symbol} 返回的代码或美元计价货币不匹配")
    def local_day(ts):
        return datetime.fromtimestamp(ts, ET).date().isoformat()

    quote_data = node["indicators"]["quote"][0]
    rm_price = meta.get("regularMarketPrice")
    rm_time = meta.get("regularMarketTime")
    rm_day = local_day(rm_time) if rm_time is not None else None
    rows = []
    for i, ts in enumerate(node["timestamp"]):
        day = local_day(ts)
        values = {k: quote_data[k][i] for k in _FIELDS}
        if values["close"] is None and day == end_date and rm_day == day and rm_price is not None:
            values["close"] = rm_price
            if values["high"] is not None:
                values["high"] = max(values["high"], rm_price)
            if values["low"] is not None:
                values["low"] = min(values["low"], rm_price)
        if None not in values.values():
            values = {k: round(v, 4) for k, v in values.items()}
            if day == end_date and not _valid_ohlc(values):
                continue
            rows.append(dict(time=day, **values))
    bars = _bars(symbol, rows, end_date)
    if not bars:
        raise ValueError(f"{symbol} 未返回截至 {end_date} 的完整日线")
    events = node.get("events") or {}
    splits, dividends = {}, {}
    for event in events.get("splits", {}).values():
        day = local_day(event["date"])
        numerator = _positive(event["numerator"], symbol, day)
        denominator = _positive(event["denominator"], symbol, day)
        ratio = numerator / denominator
        if event.get("splitRatio"):
            new, sep, old = event["splitRatio"].partition(":")
            if not sep or _positive(new, symbol, day) / _positive(old, symbol, day) != ratio:
                raise ValueError(f"{symbol} {day} 拆并股数字与比例不匹配")
        if not is_session(day) or ratio == 1 or splits.get(day, ratio) != ratio:
            raise ValueError(f"{symbol} {day} 拆并股因子冲突或日期无效")
        splits[day] = ratio
    for event in events.get("dividends", {}).values():
        day = local_day(event["date"])
        if day <= end_date:
            dividends[day] = dividends.get(day, Decimal(0)) + _positive(event["amount"], symbol, day)
    return Quotes(bars, splits, dividends)


def _download(symbol: str, start_date: str, end_date: str) -> Quotes:
    def midnight(day):
        return int(datetime.combine(day, datetime.min.time(), ET).timestamp())

    params = urlencode({
        "period1": midnight(date.fromisoformat(start_date)),
        "period2": midnight(date.fromisoformat(end_date) + DAY),
        "interval": "1d", "events": "div,splits", "includeAdjustedClose": "false",
    })
    for attempt, host in enumerate(("query1", "query2", "query1", "query2")):
        url = f"https://{host}.finance.yahoo.com/v8/finance/chart/{quote(symbol, safe='')}?{params}"
        try:
            req = Request(url, headers={"User-Agent": "Mozilla/5.0", "Connection": "close"})
            with urlopen(req, timeout=15) as response:
                chart = json.load(response)["chart"]
            if not chart.get("result"):
                raise ValueError(chart.get("error") or "无完整日线")
            return _parse_yahoo(symbol, chart["result"][0], end_date)
        except (OSError, ValueError, KeyError, IndexError, TypeError, ArithmeticError) as exc:
            failure = exc
            if attempt < 3:
                time.sleep(0.8 * (attempt + 1))
    raise RuntimeError(f"Yahoo Finance 拉取 {symbol}（{start_date} 至 {end_date}）失败：{failure}") from failure


def _download_yahoo_intraday_bar(symbol: str, day: str) -> dict:
    params = urlencode({"range": "5d", "interval": "5m", "includePrePost": "false"})
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{quote(symbol, safe='')}?{params}"
    request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(request, timeout=15) as response:
        node = json.load(response)["chart"]["result"][0]

    trading_day = date.fromisoformat(day)
    opening = datetime.combine(trading_day, datetime.min.time(), ET) + timedelta(hours=9, minutes=30)
    closing = opening.replace(hour=13 if day in _EARLY else 16, minute=0)
    step = timedelta(minutes=5)
    count = (closing - opening) // step
    expected = {int((opening + i * step).timestamp()) for i in range(count)}
    quote_data = node["indicators"]["quote"][0]
    bars = {}
    for i, stamp in enumerate(node["timestamp"]):
        if stamp in expected:
            row = {k: float(quote_data[k][i]) for k in _FIELDS}
            if stamp in bars or not _valid_ohlc(row):
                raise ValueError("常规交易时段 5 分钟行情异常")
            bars[stamp] = row
    if bars.keys() != expected:
        raise ValueError("常规交易时段 5 分钟行情不完整")

    meta = node["meta"]
    if meta["symbol"].upper() != symbol.upper() or meta["currency"] != "USD":
        raise ValueError("返回的证券代码或计价货币不匹配")
    close = float(meta["regularMarketPrice"])
    quoted_at = datetime.fromtimestamp(meta["regularMarketTime"], ET)
    if not closing <= quoted_at <= closing + step or not math.isfinite(close) or close <= 0:
        raise ValueError("没有匹配目标交易日的常规收盘价")
    return dict(time=day, open=bars[min(expected)]["open"], close=close,
                high=max(close, max(b["high"] for b in bars.values())),
                low=min(close, min(b["low"] for b in bars.values())))


def fetch_fx_rate(pair: str = "CNH=X", expected_currency: str = "CNH") -> tuple[float, str]:
    """从 Yahoo Finance 获取 USD 兑目标外币的最新汇率，并返回 (1 外币 = x USD, 日期)。"""
    for attempt, host in enumerate(("query1", "query2", "query1", "query2")):
        url = f"https://{host}.finance.yahoo.com/v8/finance/chart/{quote(pair, safe='')}?range=5d&interval=1d"
        try:
            req = Request(url, headers={"User-Agent": "Mozilla/5.0", "Connection": "close"})
            with urlopen(req, timeout=15) as response:
                chart = json.load(response)["chart"]
            if not chart.get("result"):
                raise ValueError(chart.get("error") or "无汇率数据")
            node = chart["result"][0]
            meta = node.get("meta", {})
            if expected_currency and meta.get("currency", "").upper() != expected_currency.upper():
                raise ValueError(f"{pair} 返回币种 {meta.get('currency')} 与预期 {expected_currency} 不符")
            ts_list = node.get("timestamp") or []
            closes = (node.get("indicators", {}).get("quote") or [{}])[0].get("close") or []
            usd_to_ccy = None
            fx_day = None
            for ts, val in reversed(list(zip(ts_list, closes))):
                if val is not None and math.isfinite(float(val)) and float(val) > 0:
                    usd_to_ccy = float(val)
                    fx_day = datetime.fromtimestamp(ts, ET).date().isoformat()
                    break
            rm_price = meta.get("regularMarketPrice")
            rm_time = meta.get("regularMarketTime")
            if rm_price is not None and math.isfinite(float(rm_price)) and float(rm_price) > 0:
                rm_day = datetime.fromtimestamp(rm_time, ET).date().isoformat() if rm_time else fx_day
                if usd_to_ccy is None or (rm_day and (fx_day is None or rm_day >= fx_day)):
                    usd_to_ccy = float(rm_price)
                    fx_day = rm_day or fx_day
            if usd_to_ccy is None or not (4.0 <= usd_to_ccy <= 12.0):
                raise ValueError(f"{pair} 汇率数值超出合理范围：{usd_to_ccy}")
            return round(1.0 / usd_to_ccy, 8), fx_day or ""
        except (OSError, ValueError, KeyError, IndexError, TypeError, ArithmeticError) as exc:
            failure = exc
            if attempt < 3:
                time.sleep(0.8 * (attempt + 1))
    raise RuntimeError(f"Yahoo Finance 拉取汇率 {pair} 失败：{failure}") from failure


def _cached(symbol, cache, latest):
    stamp = cache.get("fetched_by_symbol", {}).get(symbol, cache.get("fetched_at", ""))
    through = latest
    if stamp:
        dt = datetime.fromisoformat(stamp)
        if dt.tzinfo is None:  # 旧版使用本机上海时间
            dt = dt.replace(tzinfo=ZoneInfo("Asia/Shanghai"))
        stamp = dt.isoformat()
        through = min(latest, latest_completed_session(dt))
    bars = _bars(symbol, cache.get("symbols", {}).get(symbol, []), through)
    def actions(key):
        return {d: _positive(v, symbol, d) for d, v in cache.get(key, {}).get(symbol, {}).items()}
    splits = actions("splits")
    for day, ratio in splits.items():
        if not is_session(day) or ratio == 1:
            raise ValueError(f"{symbol} {day} 拆并股日期或比例无效")
    if bars:
        for d, ratio in _VERIFIED.get(symbol, {}).items():
            if bars[0]["time"] < d <= bars[-1]["time"]:
                if splits.get(d, ratio) != ratio:
                    raise ValueError(f"{symbol} {d} 并股比例与公告冲突")
                splits[d] = ratio
    return Quotes(bars, splits, actions("dividends")), stamp


def _refresh(symbol, old, verified, active, required, first, latest):
    known = {b["time"] for b in old.bars}
    # 新会话在增量请求中获取，只有历史覆盖缺口才需要全量回补。
    full = not verified or not known or any(d <= max(known) for d in required - known)
    if not full and not active and required <= known:
        return None
    # 取至少五年预热指标。增量窗口允许补齐最近几日的修订。
    warmup = (date.fromisoformat(latest) - timedelta(days=5 * 366)).isoformat()
    start = max("2021-01-01", min(first, warmup))
    if known:
        start = min(start, min(known))
    if not full:
        overlap = (date.fromisoformat(max(known)) - timedelta(days=10)).isoformat()
        patch = _download(symbol, overlap, latest)
        previous = {d: v for d, v in old.splits.items() if d >= overlap}
        if patch.splits == previous:
            return Quotes(_bars(symbol, old.bars + patch.bars, latest), old.splits,
                          {**old.dividends, **patch.dividends})
        # 拆股影响重叠窗口之前的全部图表价格，不能直接拼接。
    fresh = _download(symbol, start, latest)
    if (required & known) - {b["time"] for b in fresh.bars}:
        raise ValueError(f"{symbol} 回补丢失已缓存持有日，保留原行情")
    for d, ratio in _VERIFIED.get(symbol, {}).items():
        if fresh.bars[0]["time"] < d <= fresh.bars[-1]["time"] and fresh.splits.get(d) != ratio:
            raise ValueError(f"{symbol} {d} 并股数据与公告不符")
    return fresh


def load_market_snapshot(
    symbols: Iterable[str], *, cache_path: Path, now: datetime | None = None,
    fetch: bool = True, active_symbols: set[str] | None = None, first_date: str | None = None,
    required_symbols: Callable[[str, dict[str, dict[str, Decimal]]], set[str]] | None = None, dry_run: bool = False,
    benchmark_symbols: Iterable[str] = (), fetch_fx: bool = False,
) -> MarketSnapshot:
    """只构建快照。调用方在估值及渲染均成功后原子发布 cache_payload。"""
    now = now or datetime.now(ET)
    latest = latest_completed_session(now)
    benchmarks = sorted(set(benchmark_symbols))
    symbols = sorted(set(symbols) | set(benchmarks))
    active = set(symbols) if active_symbols is None else (set(active_symbols) | set(benchmarks))
    flags = []
    cache_path = Path(cache_path)
    try:
        cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
        if not isinstance(cache, dict) or not isinstance(cache.get("symbols", {}), dict):
            raise ValueError("行情缓存格式无效")
    except (OSError, ValueError) as exc:
        if not fetch:
            raise RuntimeError(f"无法读取行情缓存，请去掉 --no-fetch 联网刷新：{exc}") from exc
        flags.append("原行情缓存无法读取，重新拉取")
        cache = {}

    quotes, stamps = {}, {}
    fetched_symbols = set()
    verified = set(cache.get("verified_symbols", [])) if cache.get("schema_version") == 2 else set()
    for symbol in symbols:
        try:
            quotes[symbol], stamps[symbol] = _cached(symbol, cache, latest)
        except (KeyError, ValueError, TypeError, ArithmeticError, AttributeError) as exc:
            if not fetch:
                raise RuntimeError(f"{symbol} 缓存异常：{exc}，请去掉 --no-fetch 联网刷新") from exc
            verified.discard(symbol)
            flags.append(f"{symbol} 缓存异常，重新拉取：{exc}")
            quotes[symbol], stamps[symbol] = Quotes([], {}, {}), ""

    first = first_date or min((q.bars[0]["time"] for q in quotes.values() if q.bars), default=latest)
    days = _sessions(min(first, latest), latest)
    def coverage_by_day():
        actions = {s: q.splits for s, q in quotes.items()}
        return {d: required_symbols(d, actions) if required_symbols else active for d in days}

    required = coverage_by_day()
    if fetch and symbols:
        with ThreadPoolExecutor(max_workers=4) as pool:
            tasks = {}
            for symbol in symbols:
                coverage = {d for d in days if symbol in required[d]}
                tasks[symbol] = pool.submit(_refresh, symbol, quotes[symbol], symbol in verified,
                                            symbol in active, coverage, first, latest)
            for symbol, task in tasks.items():
                try:
                    refreshed = task.result()
                except (RuntimeError, ValueError, OSError) as exc:
                    flags.append(f"{symbol} 刷新失败，沿用缓存：{exc}")
                    continue
                if refreshed is not None:
                    quotes[symbol] = refreshed
                    stamps[symbol] = now.isoformat(timespec="seconds")
                    verified.add(symbol)
                    fetched_symbols.add(symbol)

    required = coverage_by_day()

    for symbol in sorted(required[latest] & fetched_symbols):
        current = quotes[symbol]
        if not current.bars or current.bars[-1]["time"] == latest:
            continue
        try:
            row = _download_yahoo_intraday_bar(symbol, latest)
            # Yahoo 日线按最新股本调整，盘中报价使用当日价格。
            factor = split_factor(current.splits, latest)
            row.update({k: float(Decimal(str(row[k])) / factor) for k in _FIELDS})
            quotes[symbol] = Quotes(_bars(symbol, current.bars + [row], latest),
                                    current.splits, current.dividends)
        except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError, ArithmeticError) as exc:
            flags.append(f"{symbol} Yahoo Finance 5 分钟行情补取失败：{exc}")
        else:
            flags.append(f"{symbol} {latest} 日线由 Yahoo Finance 5 分钟行情补齐")

    legacy = [s for s in symbols if s not in verified and quotes[s].bars]
    if legacy:
        note = "，已补入公告核实的 SOXS 并股" if "SOXS" in legacy and quotes["SOXS"].splits else ""
        flags.append(f"{len(legacy)} 个标的旧缓存缺少完整公司行动记录{note}，请去掉 --no-fetch 联网补齐")
    available = {s: {b["time"] for b in q.bars} for s, q in quotes.items()}
    absent_series = sorted(s for s in set().union(*required.values()) if not available.get(s))
    if absent_series:
        detail = "；".join(flags) if fetch else "请去掉 --no-fetch 联网刷新"
        message = f"{latest} 缺少 {', '.join(absent_series)} 的行情"
        raise RuntimeError(f"{message}：{detail}" if detail else message)
    missing = {}
    for day in reversed(days):
        absent = sorted(s for s in required[day] if day not in available.get(s, set()))
        if not absent:
            break
        missing[day] = absent
    else:
        detail = ", ".join(missing[latest])
        raise RuntimeError(f"{latest} 缺少 {detail} 的共同收盘行情，请去掉 --no-fetch 联网刷新")
    if missing:
        flags.append(f"{latest} 缺少 {', '.join(missing[latest])} 的完整行情，回退至共同收盘日 {day}")
    as_of = day
    if first_date is None:
        first = min((q.bars[0]["time"] for q in quotes.values() if q.bars), default=as_of)
    trading_days = _sessions(min(first, as_of), as_of)
    prices, chart_prices, dividends = {}, {}, {}
    for s, q in quotes.items():
        chart_prices[s] = [b for b in q.bars if b["time"] <= as_of]
        prices[s] = []
        for b in chart_prices[s]:
            factor = split_factor(q.splits, b["time"])
            prices[s].append(dict(time=b["time"], **{k: Decimal(str(b[k])) * factor for k in _FIELDS}))
        dividends[s] = {d: amount * split_factor(q.splits, d) for d, amount in q.dividends.items() if d <= as_of}
    fx_rates: dict[str, float] = {}
    fx_as_of: str | None = None
    cached_fx = cache.get("fx_rates")
    if isinstance(cached_fx, dict):
        for ccy, rate in cached_fx.items():
            try:
                val = float(rate)
                if math.isfinite(val) and val > 0:
                    fx_rates[ccy] = val
            except (TypeError, ValueError):
                continue
        if isinstance(cache.get("fx_as_of"), str) and cache.get("fx_as_of"):
            fx_as_of = cache["fx_as_of"]
    if fetch and fetch_fx:
        try:
            cnh_to_usd, fx_day = fetch_fx_rate("CNH=X", "CNH")
            fx_rates["CNH"] = cnh_to_usd
            fx_as_of = fx_day or latest
        except (RuntimeError, ValueError, OSError) as exc:
            flags.append(f"汇率 CNH=X 刷新失败，沿用缓存或账本参考汇率：{exc}")

    fetched_at = max(filter(None, stamps.values()), key=datetime.fromisoformat, default="")
    payload = {
        "schema_version": 2, "source": "Yahoo Finance", "fetched_at": fetched_at,
        "fetched_by_symbol": stamps, "verified_symbols": sorted(verified.intersection(symbols)),
        "symbols": {s: q.bars for s, q in quotes.items()},
        "splits": {s: {d: str(v) for d, v in q.splits.items()} for s, q in quotes.items()},
        "dividends": {s: {d: str(v) for d, v in q.dividends.items()} for s, q in quotes.items()},
    }
    if fx_rates:
        payload["fx_rates"] = fx_rates
        if fx_as_of:
            payload["fx_as_of"] = fx_as_of
    return MarketSnapshot(as_of, trading_days, prices, chart_prices, {s: q.splits for s, q in quotes.items()},
                          dividends, fetched_at, stamps, latest, flags, payload, fx_rates, fx_as_of)
