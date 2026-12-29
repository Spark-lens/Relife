import io
import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import portfolio_market as market


def et(value):
    return datetime.fromisoformat(value).replace(tzinfo=ZoneInfo("America/New_York"))


def bar(day, value=1):
    return dict(time=day, open=value, high=value, low=value, close=value)


class MarketTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "market.json"
        self.now = et("2026-12-17T10:00")

    def load(self, symbols, **kwargs):
        return market.load_market_snapshot(symbols, cache_path=self.path, now=self.now, **kwargs)

    def write(self, symbols, **extra):
        self.path.write_text(json.dumps(dict(symbols=symbols, **extra)))

    def test_calendar(self):
        for at, expected in [
            ("2026-11-27T12:59", "2026-11-25"),
            ("2026-11-27T13:00", "2026-11-27"),
            ("2026-07-03T17:00", "2026-07-02"),
            ("2025-01-09T17:00", "2025-01-08"),
            ("2026-12-17T10:00", "2026-12-16"),
        ]:
            self.assertEqual(market.latest_completed_session(et(at)), expected)
        with self.assertRaisesRegex(ValueError, "日历"):
            market.latest_completed_session(et("2029-01-01"))
        self.assertEqual(self.load([], fetch=False).as_of_date, "2026-12-16")

    def test_common_close_intraday_unrelated_and_dynamic_coverage(self):
        self.write({"A": [bar("2026-12-15"), bar("2026-12-16"), bar("2026-12-17")],
                    "B": [bar("2026-12-15")], "unused": [bar("2026-12-16")]})
        snap = self.load(["A", "B"], fetch=False)
        self.assertEqual(snap.as_of_date, "2026-12-15")
        self.assertEqual(snap.chart_prices["A"], [bar("2026-12-15")])
        self.assertNotIn("unused", snap.prices)
        self.assertIn("B", "".join(snap.quality_flags))
        self.assertEqual(self.load(["A", "B"], fetch=False, required_symbols=lambda day, splits: {"A"}).as_of_date,
                         "2026-12-16")
        self.assertNotIn(bar("2026-12-17"), snap.cache_payload["symbols"]["A"])

    def test_legacy_intraday_not_promoted_after_close(self):
        self.write({"A": [bar("2026-12-15"), bar("2026-12-16")]}, fetched_at="2026-12-16T10:00:00-05:00")
        self.assertEqual(self.load(["A"], fetch=False).as_of_date, "2026-12-15")

    def test_soxs_legacy_and_failed_fetch_preserve_real_time(self):
        self.write({"SOXS": [bar("2026-06-03", 49.1), bar("2026-12-16")]}, fetched_at="2026-12-17 15:49")
        before = self.path.read_bytes()
        with patch.object(market, "_download", side_effect=RuntimeError("断网")):
            snap = self.load(["SOXS"])
        self.assertEqual(snap.prices["SOXS"][0]["close"] * 7, Decimal("34.37"))
        self.assertEqual(snap.chart_prices["SOXS"][0]["close"], 49.1)
        self.assertEqual(snap.fetched_at, "2026-12-17T15:49:00+08:00")
        self.assertEqual(self.path.read_bytes(), before)
        self.assertIn("断网", "".join(snap.quality_flags))

    def test_incremental_overlap_repair_and_closed_skip(self):
        days = ["2026-12-14", "2026-12-15", "2026-12-16"]
        initial = market.Quotes([bar(d) for d in days], {}, {})
        with patch.object(market, "_download", return_value=initial) as fetch:
            snap = self.load(["A", "B"], first_date=days[0])
            self.assertEqual(fetch.call_count, 2)
        self.path.write_text(json.dumps(snap.cache_payload))
        with patch.object(market, "_download", return_value=market.Quotes([bar(days[-1], 2)], {}, {})) as fetch:
            snap = self.load(["A", "B"], first_date=days[0], active_symbols={"A"})
            self.assertEqual(fetch.call_count, 1)
            self.assertEqual(snap.chart_prices["A"], [bar(d) for d in days[:-1]] + [bar(days[-1], 2)])
        split = market.Quotes([bar(d, 10) for d in days], {days[-1]: Decimal("0.1")}, {})
        with patch.object(market, "_download", return_value=split) as fetch:
            snap = self.load(["A"], first_date=days[0])
            self.assertEqual(fetch.call_count, 2)
            self.assertEqual(snap.prices["A"][0]["close"], 1)

    def test_missing_required_symbol(self):
        with self.assertRaisesRegex(RuntimeError, "A.*--no-fetch"):
            self.load(["A"], fetch=False)

    def test_yahoo_events_and_invalid_ratio(self):
        ts = int(et("2026-12-16T09:30").timestamp())
        node = {"timestamp": [ts], "indicators": {"quote": [{k: [7] for k in ("open","high","low","close")}]},
                "events": {"splits": {"s": {"date": ts, "numerator": 1, "denominator": 10}},
                           "dividends": {"d": {"date": ts, "amount": 0.3}}}}
        quotes = market._parse_yahoo("A", node, "2026-12-16")
        self.assertEqual(quotes.splits, {"2026-12-16": Decimal("0.1")})
        self.assertEqual(quotes.dividends, {"2026-12-16": Decimal("0.3")})
        node["events"]["splits"]["s"]["denominator"] = 0
        with self.assertRaisesRegex(ValueError, "A.*2026-12-16"):
            market._parse_yahoo("A", node, "2026-12-16")

    def test_cold_cache_preserves_history_when_latest_daily_and_intraday_bars_are_unusable(self):
        previous, latest = "2026-12-15", "2026-12-16"
        symbol = "BRK-B"
        node = {
            "meta": {"symbol": symbol, "regularMarketPrice": 10.5,
                     "regularMarketTime": int(et(f"{latest}T16:00").timestamp())},
            "timestamp": [int(et(f"{day}T09:30").timestamp()) for day in (previous, latest)],
            "indicators": {"quote": [{"open": [10, 10], "high": [10, 11],
                                      "low": [10, 10.1], "close": [10, None]}]},
        }
        def serve(request, **kwargs):
            if "interval=5m" in request.full_url:
                return io.BytesIO(json.dumps({"chart": {"result": [dict(node, timestamp=[])]}}).encode())
            return io.BytesIO(json.dumps({"chart": {"result": [node]}}).encode())

        with patch.object(market, "urlopen", side_effect=serve):
            snap = self.load([symbol], first_date=previous)
            self.assertEqual(snap.as_of_date, previous)
            self.assertEqual(snap.chart_prices[symbol], [bar(previous, 10)])

    def test_complete_early_close_intraday_bars_fill_daily_gap(self):
        self.now = et("2026-11-27T14:00")
        previous, latest = "2026-11-25", "2026-11-27"
        start = et(f"{latest}T09:30")
        timestamps = [int((start + timedelta(minutes=5*i)).timestamp()) for i in range(42)]
        intraday = {
            "timestamp": timestamps,
            "meta": {"symbol": "A", "currency": "USD", "regularMarketPrice": 12,
                     "regularMarketTime": int(et(f"{latest}T13:00").timestamp())},
            "indicators": {"quote": [{"open": [10]*42, "high": [11]*42,
                                      "low": [9]*42, "close": [10]*42}]},
        }
        with patch.object(market, "_download", return_value=market.Quotes([bar(previous, 10)], {}, {})), patch.object(
            market, "urlopen", side_effect=lambda *a, **k: io.BytesIO(
                json.dumps({"chart": {"result": [intraday]}}).encode()
            )
        ):
            snap = self.load(["A"], first_date=previous)
            self.assertEqual(snap.as_of_date, latest)
            self.assertEqual(snap.chart_prices["A"][-1], dict(time=latest, open=10, high=12, low=9, close=12))
            self.assertIn("5 分钟", "".join(snap.quality_flags))
            intraday["timestamp"] = timestamps[1:]
            self.assertEqual(self.load(["A"], first_date=previous).as_of_date, previous)

    def test_next_day_is_incremental_and_historical_gap_forces_backfill(self):
        old = ["2026-12-14", "2026-12-15"]
        self.write({"A": [bar(d) for d in old]}, schema_version=2, verified_symbols=["A"])
        with patch.object(market, "_download", return_value=market.Quotes([bar("2026-12-16")], {}, {})) as fetch:
            snap = self.load(["A"], first_date=old[0])
            self.assertEqual(snap.as_of_date, "2026-12-16")
            self.assertEqual(fetch.call_args.args[1], "2026-12-05")
        full = market.Quotes([bar(d) for d in ["2026-12-11"] + old + ["2026-12-16"]], {}, {})
        with patch.object(market, "_download", return_value=full) as fetch:
            self.load(["A"], first_date="2026-12-11")
            self.assertLess(fetch.call_args.args[1], "2026-12-01")

    def test_ticker_with_no_cache_cannot_silently_remove_entire_account(self):
        with self.assertRaisesRegex(RuntimeError, "A.*--no-fetch"):
            self.load(["A"], first_date="2026-12-14", fetch=False,
                      required_symbols=lambda day, splits: {"A"} if day >= "2026-12-15" else set())

    def test_suspicious_adjusted_jump(self):
        self.write({"A": [bar("2026-12-15", 1), bar("2026-12-16", 10)]})
        with self.assertRaisesRegex(RuntimeError, "A.*2026-12-16.*--no-fetch"):
            self.load(["A"], fetch=False)

    def test_bad_split_cannot_enter_cache(self):
        self.write({"A": [bar("2026-12-15", 1), bar("2026-12-16", 1)]},
                   splits={"A": {"2026-12-13": "0.1"}})
        with self.assertRaisesRegex(RuntimeError, "A.*2026-12-13"):
            self.load(["A"], fetch=False)

    def test_adjacent_historical_bars_rebased_on_reactivation(self):
        self.write({"A": [bar("2026-12-14", 2), bar("2026-12-15", 2)]},
                   schema_version=2, verified_symbols=["A"])
        split = {"2026-12-16": Decimal("0.5")}
        patch_quotes = market.Quotes([bar("2026-12-16", 4)], split, {})
        full = market.Quotes([bar(d, 4) for d in ("2026-12-14", "2026-12-15", "2026-12-16")],
                             split, {"2026-12-15": Decimal("0.8")})
        with patch.object(market, "_download", side_effect=[patch_quotes, full]) as fetch:
            snap = self.load(["A"], first_date="2026-12-14")
            self.assertEqual(fetch.call_count, 2)
            self.assertEqual(snap.dividends["A"]["2026-12-15"], Decimal("0.4"))
            self.assertEqual([b["close"] for b in snap.prices["A"]], [2, 2, 4])
            self.assertEqual([b["close"] for b in snap.chart_prices["A"]], [4, 4, 4])
        self.path.write_text(json.dumps(snap.cache_payload))
        offline = self.load(["A"], first_date="2026-12-14", fetch=False)
        self.assertEqual(offline.dividends, snap.dividends)
        self.assertEqual(offline.prices, snap.prices)

    def test_split_ratio_conflict_blocks_untrusted_prices(self):
        ts = int(et("2026-12-16T09:30").timestamp())
        node = {"timestamp": [ts], "indicators": {"quote": [{k: [7] for k in ("open","high","low","close")}]},
                "events": {"splits": {"s": {"date": ts, "numerator": 1, "denominator": 10, "splitRatio": "10:1"}}}}
        with self.assertRaisesRegex(ValueError, "A.*2026-12-16"):
            market._parse_yahoo("A", node, "2026-12-16")

    def test_partial_failure_preserves_individual_timestamp(self):
        self.write({"A": [bar("2026-12-16")], "B": [bar("2026-12-16")]},
                   schema_version=2, verified_symbols=["A", "B"], fetched_at="2026-12-16T16:30:00-05:00")
        def fake(symbol, *args):
            if symbol == "B":
                raise RuntimeError("断网")
            return market.Quotes([bar("2026-12-16", 2)], {}, {})
        with patch.object(market, "_download", side_effect=fake):
            snap = self.load(["A", "B"])
        self.assertEqual(snap.fetched_by_symbol["B"], "2026-12-16T16:30:00-05:00")
        self.assertEqual(snap.fetched_by_symbol["A"], self.now.isoformat())
        self.assertIn("B", "".join(snap.quality_flags))

    def test_post_close_null_close_uses_matching_regular_market_price(self):
        ts_open = int(et("2026-12-17T09:30").timestamp())
        ts_close = int(et("2026-12-17T16:00").timestamp())
        node = {
            "meta": {"currency": "USD", "symbol": "GOOG", "regularMarketPrice": 275.29, "regularMarketTime": ts_close},
            "timestamp": [ts_open],
            "indicators": {"quote": [{"open": [267.35], "high": [276.49], "low": [266.915], "close": [None]}]},
        }
        parsed = market._parse_yahoo("GOOG", node, "2026-12-17")
        self.assertEqual(len(parsed.bars), 1)
        self.assertEqual(parsed.bars[0]["time"], "2026-12-17")
        self.assertEqual(parsed.bars[0]["close"], 275.29)
        # 若 end_date 早于该日（例如仍在盘中回退到前一日），绝不将当日 bar 纳入
        ts_prev = int(et("2026-12-16T09:30").timestamp())
        node_intraday = {
            "meta": {"currency": "USD", "symbol": "GOOG", "regularMarketPrice": 275.29, "regularMarketTime": ts_close},
            "timestamp": [ts_prev, ts_open],
            "indicators": {"quote": [{"open": [259.88, 267.35], "high": [262.82, 276.49], "low": [255.82, 266.915], "close": [261.96, None]}]},
        }
        parsed_prev = market._parse_yahoo("GOOG", node_intraday, "2026-12-16")
        self.assertEqual([b["time"] for b in parsed_prev.bars], ["2026-12-16"])

    def test_fetch_fx_rate_parses_usd_cnh_and_rejects_inverted_rate(self):
        import io
        import json as _json
        from unittest import mock
        ts_day = int(et("2026-12-17T16:00").timestamp())
        ok_body = _json.dumps({
            "chart": {"result": [{
                "meta": {"currency": "CNH", "regularMarketPrice": 6.7101, "regularMarketTime": ts_day},
                "timestamp": [ts_day],
                "indicators": {"quote": [{"close": [6.71]}]},
            }]}
        }).encode("utf-8")

        class _Resp(io.BytesIO):
            def __enter__(self): return self
            def __exit__(self, *a): pass

        with mock.patch.object(market, "urlopen", return_value=_Resp(ok_body)):
            rate, fx_day = market.fetch_fx_rate("CNH=X", "CNH")
        self.assertAlmostEqual(rate, 1 / 6.7101, places=6)
        self.assertEqual(fx_day, "2026-12-17")

        bad_body = _json.dumps({
            "chart": {"result": [{
                "meta": {"currency": "CNH", "regularMarketPrice": 0.149, "regularMarketTime": ts_day},
                "timestamp": [ts_day],
                "indicators": {"quote": [{"close": [0.149]}]},
            }]}
        }).encode("utf-8")
        with mock.patch.object(market, "urlopen", return_value=_Resp(bad_body)), \
             mock.patch.object(market.time, "sleep"):
            with self.assertRaises(RuntimeError):
                market.fetch_fx_rate("CNH=X", "CNH")
