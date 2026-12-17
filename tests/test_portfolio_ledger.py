import json
import sys
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import tradingview_sync as sync
import wealthfolio_export as wf
from portfolio_ledger import load_portfolio_events


def project(prices=("10", "30"), qty="2"):
    def trade(price, action="Buy"):
        return {"transaction": {"trade_date": "2026-11-23", "action": action, "symbol_raw": "BRKB",
                                "broker": "ibkr" if action == "Buy" else "charles_schwab",
                                "quantity": "1", "price": price, "commission": "0", "amount": price}}

    records = [trade("40", "Sell"), *(trade(price) for price in prices)]
    transfers = [{"date": "2026-11-23", "symbol_raw": "BRKB", "quantity": qty,
                  "from_broker": "ibkr", "to_broker": "charles_schwab"}]
    rows, meta = wf.build_wealthfolio_projections(records, [], transfers, [], {"BRKB": "BRK-B"})
    return {"wealthfolio_exported_rows": rows, "wealthfolio_portfolio_events": meta["portfolio_events"]}


class PortfolioLedgerTests(unittest.TestCase):
    def test_business_order_and_partial_sale(self):
        state = project()
        events = load_portfolio_events(state)
        ordered = sorted(sum(events.values(), []), key=lambda row: row["sequence"])
        self.assertEqual([e["activityType"] for e in ordered], ["BUY", "BUY", "TRANSFER_OUT", "TRANSFER_IN", "SELL"])
        self.assertEqual({e["symbol"] for e in ordered}, {"BRK-B"})
        self.assertEqual(len({e["event_id"] for e in ordered}), 5)
        out, incoming, sale = ordered[-3:]
        self.assertEqual(out["transfer_id"], incoming["transfer_id"])
        self.assertEqual(out["transfer_lots"], incoming["transfer_lots"])
        lots = incoming["transfer_lots"]
        self.assertEqual([lot["quantity"] for lot in lots], ["1", "1"])
        self.assertEqual(Decimal(sale["amount"]) - Decimal(lots[0]["unitCost"]), 30)
        self.assertEqual(Decimal(lots[1]["unitCost"]), 30)
        self.assertEqual(set(state["wealthfolio_exported_rows"]["ibkr"][0]), set(wf.WF_HEADERS))
        self.assertEqual(events, load_portfolio_events(project()))

    def test_global_sequence_preserves_normalized_input_order_within_action(self):
        records = [{"transaction": {"broker": broker, "trade_date": "2026-11-23", "action": "Buy",
                                    "quantity": "1", "price": "5", "commission": "0", "symbol_raw": "X"}}
                   for broker in ("ibkr", "charles_schwab", "ibkr")]
        _, meta = wf.build_wealthfolio_projections(records, [], [], [], {})
        events = meta["portfolio_events"]["events"]
        self.assertEqual([r["sequence"] for r in events["ibkr"]], [0, 2])

    def test_pre_merge_lot_order_survives_csv_sort_and_aggregation(self):
        state = project(("30", "10", "30"), "3")
        self.assertEqual(len(state["wealthfolio_exported_rows"]["ibkr"]), 3)
        events = load_portfolio_events(state)
        self.assertEqual([lot["unitCost"] for lot in events["ibkr"][-1]["transfer_lots"]], ["30", "10", "30"])
        for broker, rows in events.items():
            self.assertEqual(wf.wealthfolio_account_totals(rows),
                             wf.wealthfolio_account_totals(state["wealthfolio_exported_rows"][broker]))

    def test_mismatched_baseline_and_insufficient_inventory(self):
        state = project()
        state["wealthfolio_exported_rows"]["ibkr"][0]["amount"] = "999"
        with self.assertRaisesRegex(ValueError, "同步"):
            load_portfolio_events(state)
        with self.assertRaisesRegex(ValueError, "ibkr.*BRK-B.*2026-11-23"):
            load_portfolio_events(project(qty="3"))

    def test_standalone_pairs_require_consistent_two_legs(self):
        state = project(("10",), "1")
        del state["wealthfolio_portfolio_events"]
        incoming = load_portfolio_events(state)["charles_schwab"][0]
        self.assertEqual(incoming["transfer_lots"], [{"quantity": "1", "unitCost": "10"}])
        rows = state["wealthfolio_exported_rows"]["charles_schwab"]
        row = next(row for row in rows if row["activityType"] == "TRANSFER_IN")
        row["quantity"] = "2"
        with self.assertRaisesRegex(ValueError, "ibkr.*BRK-B.*2026-11-23"):
            load_portfolio_events(state)
        rows.remove(row)
        with self.assertRaisesRegex(ValueError, "ibkr.*BRK-B.*2026-11-23"):
            load_portfolio_events(state)

    def test_legacy_rebuild_from_real_sources_is_read_only(self):
        state = json.loads((ROOT / "data/state/sync_state.json").read_text())
        state.pop("wealthfolio_portfolio_events", None)
        before = json.dumps(state)
        events = load_portfolio_events(state)
        self.assertEqual(json.dumps(state), before)
        for broker, rows in events.items():
            self.assertEqual(wf.wealthfolio_account_totals(rows),
                             wf.wealthfolio_account_totals(state["wealthfolio_exported_rows"][broker]))
        state["wealthfolio_exported_rows"]["ibkr"][0]["amount"] = "999"
        with self.assertRaisesRegex(ValueError, "同步"):
            load_portfolio_events(state)

    def test_interrupted_export_keeps_old_pair_then_retry_advances_both(self):
        state = project()
        state["last_change"] = {"added": []}
        fresh = project(("30", "10"))
        args = dict(wf_rows_by_broker=fresh["wealthfolio_exported_rows"],
                    wf_portfolio_events=fresh["wealthfolio_portfolio_events"], wf_changes={})
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rows = [{"Closing Time": "2026-11-23"}]
            with patch.object(sync, "write_csv_rows", side_effect=OSError("interruption")):
                with self.assertRaises(OSError):
                    sync.write_outputs(root, state, rows, [], wealthfolio_dir=root, **args)
            saved = json.loads((root / "sync_state.json").read_text())
            self.assertEqual(load_portfolio_events(saved), load_portfolio_events(project()))
            with patch.object(sync, "write_csv_rows"), patch.object(sync.wf_export, "write_wealthfolio_outputs", return_value=[]):
                sync.write_outputs(root, saved, rows, [], wealthfolio_dir=root, **args)
            self.assertEqual(load_portfolio_events(json.loads((root / "sync_state.json").read_text())),
                             load_portfolio_events(fresh))
