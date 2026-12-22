import csv
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from datetime import date
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SYNC_SCRIPT = ROOT / "scripts" / "tradingview_sync.py"
WF_SCRIPT = ROOT / "scripts" / "wealthfolio_export.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


SYNC = _load_module("sync_for_wf_test", SYNC_SCRIPT)
WF = _load_module("wf_export_for_test", WF_SCRIPT)

IBKR_HEADER = (
    "Transaction History,Header,日期,账户,说明,交易类型,代码,数量,价格,"
    "Price Currency,总额,佣金,净额,汇率,交易费用,子类型,乘数\n"
)

IBKR_MULTICCY_REPORT = (
    "Statement,Header,域名称,域值\n"
    'Statement,Data,Period,"2025-11-20 - 2026-11-20"\n'
    'Statement,Data,WhenGenerated,"2026-11-23, 21:16:48 EST"\n'
    "总结,Header,域名称,域值\n"
    "总结,Data,基础货币,USD\n"
    "总结,Data,期初现金,0\n"
    "总结,Data,期末现金,451.71\n"
    + IBKR_HEADER
    + "Transaction History,Data,2025-12-30,U***1,电子资金转账,存款,-,-,-,-,143.34,-,143.34,0.14334,-,-,1\n"
    + "Transaction History,Data,2026-01-02,U***1,外汇,外汇交易组成部分,USD.CNH,143.51,6.96771,CNH,-1.96,-2.0,-1.96,0.14348,-,-,1\n"
    + "Transaction History,Data,2026-01-02,U***1,外汇2,外汇交易组成部分,USD.CNH,2.0,6.97221,CNH,-0.0007,-,-0.0007,0.14348,-,-,1\n"
    + "Transaction History,Data,2026-01-02,U***1,外汇3,外汇交易组成部分,USD.CNH,-2.0,6.96554,CNH,-0.0011,-,-0.0011,0.14348,-,-,1\n"
    + "Transaction History,Data,2026-01-02,U***1,外汇尾差,外汇交易组成部分,USD.CNH,0.00725752,6.97179091,CNH,-0.000002,-,-0.000002,0.14348,-,-,1\n"
    + "Transaction History,Data,2026-01-21,U***1,电子资金转账,存款,-,-,-,-,464.011065,-,464.011065,0.12825,-,-,1\n"
    + "Transaction History,Data,2026-02-03,U***1,外汇HKD,外汇交易组成部分,USD.HKD,462.90635962,7.8158805,HKD,-0.12,-,-0.12,0.12799,-,-,1\n"
    + "Transaction History,Data,2026-02-03,U***1,BOXX,买,BOXX,2,115.5,USD,-231,0.0032,-230.9968,1,-,-,1\n"
    + "Transaction History,Data,2026-02-03,U***1,BOXX,买,BOXX,24,115.5,USD,-2772,-0.32,-2772.32,1,-,-,1\n"
    + "Transaction History,Data,2026-05-24,U***1,电子资金转账,存款,-,-,-,-,1473.9,-,1473.9,0.14739,-,-,1\n"
    + "Transaction History,Data,2026-10-07,U***1,启动付款,取款,-,-,-,-,-1492.0,-,-1492.0,0.1492,-,-,1\n"
    + "Transaction History,Data,2026-11-20,U***1,电子资金转账,存款,-,-,-,-,3970.23,-,3970.23,0.14982,-,-,1\n"
    + "Transaction History,Data,2026-11-20,U***1,外汇CNH,外汇交易组成部分,USD.CNH,3517.35,6.67705,CNH,-1.25,-,-1.25,0.14982,-,-,1\n"
    + "Transaction History,Data,2026-11-20,U***1,FX Translations P&L,调整,-,-,-,-,27.87,-,27.87,1,-,-,1\n"
)


def write_csv(path: Path, headers: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def schwab_row(date_str, action, symbol, desc, qty, price, fee, amount):
    return dict(zip(SYNC.SCHWAB_HEADERS, [date_str, action, symbol, desc, qty, price, fee, amount]))


class WealthfolioUnitTests(unittest.TestCase):
    def test_ibkr_multiccy_preserves_cnh_zeroes_hkd_and_labels_hsbc(self):
        with tempfile.TemporaryDirectory() as td:
            ibkr_path = Path(td) / "ibkr.csv"
            ibkr_path.write_text(IBKR_MULTICCY_REPORT, encoding="utf-8")
            report = SYNC.load_broker_report(ibkr_path, "ibkr")

        events = report["ibkr_cash_events"]
        currencies = {e["currency"] for e in events if e["event_type"] in {"deposit", "withdrawal"}}
        self.assertEqual(currencies, {"CNH", "HKD"})

        records = [{"transaction": tx, "sources": [report["source"]]} for tx in report["transactions"]]
        wf_rows, _ = WF.build_wealthfolio_projections(
            records,
            [],
            [],
            [{"event": e, "sources": [report["source"]]} for e in events],
            {"BRKB": "BRK-B"},
            ibkr_multiccy_coverages=[report["coverage"]],
        )
        ibkr_rows = wf_rows["ibkr"]
        totals = WF.wealthfolio_account_totals(ibkr_rows)
        self.assertEqual(totals["cash_by_currency"]["CNH"], Decimal("3014.48"))
        self.assertNotIn("HKD", totals["cash_by_currency"])
        self.assertEqual(totals["positions"], {"BOXX": Decimal("26")})

        # Verify HSBC funding comments, FX fee row, and rebate CREDIT row
        comments = [row["comment"] for row in ibkr_rows]
        self.assertIn("汇丰入金 (CNH)", comments)
        self.assertIn("汇丰入金 (HKD)", comments)
        self.assertIn("出金至汇丰 (CNH)", comments)
        fee_rows = [row for row in ibkr_rows if row["activityType"] == "FEE"]
        self.assertEqual(len(fee_rows), 1)
        self.assertEqual(fee_rows[0]["amount"], "2")
        credit_rows = [row for row in ibkr_rows if row["activityType"] == "CREDIT"]
        self.assertEqual(len(credit_rows), 1)
        self.assertEqual(credit_rows[0]["amount"], "0.0032")

    def test_security_transfers_upgrade_placeholder_and_compute_fifo_cost(self):
        state = {
            "transfers": [
                {
                    "from_broker": "ibkr",
                    "to_broker": "charles_schwab",
                    "symbol_raw": "BOXX",
                    "quantity": "26",
                    "date": None,
                    "reason": "legacy placeholder",
                }
            ]
        }
        records = [
            {
                "transaction": SYNC.serialize_transaction(
                    SYNC.NormalizedTransaction(date(2026, 2, 3), "Buy", "BOXX", "BOXX", "26", "115.5", "0.32", "-3003.32", "ibkr", "U1")
                ),
                "sources": ["ibkr"],
            },
            {
                "transaction": SYNC.serialize_transaction(
                    SYNC.NormalizedTransaction(date(2026, 3, 2), "Security Transfer", "BOXX", "BOXX", "26", "", "0", "", "charles_schwab", "S1")
                ),
                "sources": ["schwab"],
            },
            {
                "transaction": SYNC.serialize_transaction(
                    SYNC.NormalizedTransaction(date(2026, 10, 30), "Buy", "SPYI", "SPYI", "2", "50", "0", "-100", "charles_schwab", "S1")
                ),
                "sources": ["schwab"],
            },
            {
                "transaction": SYNC.serialize_transaction(
                    SYNC.NormalizedTransaction(date(2026, 11, 10), "Buy", "SPYI", "SPYI", "2", "60", "0", "-120", "charles_schwab", "S1")
                ),
                "sources": ["schwab"],
            },
            {
                "transaction": SYNC.serialize_transaction(
                    SYNC.NormalizedTransaction(date(2026, 11, 23), "Security Transfer", "SPYI", "SPYI", "-3", "", "0", "", "charles_schwab", "S1")
                ),
                "sources": ["schwab"],
            },
        ]
        SYNC.sync_transfers(state, records)
        self.assertEqual(len(state["transfers"]), 2)
        self.assertEqual(state["transfers"][0]["date"], "2026-03-02")
        self.assertEqual(state["transfers"][0]["symbol_raw"], "BOXX")
        self.assertEqual(state["transfers"][1]["date"], "2026-11-23")
        self.assertEqual(state["transfers"][1]["from_broker"], "charles_schwab")
        self.assertEqual(state["transfers"][1]["to_broker"], "ibkr")
        self.assertEqual(state["transfers"][1]["quantity"], "3")

        wf_rows, meta = WF.build_wealthfolio_projections(records, [], state["transfers"], [], {"BRKB": "BRK-B"})
        # FIFO for 3 SPYI: 2 @ 50 + 1 @ 60 = 160 -> unit cost 53.33333333
        spyi_transfer = [t for t in meta["resolved_transfers"] if t["symbol_raw"] == "SPYI"][0]
        self.assertEqual(Decimal(spyi_transfer["total_cost"]), Decimal("160"))
        self.assertEqual(WF.wealthfolio_account_totals(wf_rows["charles_schwab"])["positions"], {"BOXX": Decimal("26"), "SPYI": Decimal("1")})
        self.assertEqual(WF.wealthfolio_account_totals(wf_rows["ibkr"])["positions"], {"SPYI": Decimal("3")})

    def test_symbol_override_dividend_tax_and_duplicate_fill_timestamps(self):
        records = [
            {
                "transaction": SYNC.serialize_transaction(
                    SYNC.NormalizedTransaction(date(2026, 6, 1), "Buy", "BRKB", "BERKSHIRE", "0.2", "470", "0", "-94", "charles_schwab", "S1")
                ),
                "sources": ["s"],
            },
            {
                "transaction": SYNC.serialize_transaction(
                    SYNC.NormalizedTransaction(date(2026, 6, 15), "Buy", "SOXS", "SOXS", "1", "4", "0", "-4", "charles_schwab", "S1")
                ),
                "sources": ["s"],
            },
            {
                "transaction": SYNC.serialize_transaction(
                    SYNC.NormalizedTransaction(date(2026, 6, 15), "Buy", "SOXS", "SOXS", "1", "4", "0", "-4", "charles_schwab", "S1")
                ),
                "sources": ["s"],
            },
            {
                "transaction": SYNC.serialize_transaction(
                    SYNC.NormalizedTransaction(date(2026, 11, 20), "Cash Dividend", "SPYI", "DIV", "", "", "0", "8.77", "charles_schwab", "S1")
                ),
                "sources": ["s"],
            },
            {
                "transaction": SYNC.serialize_transaction(
                    SYNC.NormalizedTransaction(date(2026, 11, 20), "NRA Tax Adj", "SPYI", "TAX", "", "", "0", "-0.88", "charles_schwab", "S1")
                ),
                "sources": ["s"],
            },
        ]
        wf_rows, _ = WF.build_wealthfolio_projections(records, [], [], [], {"BRKB": "BRK-B"})
        schwab_rows = wf_rows["charles_schwab"]
        symbols = {r["symbol"] for r in schwab_rows if r["symbol"]}
        self.assertIn("BRK-B", symbols)
        self.assertNotIn("BRKB", symbols)

        soxs_rows = [r for r in schwab_rows if r["symbol"] == "SOXS"]
        self.assertEqual(len(soxs_rows), 1)
        self.assertEqual(soxs_rows[0]["quantity"], "2")
        self.assertEqual(soxs_rows[0]["amount"], "8")
        self.assertEqual(soxs_rows[0]["date"], "2026-06-15T10:00:00")
        self.assertIn("合并同日同价 2 笔", soxs_rows[0]["comment"])

        totals = WF.wealthfolio_account_totals(schwab_rows)
        self.assertEqual(totals["cash_by_currency"]["USD"], Decimal("-94.11"))

    def test_validation_rejects_mismatched_cash_and_positions(self):
        rows = {
            "charles_schwab": [WF.wf_row(trade_date=date(2026, 1, 1), activity_type="DEPOSIT", currency="USD", amount="10")],
            "ibkr": [],
        }
        expected = {
            "charles_schwab": {"cash": Decimal("20"), "positions": {}},
            "ibkr": {"cash": Decimal("0"), "positions": {}},
        }
        with self.assertRaisesRegex(ValueError, "美元现金校验失败"):
            WF.validate_wealthfolio_projections(rows, expected, [], {})


class WealthfolioIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        tv_tpl = self.root / "data/templates/tradingview"
        wf_tpl = self.root / "data/templates/wealthfolio"
        tv_tpl.mkdir(parents=True)
        wf_tpl.mkdir(parents=True)
        write_csv(tv_tpl / "tradingview_template.csv", SYNC.TV_HEADERS, [])
        (tv_tpl / "symbol_map.json").write_text(
            json.dumps({"BOXX": "CBOE:BOXX", "SPYI": "CBOE:SPYI", "BRKB": "NYSE:BRK.B"}),
            encoding="utf-8",
        )
        (wf_tpl / "symbol_map.json").write_text(json.dumps({"BRKB": "BRK-B"}), encoding="utf-8")

        ibkr_dir = self.root / "data/transactions/ibkr"
        ibkr_dir.mkdir(parents=True)
        (ibkr_dir / "U1.TRANSACTIONS.1Y.csv").write_text(IBKR_MULTICCY_REPORT, encoding="utf-8")

        schwab_path = self.root / "data/transactions/charles_schwab/Individual_XXX_Transactions_20261123-100000.csv"
        write_csv(
            schwab_path,
            SYNC.SCHWAB_HEADERS,
            [
                schwab_row("11/23/2026", "Security Transfer", "SPYI", "SPYI", "-2", "", "", ""),
                schwab_row("11/20/2026", "Buy", "SPYI", "SPYI", "3", "$50.00", "", "-$150.00"),
                schwab_row("06/01/2026", "Sell", "BRKB", "BRK", "0.2", "$480.00", "", "$96.00"),
                schwab_row("06/01/2026", "Buy", "BRKB", "BRK", "0.2", "$470.00", "", "-$94.00"),
                schwab_row("03/09/2026", "Sell", "BOXX", "BOXX", "2", "$116.00", "", "$232.00"),
                schwab_row("03/02/2026", "Security Transfer", "BOXX", "BOXX", "26", "", "", ""),
            ],
        )

    def run_sync(self, *args):
        result = subprocess.run(
            [sys.executable, str(SYNC_SCRIPT), *args],
            cwd=self.root,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result

    def test_ibkr_foreign_withholding_tax_exports_with_dividend(self):
        report = self.root / "data/transactions/ibkr/U1.TRANSACTIONS.7D.csv"
        report.write_text(
            "Statement,Header,域名称,域值\n"
            'Statement,Data,Period,"2026-12-14 - 2026-12-20"\n'
            'Statement,Data,WhenGenerated,"2026-12-21, 09:00:00 EST"\n'
            "总结,Header,域名称,域值\n"
            "总结,Data,基础货币,USD\n"
            + IBKR_HEADER
            + "Transaction History,Data,2026-12-18,U***1,SPYI 现金红利 USD 0.4866 每股,股息,SPYI,-,-,-,8.27,-,8.27,1.0,-,-,1.0\n"
            + "Transaction History,Data,2026-12-18,U***1,SPYI 现金红利 USD 0.4866 每股 - US 税收,外国预扣税,SPYI,-,-,-,-0.83,-,-0.83,1.0,-,-,1.0\n",
            encoding="utf-8",
        )

        self.run_sync()

        tv_full = self.root / "data/tradingview/full/tradingview_full_latest.csv"
        tv_rows = SYNC.read_csv_rows(tv_full, SYNC.TV_HEADERS, "TradingView")
        payout_rows = [row for row in tv_rows if row["Closing Time"].startswith("2026-12-18")]
        self.assertCountEqual(
            [(row["Symbol"], row["Side"], row["Qty"]) for row in payout_rows],
            [("CBOE:SPYI", "Dividend", "8.27"), ("$CASH", "Taxes and fees", "0.83")],
        )
        self.assertEqual(SYNC.portfolio_totals(payout_rows)["cash"], Decimal("7.44"))

        wf_full = self.root / "data/wealthfolio/full/wealthfolio_ibkr_full_latest.csv"
        wf_rows = WF.read_wf_csv_rows(wf_full)
        payout_rows = [row for row in wf_rows if row["date"].startswith("2026-12-18")]
        self.assertCountEqual(
            [(row["symbol"], row["activityType"], row["amount"]) for row in payout_rows],
            [("SPYI", "DIVIDEND", "8.27"), ("SPYI", "TAX", "0.83")],
        )
        self.assertEqual(WF.wealthfolio_account_totals(payout_rows)["cash_by_currency"], {"USD": Decimal("7.44")})

    def test_schwab_qualified_dividend_exports_to_both_platforms(self):
        report = self.root / "data/transactions/charles_schwab/Individual_XXX_Transactions_20261124-100000.csv"
        write_csv(
            report,
            SYNC.SCHWAB_HEADERS,
            [schwab_row("11/24/2026", "Qualified Dividend", "SPYI", "SPYI", "", "", "", "$8.77")],
        )

        self.run_sync()

        tv_full = self.root / "data/tradingview/full/tradingview_full_latest.csv"
        tv_rows = SYNC.read_csv_rows(tv_full, SYNC.TV_HEADERS, "TradingView")
        dividends = [row for row in tv_rows if row["Side"] == "Dividend"]
        self.assertEqual(
            [(row["Symbol"], row["Qty"], row["Closing Time"][:10]) for row in dividends],
            [("CBOE:SPYI", "8.77", "2026-11-24")],
        )

        wf_full = self.root / "data/wealthfolio/full/wealthfolio_charles_schwab_full_latest.csv"
        wf_rows = WF.read_wf_csv_rows(wf_full)
        dividends = [row for row in wf_rows if row["activityType"] == "DIVIDEND"]
        self.assertEqual(
            [(row["symbol"], row["amount"], row["date"][:10]) for row in dividends],
            [("SPYI", "8.77", "2026-11-24")],
        )

    def test_skip_full_maintenance_keeps_exported_event_baseline(self):
        self.run_sync()
        path = self.root / "data/state/sync_state.json"
        before = path.read_bytes()
        state = json.loads(before)
        snapshot = state["wealthfolio_portfolio_events"]
        self.assertEqual(snapshot["rows_fingerprint"], WF.fingerprint(state["wealthfolio_exported_rows"]))
        report = self.root / "data/transactions/charles_schwab/Individual_XXX_Transactions_20261124-100000.csv"
        write_csv(report, SYNC.SCHWAB_HEADERS,
                  [schwab_row("11/24/2026", "Buy", "SPYI", "SPYI", "1", "$51.00", "", "-$51.00")])
        self.run_sync("--skip-full-maintenance")
        self.assertEqual(path.read_bytes(), before)
        self.run_sync()
        updated = json.loads(path.read_bytes())
        self.assertNotEqual(snapshot, updated["wealthfolio_portfolio_events"])

    def test_dry_run_full_repeat_increment_and_replace_lifecycle(self):
        wf_dir = self.root / "data/wealthfolio"
        # 1. Dry-run writes nothing
        dry = self.run_sync("--dry-run", "--verbose")
        self.assertFalse(wf_dir.exists())
        self.assertIn("Wealthfolio 目录  data/wealthfolio/", dry.stdout)
        self.assertIn("CNH 3014.48", dry.stdout)

        # 2. First sync generates both broker full_latest files and zero increments
        first = self.run_sync()
        wf_full_dir = wf_dir / "full"
        wf_inc_dir = wf_dir / "increment"
        self.assertIn("Wealthfolio 导入提示", first.stdout)
        schwab_full = wf_full_dir / "wealthfolio_charles_schwab_full_latest.csv"
        ibkr_full = wf_full_dir / "wealthfolio_ibkr_full_latest.csv"
        self.assertTrue(schwab_full.exists())
        self.assertTrue(ibkr_full.exists())
        self.assertEqual(list(wf_inc_dir.glob("*increment*.csv")), [])

        schwab_rows = WF.read_wf_csv_rows(schwab_full)
        ibkr_rows = WF.read_wf_csv_rows(ibkr_full)
        self.assertEqual(WF.wealthfolio_account_totals(schwab_rows)["positions"], {"BOXX": Decimal("24"), "SPYI": Decimal("1")})
        self.assertEqual(WF.wealthfolio_account_totals(schwab_rows)["cash_by_currency"]["USD"], Decimal("84"))
        self.assertEqual(WF.wealthfolio_account_totals(ibkr_rows)["positions"], {"SPYI": Decimal("2")})
        self.assertEqual(WF.wealthfolio_account_totals(ibkr_rows)["cash_by_currency"]["CNH"], Decimal("3014.48"))
        self.assertIn("BRK-B", {r["symbol"] for r in schwab_rows})

        # 3. Repeat sync is idempotent (no new increments, no Wealthfolio prompt)
        second = self.run_sync()
        self.assertNotIn("Wealthfolio 导入提示", second.stdout)
        self.assertEqual(list(wf_inc_dir.glob("*increment*.csv")), [])

        # 4. Append new trade on Schwab -> generates Schwab increment + updates Schwab full_latest
        new_schwab = self.root / "data/transactions/charles_schwab/Individual_XXX_Transactions_20261124-100000.csv"
        write_csv(
            new_schwab,
            SYNC.SCHWAB_HEADERS,
            [
                schwab_row("11/24/2026", "Buy", "SPYI", "SPYI", "1", "$51.00", "", "-$51.00"),
                schwab_row("11/23/2026", "Security Transfer", "SPYI", "SPYI", "-2", "", "", ""),
            ],
        )
        # Legacy dated full latest cleaned up on sync
        legacy_full = wf_full_dir / "wealthfolio_charles_schwab_full_latest_2026-11-23.csv"
        legacy_full.write_text("legacy", encoding="utf-8")
        third = self.run_sync()
        self.assertIn("data/wealthfolio/increment/wealthfolio_charles_schwab_increment_2026-11-24_2026-11-24.csv", third.stdout)
        inc_files = list(wf_inc_dir.glob("wealthfolio_charles_schwab_increment_*.csv"))
        self.assertEqual(len(inc_files), 1)
        inc_rows = WF.read_wf_csv_rows(inc_files[0])
        self.assertEqual(len(inc_rows), 1)
        self.assertEqual(inc_rows[0]["symbol"], "SPYI")
        self.assertEqual(inc_rows[0]["amount"], "51")
        # Legacy dated full latest cleaned up and fixed latest preserved
        self.assertTrue((wf_full_dir / "wealthfolio_charles_schwab_full_latest.csv").exists())
        self.assertEqual(list(wf_full_dir.glob("wealthfolio_charles_schwab_full_latest_*.csv")), [])


if __name__ == "__main__":
    unittest.main()
