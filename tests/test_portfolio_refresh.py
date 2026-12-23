#!/usr/bin/env python3

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import portfolio_refresh as pr  # noqa: E402


class PortfolioRefreshTest(unittest.TestCase):
    def test_fifo_transfer_and_reconciliation(self) -> None:
        state = {
            "wealthfolio_exported_rows": {
                "ibkr": [
                    {
                        "date": "2026-11-01T09:00:00",
                        "symbol": "",
                        "instrumentType": "",
                        "quantity": "",
                        "activityType": "DEPOSIT",
                        "unitPrice": "",
                        "currency": "USD",
                        "fee": "0",
                        "tax": "0",
                        "amount": "2000",
                        "fxRate": "",
                        "subtype": "",
                        "comment": "入金",
                    },
                    {
                        "date": "2026-11-02T10:00:00",
                        "symbol": "BOXX",
                        "instrumentType": "EQUITY",
                        "quantity": "10",
                        "activityType": "BUY",
                        "unitPrice": "100",
                        "currency": "USD",
                        "fee": "0",
                        "tax": "0",
                        "amount": "1000",
                        "fxRate": "",
                        "subtype": "",
                        "comment": "",
                    },
                    {
                        "date": "2026-11-03T16:00:00",
                        "symbol": "BOXX",
                        "instrumentType": "EQUITY",
                        "quantity": "4",
                        "activityType": "TRANSFER_OUT",
                        "unitPrice": "100",
                        "currency": "USD",
                        "fee": "0",
                        "tax": "0",
                        "amount": "400",
                        "fxRate": "",
                        "subtype": "",
                        "comment": "转出至嘉信",
                    },
                ],
                "charles_schwab": [
                    {
                        "date": "2026-11-03T09:00:00",
                        "symbol": "BOXX",
                        "instrumentType": "EQUITY",
                        "quantity": "4",
                        "activityType": "TRANSFER_IN",
                        "unitPrice": "100",
                        "currency": "USD",
                        "fee": "0",
                        "tax": "0",
                        "amount": "400",
                        "fxRate": "",
                        "subtype": "",
                        "comment": "盈透转入",
                    },
                    {
                        "date": "2026-11-04T12:00:00",
                        "symbol": "BOXX",
                        "instrumentType": "EQUITY",
                        "quantity": "",
                        "activityType": "DIVIDEND",
                        "unitPrice": "",
                        "currency": "USD",
                        "fee": "0",
                        "tax": "0",
                        "amount": "10",
                        "fxRate": "",
                        "subtype": "",
                        "comment": "",
                    },
                    {
                        "date": "2026-11-04T16:00:00",
                        "symbol": "BOXX",
                        "instrumentType": "EQUITY",
                        "quantity": "",
                        "activityType": "TAX",
                        "unitPrice": "",
                        "currency": "USD",
                        "fee": "0",
                        "tax": "0",
                        "amount": "1",
                        "fxRate": "",
                        "subtype": "",
                        "comment": "",
                    },
                ],
            }
        }
        prices = {
            "BOXX": [
                {"time": "2026-11-02", "open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0},
                {"time": "2026-11-03", "open": 100.0, "high": 101.0, "low": 100.0, "close": 101.0},
                {"time": "2026-11-04", "open": 101.0, "high": 103.0, "low": 101.0, "close": 103.0},
            ]
        }
        fx = {"USD": 1.0, "CNH": 0.15, "HKD": 1.0 / 7.8}
        payload = pr.build_portfolio_payload(state, prices, fx, "2026-11-05 09:00")

        all_acc = payload["accounts"]["all"]
        schwab_acc = payload["accounts"]["schwab"]
        ibkr_acc = payload["accounts"]["ibkr"]

        # 合并总资产 = 10 * 103 + 1000(ibkr cash) + 9(schwab div net) = 2039
        self.assertAlmostEqual(all_acc["totalValue"], 2039.0, places=2)
        self.assertAlmostEqual(schwab_acc["totalValue"] + ibkr_acc["totalValue"], all_acc["totalValue"], places=2)
        # 上日盈亏 = 10 * (103 - 101) + (10 - 1) = 29
        self.assertAlmostEqual(all_acc["dayPnl"], 29.0, places=2)
        self.assertAlmostEqual(all_acc["unrealized"], 30.0, places=2)
        self.assertAlmostEqual(all_acc["totalReturn"], 39.0, places=2)
        # 合并视图下转仓日外部资金流为 0
        self.assertEqual(all_acc["series"]["extFlows"][1], 0.0)
        # 生成的 HTML 语法检查
        payload["accounts"]["all"]["lastDayCashFees"] = [{"label": "</script> & 特殊字符", "amount": 0}]
        html = pr.render_portfolio_html(payload)
        self.assertNotRegex(html, r'<script[^>]+src=')
        self.assertIn(r"\u003c/script>", html)
        self.assertIn("id=\"portfolio-data\"", html)
        self.assertNotIn("https://unpkg.com/", html)
        scripts = re.findall(r"<script[^>]*>(.*?)</script>", html, re.S)
        node_bin = shutil.which("node")
        if node_bin:
            proc = subprocess.run([node_bin, "--check"], input=scripts[-1], text=True, capture_output=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_format_beijing_time(self) -> None:
        self.assertEqual(pr.format_beijing_time("2026-12-22T02:02:15-05:00"), "2026-12-22 15:02:15 (北京时间)")
        self.assertEqual(pr.format_beijing_time("2026-12-22T07:02:15Z"), "2026-12-22 15:02:15 (北京时间)")
        self.assertEqual(pr.format_beijing_time("2026-11-05 09:00"), "2026-11-05 09:00:00 (北京时间)")
        self.assertEqual(pr.format_beijing_time("演示快照"), "演示快照")
        self.assertEqual(pr.format_beijing_time(""), "")


if __name__ == "__main__":
    unittest.main()
