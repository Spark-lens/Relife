import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from portfolio_refresh import _valuation_inputs, build_portfolio_payload
from wealthfolio_export import wf_row


FX = {"USD": 1.0, "CNH": 0.15, "HKD": 0.128205}
MON, TUE, WED = "2026-11-02", "2026-11-03", "2026-11-04"


def event(date, action, amount, symbol="", qty="", price="", currency="USD", rate=""):
    return wf_row(
        trade_date=date, activity_type=action, amount=str(amount), symbol=symbol,
        quantity=str(qty), unit_price=str(price), currency=currency, fx_rate=str(rate),
    )


def portfolio(schwab, ibkr, history, **options):
    state = {"wealthfolio_exported_rows": {"charles_schwab": schwab, "ibkr": ibkr}}
    quotes = {"XYZ": [dict(time=d, open=p, high=p, low=p, close=p) for d, p in history]}
    return build_portfolio_payload(state, quotes, FX, "2026-11-05 09:00", **options)["accounts"]


class PortfolioAccountingTests(unittest.TestCase):
    def test_future_ledger_cash_is_not_in_older_close(self):
        a = portfolio([event(MON, "DEPOSIT", 100), event(MON, "BUY", 100, "XYZ", 1, 100),
                       event(WED, "DEPOSIT", 500)], [], [(MON, 100), (TUE, 105)])["all"]
        self.assertEqual(a["totalValue"], 105)
        self.assertEqual(a["series"]["values"][-1], a["totalValue"])
        self.assertEqual(a["pendingEvents"], 1)

    def test_non_usd_exchange_residual_enters_day_and_lifetime_gain(self):
        a = portfolio([], [event(MON, "DEPOSIT", 100, currency="CNH"),
                           event(TUE, "TRANSFER_OUT", 100, currency="CNH"),
                           event(TUE, "TRANSFER_IN", 14), event(TUE, "FEE", 0.25)],
                      [(MON, 100), (TUE, 100)])["all"]
        self.assertEqual(a["totalValue"], 13.75)
        self.assertEqual(a["dayPnl"], -1.25)
        self.assertEqual(a["totalReturn"], -1.25)
        self.assertEqual(a["fxPnl"], -1.0)

    def test_later_fx_rates_revalue_open_cash_but_do_not_reprice_historical_flows(self):
        rows = [event(MON, "DEPOSIT", 1000, currency="CNH", rate="0.14"),
                event(TUE, "TRANSFER_OUT", 800, currency="CNH", rate="0.145"),
                event(TUE, "TRANSFER_IN", 116),
                event(WED, "DEPOSIT", 10, currency="CNH", rate="0.16")]
        a = portfolio([], rows, [(MON, 100), (TUE, 100), (WED, 100)])["all"]
        self.assertEqual(a["netFlows"], 141.60)
        self.assertEqual(a["series"]["values"], [140, 145, 149.60])
        self.assertEqual(a["series"]["extFlows"], [140, 0, 1.60])
        self.assertEqual(a["fxPnl"], 8)
        self.assertEqual(a["totalReturn"], 8)

    def test_end_rate_override_only_revalues_remaining_balance(self):
        rows = [event(MON, "DEPOSIT", 100, currency="CNH", rate="0.14")]
        a = portfolio([], rows, [(MON, 100), (TUE, 100)], end_fx_rates={"CNH": 0.16})["all"]
        self.assertEqual(a["netFlows"], 14)
        self.assertEqual(a["series"]["values"], [14, 16])

    def test_close_transfer_gain_stays_with_source_and_twr_handles_emptying(self):
        a = portfolio([event(WED, "TRANSFER_IN", 100, "XYZ", 1, 100)],
                      [event(MON, "DEPOSIT", 100), event(MON, "BUY", 100, "XYZ", 1, 100),
                       event(WED, "TRANSFER_OUT", 100, "XYZ", 1, 100)],
                      [(MON, 100), (TUE, 100), (WED, 110)])
        self.assertEqual(a["all"]["dayPnl"], 10)
        self.assertEqual(a["schwab"]["dayPnl"], 0)
        self.assertEqual(a["ibkr"]["dayPnl"], 10)
        self.assertEqual(a["ibkr"]["series"]["returnRates"][-1], 0.10)
        self.assertEqual(a["ibkr"]["closedToday"][0]["dayGain"], 10)
        self.assertEqual(a["schwab"]["totalReturn"], 0)

    def test_open_deposit_and_close_withdrawal_use_different_timing(self):
        a = portfolio([event(MON, "DEPOSIT", 100), event(MON, "BUY", 100, "XYZ", 1, 100),
                       event(TUE, "DEPOSIT", 900), event(WED, "WITHDRAWAL", 90)],
                      [], [(MON, 100), (TUE, 150), (WED, 171)])["all"]
        self.assertEqual(a["series"]["returnRates"], [0, 0.05, 0.02])
        self.assertAlmostEqual(a["series"]["twr"][-1], 7.10)

    def test_day_gain_uses_settlement_amount_and_includes_closed_security(self):
        a = portfolio([event(MON, "DEPOSIT", 100), event(MON, "BUY", 100, "XYZ", 1, 100),
                       event(TUE, "SELL", 109, "XYZ", 1, 110)],
                      [], [(MON, 100), (TUE, 120)])["all"]
        self.assertEqual(a["dayPnl"], 9)
        self.assertEqual(a["closedToday"][0]["dayGain"], 9)

    def test_held_split_preserves_value_and_cost(self):
        a = portfolio([event(MON, "DEPOSIT", 200), event(MON, "BUY", 200, "XYZ", 2, 100)],
                      [], [(MON, 100), (TUE, 50)], splits={"XYZ": {TUE: 2}})["all"]
        self.assertEqual(a["holdings"][0]["qty"], 4)
        self.assertEqual(a["holdings"][0]["avgCost"], 50)
        self.assertEqual(a["dayPnl"], 0)

    def test_split_close_out_does_not_require_quotes_for_later_days(self):
        rows = {"charles_schwab": [event(MON, "BUY", 100, "XYZ", 1, 100),
                                  event(TUE, "SELL", 100, "XYZ", 2, 50)]}
        _, _, required = _valuation_inputs(rows)
        self.assertEqual(required(TUE, {"XYZ": {TUE: 2}}), {"XYZ"})
        self.assertEqual(required(WED, {"XYZ": {TUE: 2}}), set())

    def test_transfer_after_split_replays_the_source_share_basis(self):
        a = portfolio([event(WED, "TRANSFER_IN", 100, "XYZ", 1, 100)],
                      [event(MON, "DEPOSIT", 100), event(MON, "BUY", 100, "XYZ", 1, 100),
                       event(WED, "TRANSFER_OUT", 100, "XYZ", 1, 100)],
                      [(MON, 100), (TUE, 50), (WED, 55)], splits={"XYZ": {TUE: 2}})
        self.assertEqual(a["schwab"]["holdings"][0]["avgCost"], 50)
        self.assertEqual(a["ibkr"]["holdings"][0]["avgCost"], 50)
        self.assertEqual(a["all"]["totalReturn"], 10)

    def test_transfer_of_all_new_shares_after_split_uses_two_shares(self):
        a = portfolio([event(WED, "TRANSFER_IN", 100, "XYZ", 2, 50)],
                      [event(MON, "DEPOSIT", 100), event(MON, "BUY", 100, "XYZ", 1, 100),
                       event(WED, "TRANSFER_OUT", 100, "XYZ", 2, 50)],
                      [(MON, 100), (TUE, 50), (WED, 55)], splits={"XYZ": {TUE: 2}})
        self.assertEqual(a["schwab"]["holdings"][0]["qty"], 2)
        self.assertEqual(a["schwab"]["holdings"][0]["avgCost"], 50)
        self.assertEqual(a["ibkr"]["holdings"], [])

    def test_dividend_yield_uses_entitled_shares_before_ex_date(self):
        a = portfolio([event(MON, "DEPOSIT", 200), event(MON, "BUY", 100, "XYZ", 1, 100),
                       event(WED, "BUY", 100, "XYZ", 1, 100), event(WED, "DIVIDEND", 2, "XYZ"),
                       event(WED, "TAX", 0.5, "XYZ")], [], [(MON, 100), (TUE, 100), (WED, 100)],
                      dividends={"XYZ": {TUE: 2}})["all"]
        self.assertEqual(a["holdings"][0]["lastDiv"]["entitledQty"], 1)
        self.assertEqual(a["totalDivNet"], 1.5)
        self.assertEqual(a["holdings"][0]["lastDiv"]["monthlyGrossYield"], 2)
        self.assertEqual(a["holdings"][0]["lastDiv"]["monthlyNetYield"], 1.5)
        self.assertEqual(a["holdings"][0]["lastDiv"]["monthCount"], 1)

    def test_issuer_yield_uses_average_per_share_and_current_close_without_personal_payout(self):
        a = portfolio([event(TUE, "DEPOSIT", 100), event(TUE, "BUY", 100, "XYZ", 1, 100)],
                      [], [(MON, 100), (TUE, 100), (WED, 50)], dividends={"XYZ": {"2026-10-05": 1, MON: 2}})["all"]
        result = a["holdings"][0]["lastDiv"]
        self.assertIsNone(result["gross"])
        self.assertEqual(result["monthlyGrossYield"], 3)
        self.assertIsNone(result["monthlyNetYield"])
        self.assertEqual(result["sampleCount"], 2)

    def test_monthly_yield_groups_multiple_payouts_and_counts_elapsed_empty_months(self):
        a = portfolio([event(TUE, "DEPOSIT", 100), event(TUE, "BUY", 100, "XYZ", 1, 100)],
                      [], [(MON, 100), (TUE, 100), ("2026-12-16", 100)],
                      dividends={"XYZ": {"2026-10-05": 1, "2026-10-19": 2, "2026-12-01": 3}})["all"]
        result = a["holdings"][0]["lastDiv"]
        self.assertEqual(result["monthlyGrossYield"], 2)
        self.assertEqual(result["monthCount"], 3)

    def test_current_month_without_dividend_is_not_counted_before_month_end(self):
        a = portfolio([event(TUE, "DEPOSIT", 100), event(TUE, "BUY", 100, "XYZ", 1, 100)],
                      [], [(MON, 100), (TUE, 100), ("2026-12-16", 100)], dividends={"XYZ": {MON: 2}})["all"]
        result = a["holdings"][0]["lastDiv"]
        self.assertEqual(result["monthlyGrossYield"], 2)
        self.assertEqual(result["monthCount"], 1)

    def test_monthly_yield_includes_zero_after_the_month_closes(self):
        a = portfolio([event(TUE, "DEPOSIT", 100), event(TUE, "BUY", 100, "XYZ", 1, 100)],
                      [], [(MON, 100), (TUE, 100), ("2026-12-31", 100)], dividends={"XYZ": {MON: 2}})["all"]
        result = a["holdings"][0]["lastDiv"]
        self.assertEqual(result["monthlyGrossYield"], 1)
        self.assertEqual(result["monthCount"], 2)

    def test_unidentified_withholding_is_reported_in_unmatched_subtotal(self):
        withholding = event(WED, "TAX", 0.25)
        withholding["comment"] = "withholding tax"
        a = portfolio([event(MON, "DIVIDEND", 2, "XYZ"), event(TUE, "TAX", 0.5, "XYZ"), withholding],
                      [], [(MON, 100), (TUE, 100), (WED, 100)])["all"]
        self.assertEqual(a["totalDivNet"], 1.25)
        self.assertEqual(a["divTaxUnmatched"], 0.75)

    def test_combined_dividend_groups_distinct_broker_posting_days(self):
        older, ex = "2026-01-02", "2026-11-02"
        account_open = [event(older, "DEPOSIT", 100), event(older, "BUY", 100, "XYZ", 1, 100)]
        history = [(older, 100), (ex, 100), (TUE, 100), (WED, 100)]
        accounts = portfolio(account_open + [event(TUE, "DIVIDEND", 2, "XYZ")],
                             account_open + [event(WED, "DIVIDEND", 2, "XYZ")],
                             history, dividends={"XYZ": {ex: 2}})
        payout = accounts["all"]["holdings"][0]["lastDiv"]
        self.assertEqual(payout["entitledQty"], 2)
        self.assertEqual(payout["gross"], 4)
        self.assertEqual(payout["date"], WED)

    def test_monthly_yield_counts_month_when_last_calendar_day_is_weekend(self):
        # 2026-10-31 是周六，2026-10-30（周五）已是 10 月最后一个美股交易日
        a = portfolio(
            [event("2026-09-01", "DEPOSIT", 100), event("2026-09-01", "BUY", 100, "XYZ", 1, 100)],
            [],
            [("2026-09-01", 100), ("2026-09-25", 100), ("2026-10-30", 100)],
            dividends={"XYZ": {"2026-09-25": 3}},
        )["all"]
        result = a["holdings"][0]["lastDiv"]
        self.assertEqual(result["monthCount"], 2)
        self.assertEqual(result["monthlyGrossYield"], 1.5)

    def test_next_day_withholding_does_not_inflate_monthly_net_yield(self):
        ex = "2026-11-18"
        a = portfolio(
            [
                event("2026-11-02", "DEPOSIT", 1000),
                event("2026-11-02", "BUY", 1000, "XYZ", 10, 100),
                event("2026-11-20", "DIVIDEND", 10, "XYZ"),
                event("2026-11-23", "TAX", 1, "XYZ"),
            ],
            [],
            [("2026-11-02", 100), (ex, 100), ("2026-11-20", 100), ("2026-11-23", 100), ("2026-11-30", 100)],
            dividends={"XYZ": {ex: 1}},
        )["all"]
        result = a["holdings"][0]["lastDiv"]
        self.assertEqual(result["monthlyGrossYield"], 1.0)
        self.assertIsNone(result["monthlyNetYield"])
        self.assertEqual(a["divTaxUnmatched"], 1.0)

    def test_cnh_and_hkd_exchange_summary_and_return_decomposition(self):
        rows = [
            event(MON, "DEPOSIT", 7000, currency="CNH", rate="0.14"),
            event(MON, "DEPOSIT", 780, currency="HKD", rate="0.1282"),
            event(MON, "TRANSFER_OUT", 7000, currency="CNH", rate="0.14"),
            event(MON, "TRANSFER_IN", 980, currency="USD"),
            event(MON, "TRANSFER_OUT", 780, currency="HKD", rate="0.128205"),
            event(MON, "TRANSFER_IN", 100, currency="USD"),
            event(MON, "BUY", 1000, "XYZ", 10, 100),
        ]
        # 最终汇率 1 USD = 6.80 CNH（CNH->USD = 1/6.80）
        a = portfolio([], rows, [(MON, 100), (TUE, 105)], end_fx_rates={"CNH": 1 / 6.8})["all"]
        cs = a["cnhSummary"]
        self.assertAlmostEqual(cs["usdToCnh"], 6.8, places=4)
        self.assertEqual(cs["netDepositCnh"], 7000.0)
        self.assertEqual(cs["netDepositHkd"], 780.0)
        self.assertEqual(len(cs["fxExchanges"]), 2)
        self.assertAlmostEqual(cs["cnhStockReturn"] + cs["cnhFxImpact"], cs["cnhReturn"], places=2)

    def test_cnh_fx_impact_excludes_unexchanged_cnh_and_roundtrip_cnh_fx_pnl(self):
        # 1) 入金 7000 CNH 并换汇为 980 USD（换汇成本 1 USD = 7.1429 CNH），另留 3000 CNH 未换汇
        # 2) 入金 10000 CNH 后次日汇率变动原额出金 10000 CNH（人民币视角零变动，但美元视角产生正 fx_pnl）
        # 期末汇率升值至 1 USD = 6.80 CNH：纯投资收益应为 0，汇率影响应仅反映 980 USD 的汇损
        rows = [
            event(MON, "DEPOSIT", 10000, currency="CNH", rate="0.14"),
            event(MON, "DEPOSIT", 10000, currency="CNH", rate="0.14"),
            event(MON, "TRANSFER_OUT", 7000, currency="CNH", rate="0.14"),
            event(MON, "TRANSFER_IN", 980, currency="USD"),
            event(TUE, "WITHDRAWAL", 10000, currency="CNH", rate="0.145"),
        ]
        a = portfolio([], rows, [(MON, 100), (TUE, 100)], end_fx_rates={"CNH": 1 / 6.8})["all"]
        cs = a["cnhSummary"]
        expected_fx = round(980 * 6.8 - 7000, 2)
        self.assertGreater(a["fxPnl"], 0)
        self.assertEqual(cs["cnhStockReturn"], 0.0)
        self.assertAlmostEqual(cs["cnhFxImpact"], expected_fx, places=2)
        self.assertAlmostEqual(cs["cnhStockReturn"] + cs["cnhFxImpact"], cs["cnhReturn"], places=2)

    def test_ibkr_pending_tax_refund_and_schwab_zero(self):
        schwab = [
            event(MON, "DEPOSIT", 1000),
            event(MON, "BUY", 500, "SPYI", 10, 50),
            event(TUE, "DIVIDEND", 10, "SPYI"),
            event(TUE, "TAX", 1, "SPYI"),
        ]
        ibkr = [
            event(MON, "DEPOSIT", 1000),
            event(MON, "BUY", 500, "SPYI", 10, 50),
            event(MON, "BUY", 500, "GPIX", 10, 50),
            event(TUE, "DIVIDEND", 10, "SPYI"),
            event(TUE, "TAX", 1, "SPYI"),
            event(TUE, "DIVIDEND", 10, "GPIX"),
            event(TUE, "TAX", 1, "GPIX"),
        ]
        state = {"wealthfolio_exported_rows": {"charles_schwab": schwab, "ibkr": ibkr}}
        quotes = {
            "SPYI": [dict(time=MON, open=50, high=50, low=50, close=50), dict(time=TUE, open=50, high=50, low=50, close=50)],
            "GPIX": [dict(time=MON, open=50, high=50, low=50, close=50), dict(time=TUE, open=50, high=50, low=50, close=50)],
        }
        accounts = build_portfolio_payload(state, quotes, FX, "2026-11-05 09:00")["accounts"]
        self.assertEqual(accounts["schwab"]["pendingTaxRefund"], 0.0)
        self.assertEqual(accounts["ibkr"]["pendingTaxRefund"], 1.8)  # 1 * 0.95 + 1 * 0.85
        self.assertEqual(accounts["all"]["pendingTaxRefund"], 1.8)

    def test_dividend_whitelist_and_default_10pct_estimated_net_yield(self):
        schwab = [
            event(MON, "DEPOSIT", 2000),
            event(MON, "BUY", 500, "GPIX", 10, 50),
            event(MON, "BUY", 500, "BOXX", 5, 100),
        ]
        state = {"wealthfolio_exported_rows": {"charles_schwab": schwab, "ibkr": []}}
        quotes = {
            "GPIX": [dict(time=MON, open=50, high=50, low=50, close=50), dict(time=TUE, open=50, high=50, low=50, close=50)],
            "BOXX": [dict(time=MON, open=100, high=100, low=100, close=100), dict(time=TUE, open=100, high=100, low=100, close=100)],
        }
        a = build_portfolio_payload(
            state, quotes, FX, "2026-11-05 09:00",
            dividends={"GPIX": {"2026-10-15": 0.5}, "BOXX": {"2026-10-15": 0.2}},
        )["accounts"]["all"]
        by_id = {h["id"]: h for h in a["holdings"]}
        self.assertTrue(by_id["GPIX"]["lastDiv"]["showDividend"])
        self.assertEqual(by_id["GPIX"]["lastDiv"]["monthlyGrossYield"], 1.0)
        self.assertIsNone(by_id["GPIX"]["lastDiv"]["monthlyNetYield"])
        self.assertEqual(by_id["GPIX"]["lastDiv"]["estimatedMonthlyNetYield"], 0.9)
        self.assertFalse(by_id["BOXX"]["lastDiv"]["showDividend"])

    def test_stock_events_include_transfer_and_dividend(self):
        a = portfolio(
            [event(TUE, "TRANSFER_IN", 100, "XYZ", 1, 100), event(WED, "DIVIDEND", 2, "XYZ"), event(WED, "TAX", 0.2, "XYZ")],
            [event(MON, "DEPOSIT", 100), event(MON, "BUY", 100, "XYZ", 1, 100), event(TUE, "TRANSFER_OUT", 100, "XYZ", 1, 100)],
            [(MON, 100), (TUE, 100), (WED, 100)],
        )["all"]
        sides = {ev["side"] for ev in a["stockEvents"]["XYZ"]}
        self.assertTrue({"B", "T", "D"}.issubset(sides))

    def test_day_security_pnl_follows_ibkr_daily_pnl_and_prior_total_value(self):
        schwab = [
            event(MON, "DEPOSIT", 1000),
            event(MON, "BUY", 200, "AAA", 2, 100),
            event(MON, "BUY", 100, "BBB", 1, 100),
            event(TUE, "SELL", 105, "BBB", 1, 105),
            event(TUE, "DIVIDEND", 4, "AAA"),
            event(TUE, "TAX", 0.4, "AAA"),
        ]
        state = {"wealthfolio_exported_rows": {"charles_schwab": schwab, "ibkr": []}}
        quotes = {
            "AAA": [dict(time=MON, open=100, high=100, low=100, close=100), dict(time=TUE, open=105, high=105, low=105, close=105)],
            "BBB": [dict(time=MON, open=100, high=100, low=100, close=100), dict(time=TUE, open=105, high=105, low=105, close=105)],
        }
        a = build_portfolio_payload(state, quotes, FX, "2026-11-05 09:00")["accounts"]["all"]
        self.assertEqual(a["priorTotalValue"], 1000.0)
        self.assertEqual(a["dayHoldingPnl"], 10.0)
        self.assertEqual(a["dayClosedPnl"], 5.0)
        self.assertEqual(a["daySecurityPnl"], 15.0)
        self.assertEqual(a["daySecurityPnlPct"], 1.5)
        self.assertEqual(a["dayPnl"], 18.6)
        self.assertEqual(a["totalDivGross"], 4.0)
        self.assertEqual(a["totalDivTax"], 0.4)
        self.assertEqual(a["totalDivNet"], 3.6)

    def test_holding_total_dividend_total_return_and_event_per_share(self):
        schwab = [
            event(MON, "DEPOSIT", 1000),
            event(MON, "BUY", 400, "SPYI", 8, 50),
            event(TUE, "SELL", 104, "SPYI", 2, 52),
            event(WED, "DIVIDEND", 3.0, "SPYI"),
            event(WED, "TAX", 0.3, "SPYI"),
        ]
        state = {"wealthfolio_exported_rows": {"charles_schwab": schwab, "ibkr": []}}
        quotes = {
            "SPYI": [
                dict(time=MON, open=50, high=50, low=50, close=50),
                dict(time=TUE, open=52, high=52, low=52, close=52),
                dict(time=WED, open=51, high=51, low=51, close=51),
            ],
        }
        a = build_portfolio_payload(
            state, quotes, FX, "2026-11-05 09:00",
            dividends={"SPYI": {WED: 0.5}},
        )["accounts"]["all"]
        spyi = a["holdings"][0]
        self.assertTrue(spyi["showTotalDividend"])
        self.assertEqual(spyi["totalDivGross"], 3.0)
        self.assertEqual(spyi["totalDivTax"], 0.3)
        self.assertEqual(spyi["totalDivNet"], 2.7)
        self.assertEqual(spyi["unrealized"], 6.0)
        self.assertEqual(spyi["realizedGain"], 4.0)
        self.assertEqual(spyi["totalReturn"], 12.7)
        self.assertEqual(spyi["totalReturnPct"], 4.23)
        div_ev = [ev for ev in a["stockEvents"]["SPYI"] if ev["side"] == "D"][0]
        self.assertEqual(div_ev["shares"], 6.0)
        self.assertEqual(div_ev["perShareGross"], 0.5)
        self.assertEqual(div_ev["perShareNet"], 0.45)


if __name__ == "__main__":
    unittest.main()
