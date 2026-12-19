import csv
import importlib.util
import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import date
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts' / 'tradingview_sync.py'
SPEC = importlib.util.spec_from_file_location('multi_broker_sync', SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)

IBKR_HEADER = 'Transaction History,Header,日期,账户,说明,交易类型,代码,数量,价格,Price Currency,总额,佣金,净额,汇率,交易费用,子类型,乘数\n'
IBKR_HISTORY = '''Statement,Header,域名称,域值
Statement,Data,WhenGenerated,"2026-11-17, 21:50:57 EST"
总结,Header,域名称,域值
总结,Data,基础货币,USD
总结,Data,期初现金,0
总结,Data,期末现金,22.55
''' + IBKR_HEADER + '''Transaction History,Data,2026-01-02,U***123,资金转入,存款,-,-,-,-,3000,-,3000,0.15,-,-,1
Transaction History,Data,2026-02-03,U***123,美元到账,外汇交易组成部分,USD.CNH,3005,7,CNH,-1,-2,-1,0.15,-,-,1
Transaction History,Data,2026-02-03,U***123,BOXX,买,BOXX,26,115.5,USD,-3003,0,-3003,1,-,-,1
Transaction History,Data,2026-11-16,U***123,美元到账,外汇交易组成部分,USD.CNH,2999.4,7,CNH,-1,-,-1,0.15,-,-,1
Transaction History,Data,2026-11-16,U***123,BOXX,买,BOXX,25,119.06,USD,-2976.5,-0.35,-2976.85,1,-,-,1
Transaction History,Data,2026-11-16,U***123,FX Translations P&L,调整,-,-,-,-,100,-,100,1,-,-,1
'''


def tv_row(symbol, side, qty, price, timestamp, fee='0'):
    return dict(zip(MODULE.TV_HEADERS, [symbol, side, qty, price, fee, timestamp]))


def write_rows(path, rows, headers=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=headers or MODULE.TV_HEADERS)
        writer.writeheader()
        writer.writerows(rows)


class BrokerParsingTests(unittest.TestCase):
    def test_ibkr_uses_dollar_leg_and_preserves_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'ibkr.csv'
            path.write_text(IBKR_HISTORY, encoding='utf-8')
            report = MODULE.load_broker_report(path, 'ibkr')
        transactions = MODULE.report_transactions(report)
        funding = [tx for tx in transactions if tx.action == 'USD Funding']
        self.assertEqual([Decimal(tx.amount) for tx in funding], [Decimal('3003'), Decimal('2999.4')])
        self.assertEqual(report['summary']['closing_cash'], '22.55')
        self.assertEqual(len(transactions), 4)
        self.assertTrue(all(tx.account == 'U***123' for tx in transactions))

    def test_non_usd_stock_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'ibkr.csv'
            path.write_text(IBKR_HISTORY.replace('26,115.5,USD', '26,115.5,HKD'), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, '美元'):
                MODULE.load_broker_report(path, 'ibkr')

    def test_unknown_ibkr_action_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'ibkr.csv'
            path.write_text(IBKR_HISTORY.replace('BOXX,买,BOXX', 'BOXX,未知动作,BOXX'), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, '未知动作'):
                MODULE.load_broker_report(path, 'ibkr')

    def test_settlement_difference_preserves_cash_and_price(self):
        tx = MODULE.NormalizedTransaction(date(2026, 11, 16), 'Buy', 'GOOG', '', '0.1', '281.354', '0', '-28.14', 'charles_schwab')
        entries = MODULE.project_transaction(tx, {'GOOG': 'NASDAQ:GOOG'})
        self.assertEqual(entries[0]['Fill Price'], '281.354')
        self.assertEqual(MODULE.portfolio_totals(entries)['cash'], Decimal('-28.14'))
        self.assertEqual(entries[1]['Side'], 'Taxes and fees')

    def test_rebate_is_cash_income(self):
        tx = MODULE.NormalizedTransaction(date(2026, 2, 3), 'Buy', 'BOXX', '', '2', '115.5', '-0.0032', '-230.9968', 'ibkr')
        rows = MODULE.project_transaction(tx, {'BOXX': 'CBOE:BOXX'})
        self.assertEqual(rows[0]['Commission'], '0')
        self.assertEqual(rows[1]['Side'], 'Income')
        self.assertEqual(MODULE.portfolio_totals(rows)['cash'], Decimal('-230.9968'))

    def test_number_rejects_nonfinite_values(self):
        for value in ('NaN', 'Infinity', '-Infinity'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                MODULE.normalize_number(value)

    def test_schwab_moneylink_and_interest_are_cash(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'schwab.csv'
            rows = [
                dict(zip(MODULE.SCHWAB_HEADERS, ['11/16/2026', 'MoneyLink Transfer', '', '', '', '', '', '$100'])),
                dict(zip(MODULE.SCHWAB_HEADERS, ['11/16/2026', 'Bank Interest', '', '', '', '', '', '$0.03'])),
            ]
            write_rows(path, rows, MODULE.SCHWAB_HEADERS)
            report = MODULE.load_broker_report(path, 'charles_schwab')
        transactions = MODULE.report_transactions(report)
        self.assertEqual([tx.action for tx in transactions], ['Deposit', 'Income'])
        projected = [row for tx in transactions for row in MODULE.project_transaction(tx, {})]
        self.assertEqual(MODULE.portfolio_totals(projected)['cash'], Decimal('100.03'))

    def test_atomic_writer_preserves_existing_file_on_replace_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'state.json'
            path.write_text('original', encoding='utf-8')
            with patch.object(MODULE.os, 'replace', side_effect=OSError('模拟写入中断')):
                with self.assertRaises(OSError):
                    MODULE.atomic_write_text(path, 'new')
            self.assertEqual(path.read_text(encoding='utf-8'), 'original')
            self.assertEqual(list(Path(directory).iterdir()), [path])

    def test_exchange_mapping_change_is_a_replacement(self):
        original = tv_row('CBOE:BOXX', 'Buy', '1', '119', '2026-11-16 00:00:00')
        corrected = {**original, 'Symbol': 'NYSE:BOXX'}
        self.assertEqual(MODULE.row_difference([corrected], [original]), [corrected])
        self.assertEqual(MODULE.row_difference([original], [corrected]), [original])


class CompactPolicyTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            tv_row('$CASH', 'Deposit', '1000', '', '2026-01-01 00:00:00', ''),
            tv_row('NASDAQ:GAIN', 'Buy', '2', '10', '2026-01-02 00:00:00', '1'),
            tv_row('NASDAQ:GAIN', 'Sell', '1', '13', '2026-01-03 00:00:00', '0.5'),
            tv_row('NASDAQ:GAIN', 'Dividend', '2', '', '2026-01-04 00:00:00', ''),
            tv_row('$CASH', 'Taxes and fees', '0.4', '', '2026-01-04 00:00:00', ''),
            tv_row('$CASH', 'Income', '0.01', '', '2026-01-04 00:00:01', ''),
            tv_row('$CASH', 'Taxes and fees', '0.02', '', '2026-01-04 00:00:02', ''),
            tv_row('NASDAQ:GAIN', 'Sell', '1', '15', '2026-01-05 00:00:00', '0.5'),
            tv_row('NASDAQ:LOSS', 'Buy', '1', '20', '2026-01-06 00:00:00', '0.1'),
            tv_row('NASDAQ:LOSS', 'Sell', '1', '18', '2026-01-07 00:00:00', '0.1'),
            tv_row('NASDAQ:FLAT', 'Buy', '1', '7', '2026-01-08 00:00:00'),
            tv_row('NASDAQ:FLAT', 'Sell', '1', '7', '2026-01-08 00:00:01'),
            tv_row('NASDAQ:ROUND', 'Buy', '1', '5', '2026-01-02 00:00:00'),
            tv_row('NASDAQ:ROUND', 'Sell', '1', '6', '2026-01-03 00:00:00'),
            tv_row('NASDAQ:ROUND', 'Buy', '1', '5', '2026-02-02 00:00:00'),
            tv_row('NASDAQ:ROUND', 'Sell', '1', '7', '2026-02-03 00:00:00'),
            tv_row('NASDAQ:ACTIVE', 'Buy', '2', '100', '2026-02-04 00:00:00', '0.2'),
            tv_row('$CASH', 'Withdrawal', '50', '', '2026-02-05 00:00:00', ''),
        ]
        self.entries = [
            {'broker': 'test', 'account': '', 'sources': [row['Symbol']], 'reason': row['Side'], 'row': row}
            for row in self.rows
        ]
        self.compact, self.summary = MODULE.build_compact_projection(self.entries, 10)
        self.compact_rows = [entry['row'] for entry in self.compact]

    def test_profit_loss_commission_and_cash_adjustments_are_counted_once(self):
        full = MODULE.portfolio_totals(self.rows)
        compact = MODULE.portfolio_totals(self.compact_rows)
        self.assertEqual(full, compact)
        self.assertEqual(full, {'cash': Decimal('758.19'), 'positions': {'NASDAQ:ACTIVE': Decimal('2')}})
        self.assertEqual(self.summary['omitted_cash'], Decimal('8.8'))
        # Equal holdings, cash and funding preserve gain at any common current market price.
        for price in (Decimal('90'), Decimal('110')):
            full_gain = full['cash'] + full['positions']['NASDAQ:ACTIVE'] * price - Decimal('950')
            compact_gain = compact['cash'] + compact['positions']['NASDAQ:ACTIVE'] * price - Decimal('950')
            self.assertEqual(full_gain, compact_gain)
        self.assertEqual(full_gain, Decimal('28.19'))
        MODULE.validate_compact_projection(self.rows, self.compact_rows, 10)

    def test_reentry_and_partial_sales_are_summarized_at_each_symbols_final_trade(self):
        folded = [entry for entry in self.compact if '已实现现金损益折算' in entry['reason']]
        values = {
            entry['sources'][0]: (entry['row']['Side'], entry['row']['Qty'], entry['row']['Closing Time'][:10])
            for entry in folded
        }
        self.assertEqual(values, {
            'NASDAQ:GAIN': ('Income', '6', '2026-01-05'),
            'NASDAQ:LOSS': ('Taxes and fees', '2.2', '2026-01-07'),
            'NASDAQ:ROUND': ('Income', '3', '2026-02-03'),
        })
        self.assertFalse(any('NASDAQ:FLAT' in entry['sources'] for entry in self.compact))

    def test_dividends_and_original_cash_keep_their_dates(self):
        dividends = [entry['row'] for entry in self.compact if '分红折算' in entry['reason']]
        self.assertEqual(dividends, [tv_row('$CASH', 'Income', '2', '', '2026-01-04 00:00:00', '')])
        original_cash = [row for row in self.rows if row['Symbol'] == '$CASH']
        self.assertEqual(MODULE.row_difference(original_cash, self.compact_rows), [])
        self.assertEqual(self.entries[-1]['row'], self.rows[-1])

    def test_validation_rejects_cash_positions_extra_symbols_and_changed_cost(self):
        for kind, message in (
            ('cash', '现金'), ('position', '持仓'), ('extra_symbol', '证券集合'), ('cost', '原始交易'),
        ):
            with self.subTest(kind=kind):
                rows = [dict(row) for row in self.compact_rows]
                if kind == 'cash':
                    rows.append(tv_row('$CASH', 'Income', '1', '', '2026-02-06 00:00:00', ''))
                elif kind == 'position':
                    active = next(row for row in rows if row['Symbol'] == 'NASDAQ:ACTIVE')
                    active['Qty'] = '3'
                elif kind == 'extra_symbol':
                    rows.append(tv_row('NASDAQ:OLD', 'Dividend', '0', '', '2026-02-06 00:00:00', ''))
                else:
                    active = next(row for row in rows if row['Symbol'] == 'NASDAQ:ACTIVE')
                    active['Fill Price'] = '101'
                    rows.append(tv_row('$CASH', 'Income', '2', '', '2026-02-06 00:00:00', ''))
                with self.assertRaisesRegex(ValueError, message):
                    MODULE.validate_compact_projection(self.rows, rows, 10)

    def test_validation_preserves_funding_and_original_fee_dates(self):
        for kind, message in (('deposit', '出入金'), ('fee_date', '原始现金')):
            with self.subTest(kind=kind):
                rows = [dict(row) for row in self.compact_rows]
                if kind == 'deposit':
                    next(row for row in rows if row['Side'] == 'Deposit')['Side'] = 'Income'
                else:
                    fee = next(row for row in rows if row['Side'] == 'Taxes and fees' and row['Qty'] == '0.4')
                    fee['Closing Time'] = '2026-02-06 00:00:00'
                with self.assertRaisesRegex(ValueError, message):
                    MODULE.validate_compact_projection(self.rows, rows, 10)

    def test_validation_rejects_excess_symbols(self):
        with self.assertRaisesRegex(ValueError, '上限'):
            MODULE.validate_compact_projection(self.rows, self.compact_rows, 0)

    def test_increment_keeps_cash_entry_distinct_from_existing_fold(self):
        baseline = [tv_row('$CASH', 'Income', '5', '', '2026-11-16 00:00:00', '')]
        added = [dict(baseline[0])]
        full = [tv_row('$CASH', 'Income', '10', '', '2026-11-16 00:00:00', '')]
        change = MODULE.prepare_tradingview_increment(baseline, added, [], full, full, 10)
        self.assertFalse(change['requires_replace'])
        self.assertEqual(change['added'][0]['Closing Time'], '2026-11-16 00:00:01')
        self.assertEqual(MODULE.portfolio_totals(change['rows']), MODULE.portfolio_totals(full))

    def test_backfill_inside_folded_history_rebuilds_position_cost(self):
        deposit = tv_row('$CASH', 'Deposit', '1000', '', '2026-01-01 00:00:00', '')
        old_buy = tv_row('NASDAQ:OLD', 'Buy', '1', '10', '2026-01-02 00:00:00')
        old_sell = tv_row('NASDAQ:OLD', 'Sell', '1', '20', '2026-01-04 00:00:00')
        backfill = tv_row('NASDAQ:OLD', 'Buy', '1', '15', '2026-01-01 00:00:01')
        baseline = [deposit, tv_row('$CASH', 'Income', '10', '', '2026-01-04 00:00:00', '')]
        full = [deposit, old_buy, old_sell, backfill]
        change = MODULE.prepare_tradingview_increment(baseline, [backfill], [], full, full, 10)
        self.assertTrue(change['requires_replace'])
        self.assertIn('历史补录', change['reason'])


class OutputFormattingTests(unittest.TestCase):
    def test_broker_totals_apply_transfers_without_changing_cash(self):
        rows = [
            ('charles_schwab', tv_row('CBOE:BOXX', 'Sell', '2', '116', '2026-03-09 00:00:00')),
            ('ibkr', tv_row('CBOE:BOXX', 'Buy', '26', '115.5', '2026-02-03 00:00:00')),
            ('ibkr', tv_row('$CASH', 'Deposit', '3003', '', '2026-02-03 00:00:00', '')),
        ]
        state = {
            'projection': [{'broker': broker, 'row': row} for broker, row in rows],
            'transfers': [{'from_broker': 'ibkr', 'to_broker': 'charles_schwab', 'symbol_raw': 'BOXX', 'quantity': '26'}],
        }
        totals = MODULE.collect_broker_totals(state, {'BOXX': 'CBOE:BOXX'})
        self.assertEqual(totals['charles_schwab'], {'cash': Decimal('232'), 'positions': {'CBOE:BOXX': Decimal('24')}})
        self.assertEqual(totals['ibkr'], {'cash': Decimal('0'), 'positions': {}})

    def test_reference_prices_use_latest_trade_across_accounts(self):
        rows = [
            tv_row('NASDAQ:SMALL', 'Buy', '1', '50', '2026-01-01 00:00:00'),
            tv_row('NASDAQ:SMALL', 'Sell', '1', '100', '2026-01-02 00:00:00'),
            tv_row('NASDAQ:SMALL', 'Dividend', '5', '', '2026-01-03 00:00:00', ''),
        ]
        self.assertEqual(MODULE.latest_trade_prices(rows), {'NASDAQ:SMALL': Decimal('100')})

    def test_weights_use_amounts_and_sort_before_percentage_rounding(self):
        positions = {'NASDAQ:Z': Decimal('1'), 'NASDAQ:A': Decimal('1'), 'NASDAQ:B': Decimal('1')}
        for prices, expected_order in (
            ({'NASDAQ:Z': Decimal('10'), 'NASDAQ:A': Decimal('14'), 'NASDAQ:B': Decimal('976')}, ['NASDAQ:Z', 'NASDAQ:A', 'NASDAQ:B']),
            ({'NASDAQ:Z': Decimal('10'), 'NASDAQ:A': Decimal('10'), 'NASDAQ:B': Decimal('980')}, ['NASDAQ:A', 'NASDAQ:Z', 'NASDAQ:B']),
        ):
            with self.subTest(prices=prices):
                holdings = MODULE.estimate_holding_weights(positions, prices)
                self.assertEqual([symbol for symbol, _, _ in holdings], expected_order)
                self.assertEqual(sum(weight for _, _, weight in holdings), Decimal('1'))

    def test_account_table_formats_quantity_cash_and_integer_weights(self):
        accounts = {
            'charles_schwab': {'cash': Decimal('143.77000'), 'positions': {'NASDAQ:SMALL': Decimal('0.4'), 'NASDAQ:BIG': Decimal('1')}},
            'ibkr': {'cash': Decimal('57.28410064'), 'positions': {'NASDAQ:SMALL': Decimal('25')}},
        }
        prices = {'NASDAQ:SMALL': Decimal('100'), 'NASDAQ:BIG': Decimal('960')}
        stream = io.StringIO()
        with redirect_stdout(stream):
            MODULE.print_account_holdings(accounts, prices)
        text = stream.getvalue()
        self.assertIn('嘉信 | 现金 $143.77', text)
        self.assertIn('盈透 | 现金 $57.28', text)
        self.assertIn('估算占比', text)
        self.assertEqual([line.split() for line in text.splitlines() if line.startswith('SMALL')], [['SMALL', '0.4', '4%'], ['SMALL', '25', '100%']])
        self.assertNotIn('NASDAQ:', text)

    def test_missing_reference_price_and_empty_account_are_readable(self):
        accounts = {
            'charles_schwab': {'cash': Decimal('0'), 'positions': {'NASDAQ:UNKNOWN': Decimal('2')}},
            'ibkr': {'cash': Decimal('5'), 'positions': {}},
        }
        stream = io.StringIO()
        with redirect_stdout(stream):
            MODULE.print_account_holdings(accounts, {})
        text = stream.getvalue()
        self.assertIn('—', text)
        self.assertIn('暂无持仓', text)
        self.assertEqual(MODULE.estimate_holding_weights({'NASDAQ:ZERO': Decimal('1')}, {'NASDAQ:ZERO': Decimal('0')}), [('NASDAQ:ZERO', Decimal('1'), None)])


class SyncIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        templates = self.root / 'data/templates/tradingview'
        templates.mkdir(parents=True)
        write_rows(templates / 'tradingview_template.csv', [])
        (templates / 'symbol_map.json').write_text('{"BOXX":"CBOE:BOXX"}', encoding='utf-8')
        self.output = self.root / 'data/tradingview'
        self.full_dir = self.output / 'full'
        self.increment_dir = self.output / 'increment'
        self.state_dir = self.root / 'data/state'
        rows = [
            tv_row('CBOE:BOXX', 'Buy', '26', '115.5', '2026-02-03 14:30:00'),
            tv_row('$CASH', 'Deposit', '3037.72', '', '2026-02-03 14:30:00', ''),
            tv_row('CBOE:BOXX', 'Sell', '2', '116', '2026-03-09 00:00:00'),
        ]
        write_rows(self.full_dir / 'tradingview_full_latest_2026-11-17.csv', rows)
        self.snapshot = self.full_dir / 'tradingview_full_2026-09-30.csv'
        write_rows(self.snapshot, rows)
        self.original_snapshot = self.snapshot.read_bytes()
        broker = self.root / 'data/transactions/ibkr'
        broker.mkdir(parents=True)
        (broker / 'annual.csv').write_text(IBKR_HISTORY, encoding='utf-8')
        (broker / 'weekly.csv').write_text(IBKR_HISTORY, encoding='utf-8')
        schwab = self.root / 'data/transactions/charles_schwab/schwab.csv'
        write_rows(schwab, [dict(zip(MODULE.SCHWAB_HEADERS, ['03/09/2026', 'Sell', 'BOXX', 'BOXX', '2', '$116', '', '$232']))], MODULE.SCHWAB_HEADERS)

    def run_sync(self, *args, success=True):
        result = subprocess.run([sys.executable, str(SCRIPT), *args], cwd=self.root, capture_output=True, text=True)
        if success:
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0)
        return result

    def files(self):
        return {str(p.relative_to(self.root)): p.read_bytes() for p in self.root.rglob('*') if p.is_file()}

    def full_rows(self):
        path = self.full_dir / 'tradingview_full_latest.csv'
        self.assertTrue(path.exists())
        self.assertEqual(list(self.full_dir.glob('tradingview_full_latest_*.csv')), [])
        return MODULE.read_csv_rows(path, MODULE.TV_HEADERS, '测试全量')

    def compact_rows(self):
        path = self.full_dir / 'tradingview_compact_latest.csv'
        self.assertTrue(path.exists())
        self.assertEqual(list(self.full_dir.glob('tradingview_compact_latest_*.csv')), [])
        return MODULE.read_csv_rows(path, MODULE.TV_HEADERS, '测试兼容全量')

    def append_ibkr_trade(self, day, side, symbol, quantity, price):
        amount = Decimal(quantity) * Decimal(price) * (-1 if side == '买' else 1)
        path = self.root / 'data/transactions/ibkr/annual.csv'
        with path.open('a', encoding='utf-8') as stream:
            stream.write(f'Transaction History,Data,{day},U***123,{symbol},{side},{symbol},{quantity},{price},USD,{amount},0,{amount},1,-,-,1\n')
        map_path = self.root / 'data/templates/tradingview/symbol_map.json'
        mapping = json.loads(map_path.read_text(encoding='utf-8'))
        mapping.setdefault(symbol, f'NASDAQ:{symbol}')
        map_path.write_text(json.dumps(mapping), encoding='utf-8')

    def test_regular_increment_appends_to_compact_baseline(self):
        self.run_sync()
        baseline = self.compact_rows()
        self.append_ibkr_trade('2026-11-18', '买', 'BOXX', '1', '120')
        result = self.run_sync()
        paths = list(self.increment_dir.glob('tradingview_increment_*_tv*.csv'))
        self.assertEqual(len(paths), 1)
        added = MODULE.read_csv_rows(paths[0], MODULE.TV_HEADERS, '增量')
        self.assertEqual(len(added), 1)
        self.assertEqual(MODULE.portfolio_totals(baseline + added), MODULE.portfolio_totals(self.full_rows()))
        self.assertIn('保留现有交易历史合并导入', result.stdout)
        self.assertIn('data/tradingview/increment/', result.stdout)

    def test_default_output_is_account_summary_without_diagnostics(self):
        self.run_sync()
        result = self.run_sync()
        self.assertIn('同步完成 · 新增 0 条', result.stdout)
        self.assertIn('嘉信 | 现金 $232.00', result.stdout)
        self.assertIn('盈透 | 现金 $22.55', result.stdout)
        self.assertIn('TV 累计品种 1/10 · 合并现金 $254.55', result.stdout)
        self.assertIn('输出目录  data/tradingview/', result.stdout)
        for hidden in ('交易流水：', '精确值', '精度口径', '报表核对', '兼容文件已清仓折算品种', '输出文件：', self.temp.name):
            self.assertNotIn(hidden, result.stdout)

    def test_verbose_output_includes_sources_and_exact_reconciliation(self):
        result = self.run_sync('--verbose')
        self.assertIn('嘉信 | 现金 $232.00', result.stdout)
        self.assertIn('详细信息', result.stdout)
        self.assertIn('交易流水：', result.stdout)
        self.assertIn('精确值', result.stdout)
        self.assertIn('报表核对', result.stdout)
        self.assertIn('精度口径', result.stdout)

    def test_dry_run_output_marks_planned_import_and_writes_nothing(self):
        before = self.files()
        result = self.run_sync('--dry-run', '--verbose')
        self.assertIn('检查完成 · 预计新增', result.stdout)
        self.assertIn('预计生成兼容全量', result.stdout)
        self.assertNotIn('同步完成', result.stdout)
        self.assertNotIn('- 输出文件：', result.stdout)
        self.assertEqual(self.files(), before)

    def test_skip_maintenance_does_not_claim_a_full_file_was_generated(self):
        result = self.run_sync('--skip-full-maintenance')
        self.assertIn('常规同步生成兼容全量', result.stdout)
        self.assertNotIn('上传兼容全量', result.stdout)

    def test_full_only_mode_has_account_summary_and_combined_cash(self):
        result = self.run_sync('--compact-holding-limit', '0')
        self.assertIn('嘉信 | 现金 $232.00', result.stdout)
        self.assertIn('合并现金 $254.55', result.stdout)
        self.assertNotIn('TV 累计品种', result.stdout)

    def test_closed_symbol_keeps_its_native_history_in_increment_stream(self):
        self.run_sync()
        baseline = self.compact_rows()
        self.append_ibkr_trade('2026-11-18', '买', 'TEST', '1', '10')
        self.run_sync()
        self.append_ibkr_trade('2026-11-19', '卖', 'TEST', '1', '11')
        result = self.run_sync()
        increments = [row for p in self.increment_dir.glob('tradingview_increment_*_tv*.csv') for row in MODULE.read_csv_rows(p, MODULE.TV_HEADERS, '增量')]
        self.assertCountEqual([r['Side'] for r in increments if r['Symbol'] == 'NASDAQ:TEST'], ['Buy', 'Sell'])
        self.assertEqual(MODULE.portfolio_totals(baseline + increments), MODULE.portfolio_totals(self.full_rows()))
        state = json.loads((self.state_dir / 'sync_state.json').read_text())
        self.assertFalse(state['last_tv_change']['requires_replace'])
        self.assertIn('TV 累计品种 2/10', result.stdout)
        self.assertNotIn('NASDAQ:TEST', {r['Symbol'] for r in self.compact_rows()})

    def test_symbol_limit_resets_increment_baseline_to_compact(self):
        self.run_sync('--compact-holding-limit', '2')
        self.append_ibkr_trade('2026-11-18', '买', 'TEST', '1', '10')
        self.run_sync('--compact-holding-limit', '2')
        self.append_ibkr_trade('2026-11-19', '卖', 'TEST', '1', '11')
        self.run_sync('--compact-holding-limit', '2')
        self.append_ibkr_trade('2026-11-20', '买', 'OTHER', '1', '12')
        result = self.run_sync('--compact-holding-limit', '2')
        state = json.loads((self.state_dir / 'sync_state.json').read_text())
        self.assertTrue(state['last_tv_change']['requires_replace'])
        self.assertEqual(state['tv_exported_rows'], self.compact_rows())
        self.assertIn('累计证券为 3 个', result.stdout)
        self.assertEqual(list(self.increment_dir.glob('tradingview_increment_2026-11-20*.csv')), [])

    def test_reentry_in_previously_folded_symbol_adds_only_new_trade(self):
        self.append_ibkr_trade('2026-11-14', '买', 'TEST', '1', '10')
        self.append_ibkr_trade('2026-11-15', '卖', 'TEST', '1', '11')
        self.run_sync()
        baseline = self.compact_rows()
        self.assertNotIn('NASDAQ:TEST', {r['Symbol'] for r in baseline})
        self.append_ibkr_trade('2026-11-18', '买', 'TEST', '1', '12')
        self.run_sync()
        paths = list(self.increment_dir.glob('tradingview_increment_*_tv*.csv'))
        added = MODULE.read_csv_rows(paths[0], MODULE.TV_HEADERS, '增量')
        self.assertEqual([(r['Side'], r['Fill Price']) for r in added], [('Buy', '12')])
        self.assertEqual(MODULE.portfolio_totals(baseline + added), MODULE.portfolio_totals(self.full_rows()))

    def test_manual_reset_starts_separate_increment_generation(self):
        self.run_sync()
        self.append_ibkr_trade('2026-11-18', '买', 'TEST', '1', '10')
        self.run_sync()
        before = json.loads((self.state_dir / 'sync_state.json').read_text())
        result = self.run_sync('--reset-tradingview-baseline')
        after = json.loads((self.state_dir / 'sync_state.json').read_text())
        self.assertEqual(after['tv_export_generation'], before['tv_export_generation'] + 1)
        self.assertEqual(after['tv_exported_rows'], self.compact_rows())
        self.assertIn('已指定重建', result.stdout)

    def test_old_ledger_gets_compact_increment_baseline(self):
        self.run_sync()
        state_path = self.state_dir / 'sync_state.json'
        state = json.loads(state_path.read_text())
        for key in ('tv_exported_rows', 'tv_export_generation', 'last_tv_change'):
            state.pop(key, None)
        state_path.write_text(json.dumps(state), encoding='utf-8')
        baseline = self.compact_rows()
        self.append_ibkr_trade('2026-11-18', '买', 'BOXX', '1', '120')
        self.run_sync()
        increments = [r for p in self.increment_dir.glob('tradingview_increment_*_tv*.csv') for r in MODULE.read_csv_rows(p, MODULE.TV_HEADERS, '增量')]
        self.assertEqual(MODULE.portfolio_totals(baseline + increments), MODULE.portfolio_totals(self.full_rows()))

    def test_historical_correction_requires_compact_replacement(self):
        self.run_sync()
        path = self.root / 'data/transactions/ibkr/annual.csv'
        corrected = IBKR_HISTORY.replace('21:50:57', '22:50:57').replace('25,119.06', '25,119.07').replace('-2976.5,-0.35,-2976.85', '-2976.75,-0.35,-2977.10')
        path.write_text(corrected, encoding='utf-8')
        result = self.run_sync()
        state = json.loads((self.state_dir / 'sync_state.json').read_text())
        self.assertTrue(state['last_tv_change']['requires_replace'])
        self.assertIn('完整历史存在修正', result.stdout)
        self.assertEqual(list(self.increment_dir.glob('tradingview_increment_*_tv*.csv')), [])

    def test_compact_projection_folds_closed_symbols_into_cash(self):
        rows = [
            tv_row('$CASH', 'Deposit', '100', '', '2026-01-02 00:00:00', ''),
            tv_row('NASDAQ:OLD', 'Buy', '1', '10', '2026-01-03 00:00:00'),
            tv_row('NASDAQ:OLD', 'Sell', '1', '12', '2026-01-04 00:00:00'),
            tv_row('NASDAQ:OLD', 'Dividend', '1', '', '2026-01-04 00:00:00', ''),
            tv_row('NASDAQ:ACTIVE', 'Buy', '2', '20', '2026-01-05 00:00:00'),
        ]
        entries = [
            {'broker': 'test', 'account': '', 'sources': ['test'], 'reason': row['Side'], 'row': row}
            for row in rows
        ]

        compact, summary = MODULE.build_compact_projection(entries, 10)
        totals = MODULE.portfolio_totals(entry['row'] for entry in compact)

        self.assertEqual(totals['cash'], Decimal('63'))
        self.assertEqual(totals['positions'], {'NASDAQ:ACTIVE': Decimal('2')})
        self.assertEqual(
            {entry['row']['Symbol'] for entry in compact if entry['row']['Symbol'] != '$CASH'},
            {'NASDAQ:ACTIVE'},
        )
        self.assertEqual(summary['omitted_symbols'], ['NASDAQ:OLD'])

    def test_compact_projection_rejects_active_symbols_over_limit(self):
        rows = [
            tv_row('NASDAQ:A', 'Buy', '1', '10', '2026-01-02 00:00:00'),
            tv_row('NASDAQ:B', 'Buy', '1', '10', '2026-01-03 00:00:00'),
        ]
        entries = [
            {'broker': 'test', 'account': '', 'sources': ['test'], 'reason': row['Side'], 'row': row}
            for row in rows
        ]

        with self.assertRaisesRegex(ValueError, '当前持仓品种数'):
            MODULE.build_compact_projection(entries, 1)

    def test_sync_writes_compact_file_with_same_cash_and_positions(self):
        self.run_sync()

        full_totals = MODULE.portfolio_totals(self.full_rows())
        compact_totals = MODULE.portfolio_totals(self.compact_rows())
        self.assertEqual(compact_totals, full_totals)
        self.assertLessEqual(
            len({row['Symbol'] for row in self.compact_rows() if row['Symbol'] != '$CASH'}),
            10,
        )

    def test_zero_compact_limit_disables_compact_output(self):
        self.run_sync('--compact-holding-limit', '0')

        self.assertFalse((self.full_dir / 'tradingview_compact_latest.csv').exists())
        self.assertEqual(list(self.full_dir.glob('tradingview_compact_latest_*.csv')), [])

    def test_invalid_compact_projection_fails_before_writing(self):
        self.run_sync()
        before = self.files()
        build_compact = MODULE.build_compact_projection

        def invalid_compact(entries, max_symbols):
            compact, summary = build_compact(entries, max_symbols)
            compact.append({
                'broker': 'test', 'account': '', 'sources': [], 'reason': '模拟错误折算',
                'row': tv_row('$CASH', 'Income', '1', '', '2026-11-17 00:00:00', ''),
            })
            return compact, summary

        original_cwd = Path.cwd()
        try:
            MODULE.os.chdir(self.root)
            with patch.object(sys, 'argv', ['tradingview_sync.py']), patch.object(MODULE, 'build_compact_projection', side_effect=invalid_compact):
                with self.assertRaisesRegex(ValueError, '现金'):
                    MODULE.main()
        finally:
            MODULE.os.chdir(original_cwd)
        self.assertEqual(self.files(), before)

    def test_migration_overlap_balances_and_repeat(self):
        result = self.run_sync()
        self.assertIn('替换全部交易历史', result.stdout)
        rows = self.full_rows()
        totals = MODULE.portfolio_totals(rows)
        self.assertEqual(totals['cash'], Decimal('254.55'))
        self.assertEqual(totals['positions'], {'CBOE:BOXX': Decimal('49')})
        self.assertEqual(len([r for r in rows if r['Side'] == 'Buy']), 2)
        self.assertFalse(any(r['Qty'] == '3037.72' for r in rows))
        self.assertEqual(self.snapshot.read_bytes(), self.original_snapshot)
        self.assertIn('嘉信 | 现金 $232.00', result.stdout)
        self.assertIn('盈透 | 现金 $22.55', result.stdout)
        before = self.files()
        second = self.run_sync()
        self.assertIn('同步完成 · 新增 0 条', second.stdout)
        self.assertEqual(self.files(), before)

    def test_dry_run_writes_nothing_including_unknown_mapping(self):
        path = self.root / 'data/transactions/ibkr/annual.csv'
        path.write_text(IBKR_HISTORY.replace('BOXX', 'NEW'), encoding='utf-8')
        before = self.files()
        self.run_sync('--dry-run', '--unknown-symbol-exchange', 'NYSE')
        self.assertEqual(self.files(), before)

    def test_identical_fills_survive_overlapping_exports(self):
        path = self.root / 'data/transactions/ibkr/annual.csv'
        line = next(line for line in IBKR_HISTORY.splitlines() if ',25,119.06,' in line)
        path.write_text(IBKR_HISTORY + line + '\n', encoding='utf-8')
        self.run_sync()
        rows = [r for r in self.full_rows() if r['Side'] == 'Buy' and r['Qty'] == '25']
        self.assertEqual(len(rows), 2)
        self.assertEqual(len({r['Closing Time'] for r in rows}), 2)
        before = self.files()
        self.run_sync()
        self.assertEqual(self.files(), before)

    def test_missing_projection_recovers_from_state(self):
        self.run_sync()
        expected = self.full_rows()
        (self.full_dir / 'tradingview_full_latest.csv').unlink()
        self.run_sync()
        self.assertEqual(self.full_rows(), expected)

    def test_newer_report_corrects_overlap_instead_of_adding_old_fill(self):
        path = self.root / 'data/transactions/ibkr/weekly.csv'
        corrected = IBKR_HISTORY.replace('21:50:57', '22:50:57').replace('25,119.06', '25,119.07').replace('-2976.5,-0.35,-2976.85', '-2976.75,-0.35,-2977.10')
        path.write_text(corrected, encoding='utf-8')
        self.run_sync()
        rows = [r for r in self.full_rows() if r['Side'] == 'Buy' and r['Qty'] == '25']
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['Fill Price'], '119.07')

    def test_historical_fill_is_imported_after_newer_activity(self):
        self.run_sync()
        path = self.root / 'data/transactions/ibkr/annual.csv'
        line = 'Transaction History,Data,2026-06-01,U***123,BOXX,买,BOXX,1,116,USD,-116,0,-116,1,-,-,1\n'
        path.write_text(IBKR_HISTORY + line, encoding='utf-8')
        self.run_sync()
        self.assertTrue(any(r['Closing Time'][:10] == '2026-06-01' and r['Qty'] == '1' for r in self.full_rows()))

    def test_single_broker_refresh_preserves_other_broker(self):
        self.run_sync()
        expected = self.full_rows()
        self.run_sync('--broker', 'ibkr')
        self.assertEqual(self.full_rows(), expected)

    def test_overwritten_rolling_export_keeps_earlier_history(self):
        (self.root / 'data/transactions/ibkr/weekly.csv').unlink()
        self.run_sync()
        expected = self.full_rows()
        path = self.root / 'data/transactions/ibkr/annual.csv'
        short_report = '\n'.join(line for line in IBKR_HISTORY.splitlines() if '2026-01-02,' not in line and '2026-02-03,' not in line)
        path.write_text(short_report.replace('21:50:57', '22:50:57') + '\n', encoding='utf-8')
        self.run_sync()
        self.assertEqual(self.full_rows(), expected)

    def test_declared_period_allows_removing_boundary_trade(self):
        self.run_sync()
        path = self.root / 'data/transactions/ibkr/weekly.csv'
        corrected = '\n'.join(line for line in IBKR_HISTORY.splitlines() if '2026-01-02,' not in line and '2026-02-03,' not in line)
        corrected = corrected.replace(IBKR_HEADER, 'Statement,Data,Period,"十一月 16, 2025 - 十一月 16, 2026"\n' + IBKR_HEADER)
        path.write_text(corrected.replace('21:50:57', '22:50:57') + '\n', encoding='utf-8')
        self.run_sync()
        self.assertFalse(any(r['Side'] == 'Buy' and r['Qty'] == '26' for r in self.full_rows()))

    def test_projection_write_failure_is_recoverable(self):
        arguments = ['tradingview_sync.py']
        original_cwd = Path.cwd()
        try:
            MODULE.os.chdir(self.root)
            with patch.object(sys, 'argv', arguments), patch.object(MODULE, 'write_csv_rows', side_effect=OSError('模拟 CSV 写入中断')):
                with self.assertRaises(OSError):
                    MODULE.main()
        finally:
            MODULE.os.chdir(original_cwd)
        self.assertTrue((self.state_dir / 'sync_state.json').exists())
        self.run_sync()
        self.assertEqual(MODULE.portfolio_totals(self.full_rows())['cash'], Decimal('254.55'))

    def test_schwab_same_day_newer_export_replaces_corrected_fill(self):
        for timestamp, price in [('090000', '100'), ('150000', '101')]:
            path = self.root / f'data/transactions/charles_schwab/Individual_XXX389_Transactions_20261117-{timestamp}.csv'
            write_rows(path, [dict(zip(MODULE.SCHWAB_HEADERS, ['11/16/2026', 'Buy', 'BOXX', 'BOXX', '1', price, '', '-' + price]))], MODULE.SCHWAB_HEADERS)
        self.run_sync()
        fills = [r for r in self.full_rows() if r['Side'] == 'Buy' and r['Qty'] == '1']
        self.assertEqual([r['Fill Price'] for r in fills], ['101'])

    def test_numeric_format_differences_get_unique_import_times(self):
        for path in (self.root / 'data/transactions/ibkr').glob('*.csv'):
            text = IBKR_HISTORY.replace('25,119.06', '1,119.06').replace('-2976.5,-0.35,-2976.85', '-119.06,-0.35,-119.41')
            path.write_text(text, encoding='utf-8')
        path = self.root / 'data/transactions/charles_schwab/schwab.csv'
        with path.open(encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.DictReader(stream))
        rows.append(dict(zip(MODULE.SCHWAB_HEADERS, ['11/16/2026', 'Buy', 'BOXX', '', '1.0', '119.06', '0.35', '-119.41'])))
        write_rows(path, rows, MODULE.SCHWAB_HEADERS)
        self.run_sync()
        fills = [r for r in self.full_rows() if r['Side'] == 'Buy' and MODULE.normalize_number(r['Qty']) == '1']
        self.assertEqual(len(fills), 2)
        self.assertEqual(len({r['Closing Time'] for r in fills}), 2)

    def test_new_input_after_failed_export_keeps_pending_increment(self):
        self.run_sync()
        path = self.root / 'data/transactions/ibkr/annual.csv'
        first_line = 'Transaction History,Data,2026-11-18,U***123,BOXX,买,BOXX,1,120,USD,-120,0,-120,1,-,-,1\n'
        second_line = 'Transaction History,Data,2026-11-19,U***123,BOXX,买,BOXX,1,121,USD,-121,0,-121,1,-,-,1\n'
        path.write_text(IBKR_HISTORY + first_line, encoding='utf-8')
        original_cwd = Path.cwd()
        try:
            MODULE.os.chdir(self.root)
            with patch.object(sys, 'argv', ['tradingview_sync.py']), patch.object(MODULE, 'write_csv_rows', side_effect=OSError('模拟 CSV 写入中断')):
                with self.assertRaises(OSError):
                    MODULE.main()
        finally:
            MODULE.os.chdir(original_cwd)
        path.write_text(IBKR_HISTORY + first_line + second_line, encoding='utf-8')
        self.run_sync()
        increments = [r for p in self.increment_dir.glob('tradingview_increment_*.csv') for r in MODULE.read_csv_rows(p, MODULE.TV_HEADERS, '增量')]
        self.assertEqual({r['Closing Time'][:10] for r in increments}, {'2026-11-18', '2026-11-19'})

    def test_same_date_increment_batches_are_retained(self):
        self.run_sync()
        path = self.root / 'data/transactions/ibkr/annual.csv'
        first_line = 'Transaction History,Data,2026-11-18,U***123,BOXX,买,BOXX,1,120,USD,-120,0,-120,1,-,-,1\n'
        second_line = 'Transaction History,Data,2026-11-18,U***123,BOXX,买,BOXX,2,121,USD,-242,0,-242,1,-,-,1\n'
        path.write_text(IBKR_HISTORY + first_line, encoding='utf-8')
        self.run_sync()
        path.write_text(IBKR_HISTORY + first_line + second_line, encoding='utf-8')
        self.run_sync()
        increments = [r for p in self.increment_dir.glob('tradingview_increment_*.csv') for r in MODULE.read_csv_rows(p, MODULE.TV_HEADERS, '增量')]
        self.assertEqual(sum(Decimal(r['Qty']) for r in increments if r['Side'] == 'Buy'), Decimal('3'))

    def test_transactions_requires_explicit_broker(self):
        result = self.run_sync('--transactions', 'annual.csv', success=False)
        self.assertIn('--broker', result.stderr)

    def test_placeholder_broker_reports_chinese_error(self):
        result = self.run_sync('--broker', 'yinhe', success=False)
        self.assertIn('尚未实现', result.stderr)

    def test_cli_usage_errors_use_chinese(self):
        result = self.run_sync('--unknown-option', success=False)
        self.assertIn('用法：', result.stderr)
        self.assertIn('错误：无法识别的参数', result.stderr)

    def test_increment_only_does_not_advance_state(self):
        before = self.files()
        self.run_sync('--skip-full-maintenance')
        self.assertFalse((self.state_dir / 'sync_state.json').exists())
        for name, content in before.items():
            self.assertEqual((self.root / name).read_bytes(), content)


if __name__ == '__main__':
    unittest.main(verbosity=2)
