#!/usr/bin/env python3
"""从 dividends/备兑期权ETF - 分红数据统计.xlsx 生成 TradingView 风格的模拟收益单页 HTML（dividends/index.html）。"""

from __future__ import annotations

import json
import zipfile
import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
XLSX_PATH = ROOT / "dividends" / "备兑期权ETF - 分红数据统计.xlsx"
HTML_OUT = ROOT / "dividends" / "index.html"
NS = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def read_excel_metrics(xlsx_path: Path) -> dict:
    with zipfile.ZipFile(xlsx_path) as z:
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        rid_to_target = {
            rel.attrib["Id"]: "xl/" + rel.attrib["Target"].lstrip("/")
            for rel in rels.findall("{http://schemas.openxmlformats.org/package/2006/relationships}Relationship")
        }
        sheet_paths = {}
        for sh in wb.findall(".//s:sheet", NS):
            rid = sh.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]
            sheet_paths[sh.attrib["name"]] = rid_to_target[rid]

        def calc_etf_monthly_avg(sheet_name: str) -> tuple[float, int]:
            ws = ET.fromstring(z.read(sheet_paths[sheet_name]))
            g_sum = 0.0
            h_sum = 0
            for row in ws.findall(".//s:sheetData/s:row", NS):
                r = int(row.attrib["r"])
                if r < 5:
                    continue
                for c in row.findall("s:c", NS):
                    ref = c.attrib["r"]
                    v = c.find("s:v", NS)
                    if v is not None and v.text is not None:
                        if ref.startswith("G"):
                            g_sum += float(v.text)
                        elif ref.startswith("H"):
                            h_sum += int(float(v.text))
            return (g_sum / h_sum if h_sum else 0.0), h_sum

        rates = {}
        for ticker in ("GPIX", "GPIQ", "SPYI", "QQQI"):
            m_rate, count = calc_etf_monthly_avg(f"{ticker}汇总")
            rates[ticker] = {"m": m_rate, "y": m_rate * 12.0, "n": count}

    boxx_start = date(2022, 12, 28)
    boxx_end = date(2026, 12, 8)
    boxx_days = (boxx_end - boxx_start).days
    boxx_y = (119.34 / 100.03) ** (365.2425 / boxx_days) - 1.0
    boxx_m = (119.34 / 100.03) ** (365.2425 / (boxx_days * 12)) - 1.0
    rates["BOXX"] = {"m": boxx_m, "y": boxx_y, "n": boxx_days}

    return {
        "asOf": "2026-12-08",
        "boxx": {
            "startDate": boxx_start.isoformat(),
            "endDate": boxx_end.isoformat(),
            "startPrice": 100.03,
            "endPrice": 119.34,
            "days": boxx_days,
        },
        "rates": rates,
    }


def render_html(data: dict) -> str:
    data_json = json.dumps(data, ensure_ascii=False)
    as_of = data["asOf"]
    return f"""<!DOCTYPE html>
<html lang="zh-CN" data-theme="dark">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>备兑期权 - 模拟收益 · TradingView Style</title>
<style>
  :root {{
    --tv-bg: #09090b;
    --tv-panel: #141417;
    --tv-panel-alt: #101013;
    --tv-hover: #1d1d22;
    --tv-border: #27272a;
    --tv-border-strong: #3f3f46;
    --tv-text: #d4d4d8;
    --tv-text-strong: #fafafa;
    --tv-muted: #8a8a93;
    --tv-blue: #f4f4f5;
    --tv-blue-fg: #09090b;
    --tv-blue-soft: rgba(244, 244, 245, 0.10);
    --tv-teal: #a1a1aa;
    --tv-amber: #f59e0b;
    --tv-amber-soft: rgba(245, 158, 11, 0.10);
    --tv-red: #f23645;
    --tv-input-bg: #09090b;
  }}
  [data-theme="light"] {{
    --tv-bg: #f4f5f7;
    --tv-panel: #ffffff;
    --tv-panel-alt: #f9fafb;
    --tv-hover: #f3f4f6;
    --tv-border: #e5e7eb;
    --tv-border-strong: #d1d5db;
    --tv-text: #1f2937;
    --tv-text-strong: #111827;
    --tv-muted: #6b7280;
    --tv-blue: #18181b;
    --tv-blue-fg: #ffffff;
    --tv-blue-soft: rgba(24, 24, 27, 0.08);
    --tv-teal: #52525b;
    --tv-amber: #d97706;
    --tv-amber-soft: rgba(217, 119, 6, 0.08);
    --tv-red: #dc2626;
    --tv-input-bg: #f9fafb;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--tv-bg);
    color: var(--tv-text);
    font-family: -apple-system, BlinkMacSystemFont, "Trebuchet MS", "Microsoft YaHei", "PingFang SC", sans-serif;
    font-size: 13px;
    line-height: 1.5;
    -webkit-font-smoothing: antialiased;
  }}
  .topbar {{
    position: sticky;
    top: 0;
    z-index: 30;
    background: var(--tv-panel);
    border-bottom: 1px solid var(--tv-border);
    padding: 0 24px;
    height: 54px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
  }}
  .brand {{
    display: flex;
    align-items: center;
    gap: 12px;
    min-width: 0;
  }}
  .brand-mark {{
    width: 30px;
    height: 30px;
    border-radius: 7px;
    background: #0b0e14;
    border: 1px solid var(--tv-border-strong);
    color: #ffffff;
    display: grid;
    place-items: center;
    font-weight: 800;
    font-size: 13px;
    letter-spacing: -0.4px;
    flex-shrink: 0;
  }}
  .brand-title {{
    font-size: 15px;
    font-weight: 700;
    color: var(--tv-text-strong);
    white-space: nowrap;
  }}
  .asof-pill {{
    font-size: 11px;
    color: var(--tv-muted);
    background: var(--tv-bg);
    border: 1px solid var(--tv-border);
    padding: 2px 8px;
    border-radius: 4px;
    font-family: "Consolas", "SFMono-Regular", monospace;
    white-space: nowrap;
  }}
  .top-actions {{
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }}
  .seg {{
    display: inline-flex;
    background: var(--tv-bg);
    border: 1px solid var(--tv-border);
    border-radius: 6px;
    padding: 2px;
  }}
  .seg button {{
    border: none;
    background: transparent;
    color: var(--tv-muted);
    padding: 5px 11px;
    border-radius: 4px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    transition: 0.15s;
  }}
  .seg button.active {{
    background: var(--tv-blue);
    color: var(--tv-blue-fg, #ffffff);
  }}
  .btn {{
    background: var(--tv-bg);
    color: var(--tv-text);
    border: 1px solid var(--tv-border);
    border-radius: 6px;
    padding: 6px 12px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    transition: 0.15s;
  }}
  .btn:hover {{
    border-color: var(--tv-blue);
    color: var(--tv-text-strong);
  }}
  .main {{
    max-width: 1240px;
    margin: 0 auto;
    padding: 20px 24px 40px;
  }}
  .param-strip {{
    background: var(--tv-panel);
    border: 1px solid var(--tv-border);
    border-radius: 8px;
    padding: 12px 16px;
    margin-bottom: 18px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 14px;
  }}
  .param-left {{
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 18px;
  }}
  .field {{
    display: flex;
    align-items: center;
    gap: 8px;
  }}
  .field label {{
    color: var(--tv-muted);
    font-size: 12px;
    font-weight: 600;
  }}
  .tv-input {{
    background: var(--tv-input-bg);
    color: var(--tv-text-strong);
    border: 1px solid var(--tv-border-strong);
    border-radius: 5px;
    padding: 5px 9px;
    font-family: "Consolas", "SFMono-Regular", monospace;
    font-size: 13px;
    text-align: right;
    width: 108px;
    outline: none;
    transition: border-color 0.15s;
  }}
  .tv-input:focus {{
    border-color: var(--tv-blue);
  }}
  .tv-input.sm {{
    width: 68px;
  }}
  .quick-btns {{
    display: inline-flex;
    gap: 5px;
  }}
  .qbtn {{
    background: transparent;
    color: var(--tv-muted);
    border: 1px solid var(--tv-border);
    border-radius: 4px;
    padding: 4px 8px;
    font-family: "Consolas", monospace;
    font-size: 11px;
    cursor: pointer;
    transition: 0.15s;
  }}
  .qbtn:hover, .qbtn.active {{
    border-color: var(--tv-blue);
    color: var(--tv-blue);
    background: var(--tv-blue-soft);
  }}
  .card {{
    background: var(--tv-panel);
    border: 1px solid var(--tv-border);
    border-radius: 8px;
    margin-bottom: 18px;
    overflow: hidden;
  }}
  .card-head {{
    padding: 14px 18px;
    border-bottom: 1px solid var(--tv-border);
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 10px;
  }}
  .card-title-wrap {{
    display: flex;
    align-items: center;
    gap: 10px;
  }}
  .card-dot {{
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--tv-blue);
  }}
  .card-dot.neos {{
    background: var(--tv-teal);
  }}
  .card-title {{
    margin: 0;
    font-size: 15px;
    font-weight: 700;
    color: var(--tv-text-strong);
  }}
  .weight-badge {{
    font-family: "Consolas", monospace;
    font-size: 11px;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 4px;
    background: var(--tv-blue-soft);
    color: var(--tv-blue);
  }}
  .weight-badge.warn {{
    background: rgba(242, 54, 69, 0.14);
    color: var(--tv-red);
  }}
  .kpi-strip {{
    display: grid;
    grid-template-columns: repeat(4, minmax(150px, 1fr));
    border-bottom: 1px solid var(--tv-border);
    background: var(--tv-panel-alt);
  }}
  .kpi {{
    padding: 12px 18px;
    border-right: 1px solid var(--tv-border);
  }}
  .kpi:last-child {{ border-right: none; }}
  .kpi-label {{
    font-size: 11px;
    color: var(--tv-muted);
    margin-bottom: 4px;
  }}
  .kpi-val {{
    font-family: "Consolas", "SFMono-Regular", monospace;
    font-size: 19px;
    font-weight: 700;
    color: var(--tv-text-strong);
    letter-spacing: -0.3px;
  }}
  .kpi-val.amber {{ color: var(--tv-amber); }}
  .kpi-sub {{
    font-family: "Consolas", monospace;
    font-size: 11px;
    color: var(--tv-muted);
    margin-top: 2px;
  }}
  .table-wrap {{
    overflow-x: auto;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    min-width: 880px;
  }}
  thead th {{
    text-align: right;
    padding: 10px 14px;
    font-size: 11px;
    font-weight: 600;
    color: var(--tv-muted);
    border-bottom: 1px solid var(--tv-border);
    white-space: nowrap;
  }}
  thead th:first-child, tbody td:first-child {{
    text-align: left;
  }}
  tbody td {{
    text-align: right;
    padding: 10px 14px;
    border-bottom: 1px solid var(--tv-border);
    font-family: "Consolas", "SFMono-Regular", monospace;
    font-size: 13px;
    white-space: nowrap;
  }}
  tbody td:first-child {{
    font-family: inherit;
    font-weight: 500;
    color: var(--tv-text-strong);
  }}
  tbody tr:last-child td {{ border-bottom: none; }}
  tbody tr.asset-row:hover {{ background: var(--tv-hover); }}
  .ticker-tag {{
    display: inline-block;
    font-family: "Consolas", monospace;
    font-weight: 700;
    font-size: 12px;
    color: var(--tv-text-strong);
    margin-right: 6px;
  }}
  .ticker-note {{
    font-size: 11px;
    color: var(--tv-muted);
  }}
  .cell-input {{
    background: var(--tv-input-bg);
    color: var(--tv-text-strong);
    border: 1px solid var(--tv-border-strong);
    border-radius: 4px;
    padding: 3px 6px;
    width: 58px;
    text-align: right;
    font-family: "Consolas", monospace;
    font-size: 12.5px;
    outline: none;
  }}
  .cell-input:focus {{ border-color: var(--tv-blue); }}
  .unit {{ color: var(--tv-muted); margin-left: 2px; font-size: 11px; }}
  .dash {{ color: var(--tv-muted); opacity: 0.65; font-weight: 400 !important; }}
  tr.row-pre td {{
    font-weight: 700;
    color: var(--tv-text-strong);
    background: var(--tv-panel-alt);
    border-top: 1px solid var(--tv-border-strong);
  }}
  tr.row-at td {{
    font-weight: 700;
    color: var(--tv-amber);
    background: var(--tv-amber-soft);
  }}
  tr.row-at td:first-child {{ color: var(--tv-amber); font-weight: 700; }}
  tr.row-sub td {{
    color: var(--tv-muted);
    font-size: 12px;
  }}
  tr.row-sub td:first-child {{
    color: var(--tv-muted);
    font-weight: 400;
    padding-left: 26px;
  }}
  .amber-cell {{
    color: var(--tv-amber) !important;
    font-weight: 700 !important;
  }}
  .notes {{
    background: var(--tv-panel);
    border: 1px solid var(--tv-border);
    border-radius: 8px;
    padding: 14px 18px;
    color: var(--tv-muted);
    font-size: 12px;
  }}
  .notes-title {{
    color: var(--tv-text-strong);
    font-weight: 700;
    font-size: 12.5px;
    margin-bottom: 6px;
  }}
  .notes p {{ margin: 4px 0; }}
  @media (max-width: 780px) {{
    .topbar {{ padding: 0 14px; height: auto; padding-top: 10px; padding-bottom: 10px; flex-wrap: wrap; }}
    .main {{ padding: 14px; }}
    .kpi-strip {{ grid-template-columns: repeat(2, 1fr); }}
    .kpi {{ border-bottom: 1px solid var(--tv-border); }}
  }}
</style>
</head>
<body>
<header class="topbar">
  <div class="brand">
    <div class="brand-mark">Re</div>
    <span class="brand-title">备兑期权 - 模拟收益</span>
    <span class="asof-pill">AS OF {as_of}</span>
  </div>
  <div class="top-actions">
    <div class="seg" role="group" aria-label="税务模式">
      <button id="mode-ibkr" class="active" onclick="applyMode('ibkr')">盈透退税模式</button>
      <button id="mode-schwab" onclick="applyMode('schwab')">嘉信不退税 (10%)</button>
    </div>
    <button class="btn" onclick="resetDefaults()">重置默认</button>
    <button class="btn" id="theme-btn" onclick="toggleTheme()">切换浅色</button>
  </div>
</header>

<main class="main">
  <section class="param-strip">
    <div class="param-left">
      <div class="field">
        <label for="principal">模拟本金 ($)</label>
        <input id="principal" class="tv-input" type="number" value="100" min="0" step="100" oninput="onPrincipalInput()" />
        <div class="quick-btns">
          <button class="qbtn active" data-val="100" onclick="setPrincipal(100)">$100</button>
          <button class="qbtn" data-val="10000" onclick="setPrincipal(10000)">$10,000</button>
        </div>
      </div>
      <div class="field">
        <label for="withhold">分红预扣税率 (%)</label>
        <input id="withhold" class="tv-input sm" type="number" value="10" min="0" max="30" step="1" oninput="render()" />
      </div>
    </div>
    <span style="font-size:12px; color:var(--tv-muted);">修改表中「配置比例」或「有效税率」实时重算</span>
  </section>

  <div id="cards"></div>

  <section class="notes">
    <div class="notes-title">口径说明</div>
    <p>1. 收益率来源：备兑 ETF 的「收益率（月）」取自各自月表自上市以来全部正常分红的逐笔分红率均值（GPIX 37 次、GPIQ 37 次、SPYI 51 次、QQQI 34 次），「收益率（年）」＝ 月收益率 × 12；BOXX 不计分红，仅按 2022-12-28（100.03）至 2026-12-08（119.34）价格复利折算年化与月等效。</p>
    <p>2. 税务口径：按非美国税务居民模拟。当月派息先按分红预扣税率（默认 10%）扣税（对应「税后，当月扣10%税」行）；次年年初盈透按 ROC 比例退税后对应各标的「有效税率」（默认高盛 1.5%、NEOS 0.5%、BOXX 价格增值 0%，可按实际 1099/8937 调整）。</p>
    <p>3. 备兑 ETF 仅计现金分红（不含股价涨跌、再投资与税费）；金额保留两位小数，分项与合计可能存在 $0.01 四舍五入尾差。</p>
    <p>4. 默认配置比例（标普系 25% / 纳指系 25% / BOXX 50%）对齐 S31_50 主策略近 10–17 年回测约 50% 的长期常态风险仓位（双标 1:1 对称，其余停泊 BOXX）；可在上方表格直接修改比例实时重算。</p>
  </section>
</main>

<script>
const DATA = {data_json};

const DEFAULT_STATE = () => ({{
  gs: [
    {{ ticker: 'GPIX', note: '现金分红 · 37次样本', weight: 25, tax: 1.5, isCash: true }},
    {{ ticker: 'GPIQ', note: '现金分红 · 37次样本', weight: 25, tax: 1.5, isCash: true }},
    {{ ticker: 'BOXX', note: '价格增值', weight: 50, tax: 0.0, isCash: false }},
  ],
  neos: [
    {{ ticker: 'SPYI', note: '现金分红 · 51次样本', weight: 25, tax: 0.5, isCash: true }},
    {{ ticker: 'QQQI', note: '现金分红 · 34次样本', weight: 25, tax: 0.5, isCash: true }},
    {{ ticker: 'BOXX', note: '价格增值', weight: 50, tax: 0.0, isCash: false }},
  ],
}});

let state = DEFAULT_STATE();

function fmtPct(v) {{ return (v * 100).toFixed(4) + '%'; }}
function fmtPct2(v) {{ return (v * 100).toFixed(2) + '%'; }}
function fmtUsd(v) {{
  return '$' + v.toLocaleString('en-US', {{ minimumFractionDigits: 2, maximumFractionDigits: 2 }});
}}

function syncQuickBtns(val) {{
  document.querySelectorAll('.qbtn').forEach(b => {{
    b.classList.toggle('active', Number(b.dataset.val) === Number(val));
  }});
}}

function onPrincipalInput() {{
  syncQuickBtns(document.getElementById('principal').value);
  render();
}}

function setPrincipal(val) {{
  document.getElementById('principal').value = val;
  syncQuickBtns(val);
  render();
}}

function applyMode(mode) {{
  document.getElementById('mode-ibkr').classList.toggle('active', mode === 'ibkr');
  document.getElementById('mode-schwab').classList.toggle('active', mode === 'schwab');
  if (mode === 'ibkr') {{
    state.gs[0].tax = 1.5; state.gs[1].tax = 1.5; state.gs[2].tax = 0.0;
    state.neos[0].tax = 0.5; state.neos[1].tax = 0.5; state.neos[2].tax = 0.0;
  }} else {{
    const wh = parseFloat(document.getElementById('withhold').value) || 10;
    state.gs[0].tax = wh; state.gs[1].tax = wh; state.gs[2].tax = 0.0;
    state.neos[0].tax = wh; state.neos[1].tax = wh; state.neos[2].tax = 0.0;
  }}
  render();
}}

function resetDefaults() {{
  state = DEFAULT_STATE();
  document.getElementById('principal').value = 100;
  document.getElementById('withhold').value = 10;
  document.getElementById('mode-ibkr').classList.add('active');
  document.getElementById('mode-schwab').classList.remove('active');
  document.querySelectorAll('.qbtn').forEach((b, i) => b.classList.toggle('active', i === 0));
  render();
}}

function updateCell(group, idx, field, val) {{
  state[group][idx][field] = Math.max(0, parseFloat(val) || 0);
  render();
}}

function toggleTheme() {{
  const html = document.documentElement;
  const next = html.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
  html.setAttribute('data-theme', next);
  document.getElementById('theme-btn').textContent = next === 'dark' ? '切换浅色' : '切换暗色';
}}

function renderPortfolio(key, title, dotCls) {{
  const P = Math.max(0, parseFloat(document.getElementById('principal').value) || 0);
  const WH = Math.min(100, Math.max(0, parseFloat(document.getElementById('withhold').value) || 0)) / 100;
  const rows = state[key];

  let wSum = 0, cmPre = 0, cyPre = 0, cmAt = 0, cyAt = 0;
  let cwSum = 0, cCmPre = 0, cCyPre = 0, cCmAt = 0, cCyAt = 0;

  const bodyHtml = rows.map((r, i) => {{
    const rt = DATA.rates[r.ticker];
    const w = r.weight / 100;
    const t = r.tax / 100;
    const cm = w * rt.m;
    const cy = w * rt.y;
    wSum += w;
    cmPre += cm; cyPre += cy;
    cmAt += cm * (1 - t); cyAt += cy * (1 - t);
    if (r.isCash) {{
      cwSum += w;
      cCmPre += cm; cCyPre += cy;
      cCmAt += cm * (1 - t); cCyAt += cy * (1 - t);
    }}
    return `<tr class="asset-row">
      <td><span class="ticker-tag">${{r.ticker}}</span><span class="ticker-note">${{r.note}}</span></td>
      <td><input class="cell-input" type="number" value="${{r.weight}}" step="5" min="0" max="100" onchange="updateCell('${{key}}',${{i}},'weight',this.value)" /><span class="unit">%</span></td>
      <td><input class="cell-input" type="number" value="${{r.tax}}" step="0.5" min="0" max="30" onchange="updateCell('${{key}}',${{i}},'tax',this.value)" /><span class="unit">%</span></td>
      <td>${{fmtPct(rt.m)}}</td>
      <td>${{fmtPct(rt.y)}}</td>
      <td>${{fmtPct(cm)}}</td>
      <td>${{fmtPct(cy)}}</td>
      <td>${{fmtUsd(P * cm)}}</td>
      <td>${{fmtUsd(P * cy)}}</td>
    </tr>`;
  }}).join('');

  const cCmWh = cCmPre * (1 - WH);
  const cCyWh = cCyPre * (1 - WH);
  const refundY = Math.max(0, P * (cCyAt - cCyWh));
  const wPct = Math.round(wSum * 1000) / 10;
  const wWarn = Math.abs(wPct - 100) > 0.01;

  return `<article class="card">
    <div class="card-head">
      <div class="card-title-wrap">
        <span class="card-dot ${{dotCls}}"></span>
        <h2 class="card-title">${{title}}</h2>
      </div>
      <span class="weight-badge ${{wWarn ? 'warn' : ''}}">配置合计 ${{wPct}}%${{wWarn ? '（非 100%）' : ''}}</span>
    </div>

    <div class="kpi-strip">
      <div class="kpi">
        <div class="kpi-label">税后综合年化（含退税）</div>
        <div class="kpi-val amber">${{fmtPct2(cyAt)}}</div>
        <div class="kpi-sub">税前 ${{fmtPct2(cyPre)}}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">税后年度净收益（含退税）</div>
        <div class="kpi-val amber">${{fmtUsd(P * cyAt)}}</div>
        <div class="kpi-sub">月均 ${{fmtUsd(P * cmAt)}}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">当月实到现金（扣 ${{(WH*100).toFixed(0)}}% 税）</div>
        <div class="kpi-val amber">${{fmtUsd(P * cCmWh)}}</div>
        <div class="kpi-sub">月贡献 ${{fmtPct(cCmWh)}}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">次年盈透预计退税</div>
        <div class="kpi-val">${{fmtUsd(refundY)}}</div>
        <div class="kpi-sub">含退税年现金 ${{fmtUsd(P * cCyAt)}}</div>
      </div>
    </div>

    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>标的</th>
            <th>配置比例</th>
            <th>有效税率</th>
            <th>收益率（月）</th>
            <th>收益率（年）</th>
            <th>组合收益贡献（月）</th>
            <th>组合收益贡献（年）</th>
            <th>月度收益（$）</th>
            <th>年度收益（$）</th>
          </tr>
        </thead>
        <tbody>
          ${{bodyHtml}}
          <tr class="row-pre">
            <td>组合合计（税前）</td>
            <td>${{wPct}}%</td>
            <td class="dash">—</td><td class="dash">—</td><td class="dash">—</td>
            <td>${{fmtPct(cmPre)}}</td>
            <td>${{fmtPct(cyPre)}}</td>
            <td>${{fmtUsd(P * cmPre)}}</td>
            <td>${{fmtUsd(P * cyPre)}}</td>
          </tr>
          <tr class="row-at">
            <td>组合合计（税后含退税）</td>
            <td>${{wPct}}%</td>
            <td class="dash">—</td><td class="dash">—</td><td class="dash">—</td>
            <td>${{fmtPct(cmAt)}}</td>
            <td>${{fmtPct(cyAt)}}</td>
            <td>${{fmtUsd(P * cmAt)}}</td>
            <td>${{fmtUsd(P * cyAt)}}</td>
          </tr>
          <tr class="row-sub">
            <td>其中：现金分红（含退税）</td>
            <td>${{(cwSum * 100).toFixed(0)}}%</td>
            <td class="dash">—</td><td class="dash">—</td><td class="dash">—</td>
            <td>${{fmtPct(cCmAt)}}</td>
            <td>${{fmtPct(cCyAt)}}</td>
            <td>${{fmtUsd(P * cCmAt)}}</td>
            <td>${{fmtUsd(P * cCyAt)}}</td>
          </tr>
          <tr class="row-sub">
            <td>其中：现金分红（税后，当月扣${{(WH*100).toFixed(0)}}%税）</td>
            <td>${{(cwSum * 100).toFixed(0)}}%</td>
            <td class="dash">—</td><td class="dash">—</td><td class="dash">—</td>
            <td class="amber-cell">${{fmtPct(cCmWh)}}</td>
            <td>${{fmtPct(cCyWh)}}</td>
            <td class="amber-cell">${{fmtUsd(P * cCmWh)}}</td>
            <td>${{fmtUsd(P * cCyWh)}}</td>
          </tr>
        </tbody>
      </table>
    </div>
  </article>`;
}}

function render() {{
  document.getElementById('cards').innerHTML =
    renderPortfolio('gs', '高盛备兑', '') +
    renderPortfolio('neos', 'NEOS 备兑', 'neos');
}}

render();
</script>
</body>
</html>
"""


def main() -> None:
    data = read_excel_metrics(XLSX_PATH)
    HTML_OUT.write_text(render_html(data), encoding="utf-8")
    print(f"已生成 TradingView 风格模拟收益页：{HTML_OUT}")
    for tk, info in data["rates"].items():
        print(f"  {tk:4s}: 月={info['m']:.6%}, 年={info['y']:.6%} (样本={info['n']})")


if __name__ == "__main__":
    main()
