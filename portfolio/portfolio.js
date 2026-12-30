const PORTFOLIO_DATA = JSON.parse(document.getElementById("portfolio-data").textContent);
(() => {
  const html = document.documentElement;
  const $ = (sel) => document.querySelector(sel);
  const chartWrap = $("#tv-chart-wrap");
  const rsiWrap = $("#tv-rsi-wrap");

  const CCY_ORDER = ["USD", "CNH", "HKD"];
  const SYMBOL_NAMES = {
    ALM: "Almonty Industries Inc.",
    BOXX: "Alpha Architect 1-3 Month Box ETF",
    "BRK-B": "Berkshire Hathaway Inc.",
    CAMT: "Camtek Ltd.",
    CQQQ: "Invesco China Technology ETF",
    GGLL: "Direxion Daily GOOGL Bull 2X Shares",
    GOOG: "Alphabet Inc.",
    GPIQ: "Goldman Sachs Nasdaq-100 Premium Income ETF",
    GPIX: "Goldman Sachs S&P 500 Premium Income ETF",
    HSBC: "HSBC Holdings plc",
    IBIT: "iShares Bitcoin Trust ETF",
    IQQ: "iShares Nasdaq-100 ETF",
    JD: "JD.com, Inc.",
    JEPQ: "JPMorgan Nasdaq Equity Premium Income ETF",
    NOK: "Nokia Oyj",
    QQQI: "Neos Nasdaq-100(R) High Income ETF",
    QQQM: "Invesco NASDAQ 100 ETF",
    SCHD: "Schwab U.S. Dividend Equity ETF",
    SOXS: "Direxion Daily Semiconductor Bear 3X Shares",
    SPYI: "Neos S&P 500(R) High Income ETF",
    SQQQ: "ProShares UltraPro Short QQQ",
    SSPC: "Leverage Shares 2X Short SPCX Daily ETF",
    XBI: "SPDR S&P Biotech ETF",
    XQQI: "Neos Boosted Nasdaq-100 High Income ETF",
    YANG: "Direxion Daily FTSE China Bear 3X Shares",
  };
  const renderTickerIcon = (sym) => {
    // Alphabet / Google（白底饱满四色 G）
    if (sym === "GOOG" || sym === "GGLL") {
      return `<span class="ticker-icon brand-light" aria-hidden="true"><svg viewBox="0 0 24 24"><path fill="#4285F4" d="M22.5 12.26c0-.78-.07-1.53-.2-2.26H12v4.28h5.89a5.04 5.04 0 0 1-2.18 3.3v2.74h3.53c2.07-1.91 3.26-4.72 3.26-8.06z"/><path fill="#34A853" d="M12 23c2.97 0 5.46-.98 7.28-2.66l-3.53-2.74c-.98.66-2.23 1.06-3.75 1.06-2.88 0-5.32-1.95-6.19-4.57H2.18v2.84A11 11 0 0 0 12 23z"/><path fill="#FBBC05" d="M5.81 14.09a6.6 6.6 0 0 1 0-4.18V7.07H2.18a11 11 0 0 0 0 9.86l3.63-2.84z"/><path fill="#EA4335" d="M12 5.38c1.62 0 3.06.56 4.21 1.64l3.15-3.15C17.45 2.09 14.97 1 12 1A11 11 0 0 0 2.18 7.07l3.63 2.84c.87-2.62 3.31-4.53 6.19-4.53z"/></svg></span>`;
    }
    // Goldman Sachs（高盛蓝衬线 GS，深/浅主题自动适配底色）
    if (sym === "GPIX" || sym === "GPIQ") {
      return `<span class="ticker-icon brand-gs" aria-hidden="true"><svg viewBox="0 0 24 24"><text x="12" y="17.2" text-anchor="middle" fill="currentColor" font-family="Georgia, 'Times New Roman', serif" font-size="14.5" font-weight="700" letter-spacing="-0.8">GS</text></svg></span>`;
    }
    // NEOS Investments（深炭底亮蓝 / 浅白底宝蓝 NEOS）
    if (sym === "SPYI" || sym === "QQQI" || sym === "XQQI") {
      return `<span class="ticker-icon brand-neos" aria-hidden="true"><svg viewBox="0 0 24 24"><text x="12" y="14.8" text-anchor="middle" fill="currentColor" font-family="-apple-system, BlinkMacSystemFont, 'Helvetica Neue', sans-serif" font-size="7.6" font-weight="800" letter-spacing="0.2">NEOS</text></svg></span>`;
    }
    // Alpha Architect（几何 α 标志）
    if (sym === "BOXX") {
      return `<span class="ticker-icon brand-light" aria-hidden="true"><svg viewBox="0 0 24 24"><path fill="#2b9fd9" d="M13.2 3.2 4.8 10.6v8.6h14.4V3.2h-6z"/><path fill="none" stroke="#ffffff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" d="M15.8 11.2c-.8 2.8-2.2 4.8-4.2 4.8-1.6 0-2.6-1.1-2.6-2.6 0-1.7 1.2-3 2.8-3 1.7 0 2.8 1.5 3.6 4.1.3.9.7 1.4 1.3 1.4"/></svg></span>`;
    }
    // Charles Schwab（嘉信斜体 C）
    if (sym === "SCHD") {
      return `<span class="ticker-icon brand-schwab" aria-hidden="true"><svg viewBox="0 0 24 24"><text x="11.6" y="18.2" text-anchor="middle" fill="currentColor" font-family="Georgia, 'Times New Roman', serif" font-style="italic" font-size="19" font-weight="600">C</text></svg></span>`;
    }
    // iShares Bitcoin Trust（饱满微倾 ₿）
    if (sym === "IBIT") {
      return `<span class="ticker-icon brand-btc" aria-hidden="true"><svg viewBox="0 0 24 24"><g transform="rotate(11 12 12)"><path fill="currentColor" d="M16.2 10.6c1-.5 1.6-1.5 1.4-2.8-.2-1.6-1.6-2.4-3.7-2.6V3h-1.6v2.1H11V3H9.4v2.1H6.6v1.6h1.2c.6 0 .8.3.8.7v9.1c0 .4-.2.6-.7.6H6.6v1.8h2.8V21H11v-2.1h1.3V21h1.6v-2.1c2.7-.2 4.5-1.1 4.7-3.5.1-1.5-.6-2.7-2.4-3.3zm-5.1-3.7c1.3 0 3 .1 3 1.5 0 1.4-1.6 1.6-3 1.6V6.9zm.3 10.3v-3.7c1.5 0 3.5.2 3.5 1.9 0 1.7-2 1.8-3.5 1.8z"/></g></svg></span>`;
    }
    // iShares Nasdaq-100（衬线 i）
    if (sym === "IQQ") {
      return `<span class="ticker-icon brand-ishares" aria-hidden="true"><svg viewBox="0 0 24 24"><text x="12" y="18.5" text-anchor="middle" fill="currentColor" font-family="Georgia, 'Times New Roman', serif" font-size="20" font-weight="700">i</text></svg></span>`;
    }
    // Invesco（山峰）
    if (sym === "QQQM" || sym === "CQQQ") {
      return `<span class="ticker-icon brand-invesco" aria-hidden="true"><svg viewBox="0 0 24 24"><path fill="currentColor" d="M2.5 17.5 10.4 6.5l3.9 5.3 2.4-3 4.8 8.7H2.5z"/></svg></span>`;
    }
    // HSBC（白底红六边形）
    if (sym === "HSBC") {
      return `<span class="ticker-icon brand-hsbc" aria-hidden="true"><svg viewBox="0 0 24 24"><path fill="#db0011" d="M6.5 6.5h11L12 12 6.5 6.5zm11 11h-11L12 12l5.5 5.5zm-11-11v11L1.5 12l5-5.5zm11 0v11l5-5.5-5-5.5z"/></svg></span>`;
    }
    const label = escapeHtml(sym);
    const fs = sym.length <= 3 ? "9.5px" : sym.length === 4 ? "8.5px" : "7.5px";
    return `<span class="ticker-icon" style="font-size:${fs}" aria-hidden="true">${label}</span>`;
  };
  const fmtUsd = new Intl.NumberFormat("en-US", { style: "currency", currency: "USD" });
  const fmtNum2 = new Intl.NumberFormat("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  const usd = (n) => fmtUsd.format(n);
  const signedUsd = (n) => n == null ? "—" : (n > 0 ? "+" : "") + fmtUsd.format(n);
  const signedPct = (n) => n == null ? "—" : (n > 0 ? "+" : "") + n.toFixed(2) + "%";
  const pct = (n, digits = 1) => n == null ? "—" : n.toFixed(digits) + "%";
  const escapeHtml = (s) => String(s).replace(/[&<>"']/g, (ch) => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[ch]);
  const isoTime = (time) => typeof time === "string" ? time : `${time.year}-${String(time.month).padStart(2, "0")}-${String(time.day).padStart(2, "0")}`;
  const tone = (n) => (n > 0.0001 ? "up" : n < -0.0001 ? "down" : "");
  const fmtQty = (q) => (Math.abs(q - Math.round(q)) < 1e-6 ? String(Math.round(q)) : Number(q.toFixed(4)).toString());
  const fmtPerShare = (n) => {
    if (n == null) return "—";
    const trimmed = Number(n).toFixed(4).replace(/0+$/, "").replace(/\.$/, "");
    const parts = trimmed.split(".");
    const dec = (parts[1] || "").padEnd(2, "0");
    return `$${parts[0]}.${dec}`;
  };
  const fmtCcy = (ccy, amount) => (ccy === "CNH" ? `¥${fmtNum2.format(amount)}` : ccy === "HKD" ? `HK$${fmtNum2.format(amount)}` : `$${fmtNum2.format(amount)}`);
  const cny = (n) => n == null ? "—" : `¥${fmtNum2.format(n)}`;
  const signedCny = (n) => n == null ? "—" : `${n > 0 ? "+" : n < 0 ? "-" : ""}¥${fmtNum2.format(Math.abs(n))}`;

  let account = "all";
  let rangeKey = "1M";
  let chartMode = "twr";
  let klinePeriod = "D";
  let klineLeftAxisOpen = false;
  let klineLeftAxisRef = "cost";
  let klineFullscreen = false;
  let symbol = "";
  let sortBy = "value";
  let sortDir = "asc";
  let divSortBy = "value";
  let divSortDir = "asc";
  const showBenchmarks = { SPY: true, QQQ: false };

  let tvChart = null;
  let tvRsiChart = null;
  let tvResizeObserver = null;
  let klineKeyNav = null;

  function computeBoll(closes, period = 20, mult = 2) {
    const upper = [], middle = [], lower = [];
    for (let i = 0; i < closes.length; i++) {
      if (i < period - 1) { upper.push(null); middle.push(null); lower.push(null); continue; }
      let sum = 0;
      for (let j = i - period + 1; j <= i; j++) sum += closes[j];
      const mean = sum / period;
      let sq = 0;
      for (let j = i - period + 1; j <= i; j++) sq += (closes[j] - mean) ** 2;
      const sd = Math.sqrt(sq / period);
      upper.push(Number((mean + mult * sd).toFixed(2)));
      middle.push(Number(mean.toFixed(2)));
      lower.push(Number((mean - mult * sd).toFixed(2)));
    }
    return { upper, middle, lower };
  }

  function computeWilderRsi(closes, period = 14) {
    const out = new Array(closes.length).fill(null);
    if (closes.length <= period) return out;
    let gainSum = 0, lossSum = 0;
    for (let i = 1; i <= period; i++) {
      const diff = closes[i] - closes[i - 1];
      if (diff >= 0) gainSum += diff; else lossSum -= diff;
    }
    let avgGain = gainSum / period;
    let avgLoss = lossSum / period;
    const rsi = () => avgLoss === 0 ? (avgGain === 0 ? 50 : 100) : 100 - 100 / (1 + avgGain / avgLoss);
    out[period] = rsi();
    for (let i = period + 1; i < closes.length; i++) {
      const diff = closes[i] - closes[i - 1];
      const gain = diff > 0 ? diff : 0;
      const loss = diff < 0 ? -diff : 0;
      avgGain = (avgGain * (period - 1) + gain) / period;
      avgLoss = (avgLoss * (period - 1) + loss) / period;
      out[i] = rsi();
    }
    return out;
  }

  function getBucketKey(dateIso, period) {
    if (period === "M") return dateIso.slice(0, 7);
    if (period === "W") {
      const dt = new Date(dateIso + "T12:00:00Z");
      const day = dt.getUTCDay() || 7;
      dt.setUTCDate(dt.getUTCDate() - day + 1);
      return dt.toISOString().slice(0, 10);
    }
    return dateIso;
  }

  function buildPeriodBars(allCandles, period) {
    if (!allCandles || !allCandles.length) return null;
    const groups = [];
    const map = new Map();
    for (const input of allCandles) {
      const c = Array.isArray(input) ? {time: input[0], open: input[1], high: input[2], low: input[3], close: input[4]} : input;
      const bk = getBucketKey(c.time, period);
      let g = map.get(bk);
      if (!g) {
        g = { key: bk, time: c.time, open: c.open, high: c.high, low: c.low, close: c.close };
        map.set(bk, g);
        groups.push(g);
      } else {
        g.time = c.time;
        g.high = Math.max(g.high, c.high);
        g.low = Math.min(g.low, c.low);
        g.close = c.close;
      }
    }
    const closes = groups.map((g) => g.close);
    const fullBoll = computeBoll(closes, 20, 2);
    const fullRsi = computeWilderRsi(closes, 14);
    // 上市时间足够时，首个显示的 K 线已有两项指标。
    const maxDisplay = period === "D" ? 760 : period === "W" ? 160 : 48;
    const startIdx = Math.max(groups.length - maxDisplay, groups.length >= 20 ? 19 : 0);
    const sliced = groups.slice(startIdx);
    const bucketToBarTime = new Map(sliced.map((g) => [g.key, g.time]));
    return {
      candles: sliced.map(({ time, open, high, low, close }) => ({ time, open, high, low, close })),
      boll: {
        upper: fullBoll.upper.slice(startIdx),
        middle: fullBoll.middle.slice(startIdx),
        lower: fullBoll.lower.slice(startIdx)
      },
      rsi: fullRsi.slice(startIdx),
      bucketToBarTime
    };
  }

  function getAggregatedBsTrades(rawTrades, period, bucketToBarTime) {
    const map = new Map();
    (rawTrades || []).forEach((t) => {
      const bk = getBucketKey(t.date, period);
      const barTime = bucketToBarTime ? (bucketToBarTime.get(bk) || t.date) : t.date;
      const key = `${barTime}|${t.side}`;
      const prev = map.get(key) || { date: barTime, side: t.side, qty: 0, notional: 0, fills: [] };
      prev.qty += t.qty;
      prev.notional += t.qty * t.price;
      prev.fills.push(t);
      map.set(key, prev);
    });
    return [...map.values()]
      .map(({date, side, qty, notional, fills}) => ({date, side, qty, avgPrice: notional / qty, fills}))
      .sort((a, b) => a.date.localeCompare(b.date));
  }

  function getRangeStartIdx(dates, key) {
    if (!dates.length || key === "ALL") return 0;
    const end = new Date(`${dates.at(-1)}T00:00:00Z`);
    if (key === "YTD") {
      return Math.max(0, dates.findIndex((d) => d >= `${end.getUTCFullYear()}-01-01`) - 1);
    }
    if (key === "1W") end.setUTCDate(end.getUTCDate() - 7);
    else {
      const months = {"1M": 1, "3M": 3, "6M": 6, "1Y": 12}[key];
      const day = end.getUTCDate();
      end.setUTCDate(1);
      end.setUTCMonth(end.getUTCMonth() - months);
      const last = new Date(Date.UTC(end.getUTCFullYear(), end.getUTCMonth() + 1, 0)).getUTCDate();
      end.setUTCDate(Math.min(day, last));
    }
    const cutoff = end.toISOString().slice(0, 10);
    return Math.max(0, dates.findIndex((d) => d > cutoff) - 1);
  }

  function rebaseTwr(series, startIdx) {
    if (startIdx === 0) return series.twr;
    const sliced = series.twr.slice(startIdx);
    const segments = series.twrSegments.slice(startIdx);
    const anchorOffset = sliced.findIndex((v) => v != null);
    if (anchorOffset < 0) return sliced;
    const baseSegment = segments[anchorOffset];
    const base = 1 + sliced[anchorOffset] / 100;
    return sliced.map((v, offset) => {
      if (v == null) return null;
      const segment = segments[offset];
      return segment === baseSegment && base > 0 ? ((1 + v / 100) / base - 1) * 100 : v;
    });
  }

  function formatReturnValue(value) {
    const magnitude = Math.abs(value).toFixed(2);
    return magnitude === "0.00" ? "0.00%" : `${value < 0 ? "-" : "+"}${magnitude}%`;
  }

  function formatReturnTicks(values) {
    const labels = values.map((value) => {
      const magnitude = Math.abs(value).toFixed(2);
      const sign = magnitude === "0.00" ? "\u00a0" : value < 0 ? "-" : "+";
      return `${sign}${magnitude}%`;
    });
    // 右轴从左侧绘制文字，等宽字体下用不换行空格为数字对齐占位。
    const width = Math.max(0, ...labels.map((label) => label.length));
    return labels.map((label) => label.padStart(width, "\u00a0"));
  }

  function stepKlineCursor(activeIdx, step, totalBars, visibleRange) {
    if (!totalBars || totalBars <= 0 || !step) return null;
    const maxIdx = totalBars - 1;
    let nextIdx;
    if (activeIdx !== null && activeIdx !== undefined) {
      nextIdx = Math.max(0, Math.min(maxIdx, activeIdx + step));
    } else {
      const visEnd = visibleRange && Number.isFinite(visibleRange.to)
        ? Math.max(0, Math.min(maxIdx, Math.floor(visibleRange.to)))
        : maxIdx;
      nextIdx = step < 0 ? Math.max(0, visEnd + step) : visEnd;
    }

    let nextRange = null;
    if (visibleRange && Number.isFinite(visibleRange.from) && Number.isFinite(visibleRange.to)) {
      const span = Math.max(10, visibleRange.to - visibleRange.from);
      const margin = Math.min(3, Math.max(1, Math.floor(span * 0.08)));
      let from = visibleRange.from;
      let to = visibleRange.to;
      if (nextIdx < visibleRange.from + margin) {
        from = Math.max(-2, nextIdx - margin);
        to = from + span;
      } else if (nextIdx > visibleRange.to - margin) {
        to = Math.min(totalBars + 4, nextIdx + margin);
        from = to - span;
      }
      if (Math.abs(from - visibleRange.from) > 1e-6 || Math.abs(to - visibleRange.to) > 1e-6) {
        nextRange = { from, to };
      }
    }
    return { idx: nextIdx, range: nextRange };
  }

  function computeKlineTooltipPos(cursorX, chartWidth, leftAxisW = 0, tooltipW = 174, rightAxisW = 84) {
    const leftDock = leftAxisW + 14;
    const rightDock = rightAxisW + 10;
    const plotRight = Math.max(leftDock + tooltipW, chartWidth - rightDock);
    const overlapsLeft = cursorX < leftDock + tooltipW + 18;
    const canDockRight = plotRight - tooltipW > leftDock + 24;
    if (overlapsLeft && canDockRight) {
      return { side: "right", left: null, right: rightDock, top: 12 };
    }
    return { side: "left", left: leftDock, right: null, top: 12 };
  }

  const getPalette = () => {
    const st = getComputedStyle(html);
    const v = (name) => st.getPropertyValue(name).trim();
    return {
      panel: v("--tv-panel"),
      border: v("--tv-border"),
      borderStrong: v("--tv-border-strong"),
      text: v("--tv-text"),
      textStrong: v("--tv-text-strong"),
      muted: v("--tv-muted"),
      faint: v("--tv-faint"),
      accent: v("--tv-accent"),
      up: v("--tv-up"),
      down: v("--tv-down"),
      amber: v("--tv-amber"),
      bollUpper: v("--tv-boll-upper"),
      bollMid: v("--tv-boll-mid"),
      bollLower: v("--tv-boll-lower"),
      rsi: v("--tv-rsi"),
      spyLine: v("--tv-spy-line"),
      spyDot: v("--tv-spy-dot"),
      spyText: v("--tv-spy-text"),
      qqqLine: v("--tv-qqq-line"),
      qqqDot: v("--tv-qqq-dot"),
      qqqText: v("--tv-qqq-text"),
      badgeB: v("--tv-badge-b"),
      badgeS: v("--tv-badge-s"),
      badgeT: v("--tv-badge-t"),
      badgeD: v("--tv-badge-d"),
      badgeFg: v("--tv-badge-fg"),
      badgeRing: v("--tv-badge-ring"),
      sankeyCnh: v("--tv-sankey-cnh"),
      sankeyHkd: v("--tv-sankey-hkd"),
      sankeyIbkr: v("--tv-sankey-ibkr"),
      sankeySchwab: v("--tv-sankey-schwab"),
      sankeyResult: v("--tv-sankey-result"),
      isDark: html.dataset.theme === "dark"
    };
  };

  function destroyTvChart() {
    klineKeyNav = null;
    if (tvResizeObserver) { tvResizeObserver.disconnect(); tvResizeObserver = null; }
    if (tvRsiChart) { tvRsiChart.remove(); tvRsiChart = null; }
    if (tvChart) { tvChart.remove(); tvChart = null; }
    chartWrap.innerHTML = "";
    const rsiLegend = $("[data-tv-rsi-legend]");
    rsiWrap.innerHTML = "";
    if (rsiLegend) rsiWrap.appendChild(rsiLegend);
  }

  function resizeActiveCharts() {
    if (tvChart && chartWrap.clientWidth > 0 && chartWrap.clientHeight > 0) {
      tvChart.applyOptions({ width: chartWrap.clientWidth, height: chartWrap.clientHeight });
    }
    if (tvRsiChart && rsiWrap.clientWidth > 0 && rsiWrap.clientHeight > 0) {
      tvRsiChart.applyOptions({ width: rsiWrap.clientWidth, height: rsiWrap.clientHeight });
    }
  }

  function syncFullscreenUi(active) {
    klineFullscreen = Boolean(active);
    const shell = $(".chart-card-shell");
    if (shell) shell.classList.toggle("is-fullscreen", klineFullscreen);
    document.body.style.overflow = klineFullscreen ? "hidden" : "";
    const fsBtn = $("[data-kline-fullscreen]");
    if (fsBtn) {
      fsBtn.setAttribute("aria-pressed", String(klineFullscreen));
      fsBtn.title = klineFullscreen ? "退出全屏（Esc / F）" : "全屏查看 K 线图（快捷键 F）";
      const expandIcon = fsBtn.querySelector("[data-fs-expand]");
      const exitIcon = fsBtn.querySelector("[data-fs-exit]");
      const label = fsBtn.querySelector("[data-fs-label]");
      if (expandIcon) expandIcon.hidden = klineFullscreen;
      if (exitIcon) exitIcon.hidden = !klineFullscreen;
      if (label) label.textContent = klineFullscreen ? "退出全屏" : "全屏";
    }
    if (typeof requestAnimationFrame === "function") {
      requestAnimationFrame(() => {
        resizeActiveCharts();
        requestAnimationFrame(resizeActiveCharts);
      });
    } else {
      resizeActiveCharts();
    }
  }

  async function setKlineFullscreen(next) {
    const shell = $(".chart-card-shell");
    if (!shell) return;
    const target = Boolean(next);
    if (target === klineFullscreen) return;
    if (target) {
      try {
        if (shell.requestFullscreen && !document.fullscreenElement) await shell.requestFullscreen();
      } catch {}
      syncFullscreenUi(true);
    } else {
      try {
        if (document.fullscreenElement && document.exitFullscreen) await document.exitFullscreen();
      } catch {}
      syncFullscreenUi(false);
    }
  }

  function createCircleHaloMarkersPrimitive(chart, series, items, ringColor) {
    return {
      paneViews() {
        return [{
          zOrder: () => "top",
          renderer: () => ({
            draw(target) {
              target.useMediaCoordinateSpace(({ context, mediaSize }) => {
                const ts = chart.timeScale();
                context.save();
                context.font = '800 10px Consolas, "Microsoft YaHei", sans-serif';
                context.textAlign = "center";
                context.textBaseline = "middle";
                const placed = [];
                for (const item of items) {
                  const rawX = ts.timeToCoordinate(item.time);
                  if (rawX === null || rawX < -20 || rawX > mediaSize.width + 20) continue;
                  const yAnchor = series.priceToCoordinate(item.price);
                  if (yAnchor === null) continue;
                  const rOuter = 13;
                  const rInner = 9;
                  const isBelow = item.position === "below";
                  let cy = isBelow ? yAnchor + 14 : yAnchor - 14;
                  const cx = Math.max(rOuter + 2, Math.min(mediaSize.width - rOuter - 2, rawX));
                  for (const prev of placed) {
                    if (Math.abs(prev.x - cx) < 16 && Math.abs(prev.y - cy) < 18) {
                      cy = isBelow ? prev.y + 18 : prev.y - 18;
                    }
                  }
                  cy = Math.max(rOuter + 2, Math.min(mediaSize.height - rOuter - 2, cy));
                  placed.push({ x: cx, y: cy });

                  context.save();
                  context.globalAlpha = 0.24;
                  context.beginPath();
                  context.arc(cx, cy, rOuter, 0, Math.PI * 2);
                  context.fillStyle = item.bg;
                  context.fill();
                  context.restore();

                  context.beginPath();
                  context.arc(cx, cy, rInner, 0, Math.PI * 2);
                  context.fillStyle = item.bg;
                  context.fill();
                  context.lineWidth = 1.6;
                  context.strokeStyle = ringColor;
                  context.stroke();

                  context.fillStyle = item.fg;
                  context.fillText(item.text, cx, cy + 0.5);
                }
                context.restore();
              });
            }
          })
        }];
      }
    };
  }

  function createBadgeMarkersPrimitive(chart, series, items, pal) {
    return {
      paneViews() {
        return [{
          zOrder: () => "top",
          renderer: () => ({
            draw(target) {
              target.useMediaCoordinateSpace(({ context, mediaSize }) => {
                const ts = chart.timeScale();
                context.save();
                context.font = '500 10.5px -apple-system, BlinkMacSystemFont, "SF Pro Text", "PingFang SC", sans-serif';
                context.textAlign = "left";
                context.textBaseline = "middle";

                const visible = [];
                for (const item of items) {
                  const x = ts.timeToCoordinate(item.time);
                  if (x === null || x < -24 || x > mediaSize.width + 24) continue;
                  visible.push({ ...item, x });
                }
                visible.sort((a, b) => a.x - b.x);

                const badgeH = 19;
                const bottomGap = 8;
                const dotR = 2.4;
                const padLeft = 7;
                const padRight = 7;
                const dotGap = 5;
                const placed = [];

                for (const item of visible) {
                  const textW = Math.ceil(context.measureText(item.text).width);
                  const badgeW = padLeft + dotR * 2 + dotGap + textW + padRight;
                  const bx = Math.max(6, Math.min(mediaSize.width - badgeW - 6, item.x - badgeW / 2));
                  let by = mediaSize.height - badgeH - bottomGap;

                  for (const prev of placed) {
                    if (bx < prev.right + 4 && bx + badgeW > prev.left - 4 && Math.abs(by - prev.top) < badgeH + 2) {
                      by = prev.top - badgeH - 4;
                    }
                  }
                  placed.push({ left: bx, right: bx + badgeW, top: by });

                  // 底部极短竖标指向时间轴（不向上侵入曲线）
                  const tickTop = by + badgeH;
                  const tickBottom = Math.min(mediaSize.height - 1, tickTop + 5);
                  if (tickBottom > tickTop) {
                    context.strokeStyle = pal.isDark ? "rgba(255, 255, 255, 0.22)" : "rgba(0, 0, 0, 0.18)";
                    context.lineWidth = 1;
                    context.beginPath();
                    context.moveTo(Math.round(item.x) + 0.5, tickTop);
                    context.lineTo(Math.round(item.x) + 0.5, tickBottom);
                    context.stroke();
                  }

                  // 柔和半透明胶囊
                  context.fillStyle = pal.isDark ? "rgba(255, 255, 255, 0.065)" : "rgba(255, 255, 255, 0.92)";
                  context.beginPath();
                  context.roundRect(bx, by, badgeW, badgeH, 9.5);
                  context.fill();
                  context.lineWidth = 1;
                  context.strokeStyle = pal.isDark ? "rgba(255, 255, 255, 0.13)" : "rgba(0, 0, 0, 0.11)";
                  context.stroke();

                  // 左侧柔和语义小色点
                  const dotX = bx + padLeft + dotR;
                  const cy = by + badgeH / 2;
                  context.beginPath();
                  context.arc(dotX, cy, dotR, 0, Math.PI * 2);
                  context.fillStyle = item.dot;
                  context.fill();

                  // 标签文字
                  context.fillStyle = pal.isDark ? "#d1d1d6" : "#3a3a3c";
                  context.fillText(item.text, dotX + dotR + dotGap, cy + 0.5);
                }
                context.restore();
              });
            }
          })
        }];
      }
    };
  }

  function createRsiThresholdFillPrimitive(chart, series, data, pal) {
    return {
      paneViews() {
        return [{
          zOrder: () => "top",
          renderer: () => ({
            draw(target) {
              target.useMediaCoordinateSpace(({ context: ctx, mediaSize }) => {
                const ts = chart.timeScale();
                const y70 = series.priceToCoordinate(70);
                const y30 = series.priceToCoordinate(30);
                if (y70 === null || y30 === null) return;

                const pts = [];
                for (let i = 0; i < data.length; i += 1) {
                  const d = data[i];
                  if (d.value === undefined || d.value === null) continue;
                  const x = ts.timeToCoordinate(d.time);
                  const y = series.priceToCoordinate(d.value);
                  if (x !== null && y !== null) pts.push({ i, x, y, v: d.value });
                }
                if (!pts.length) return;

                const interp = (a, b, th) => {
                  const denom = b.v - a.v;
                  const t = Math.abs(denom) < 1e-9 ? 0.5 : (th - a.v) / denom;
                  return { x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t, v: th };
                };

                ctx.save();
                ctx.beginPath();
                ctx.rect(0, 0, mediaSize.width, mediaSize.height);
                ctx.clip();

                for (const kind of ["ob", "os"]) {
                  const isOb = kind === "ob";
                  const th = isOb ? 70 : 30;
                  const yTh = isOb ? y70 : y30;
                  const col = isOb ? pal.up : pal.down;
                  const rgb = isOb
                    ? (pal.isDark ? "242,54,69" : "220,38,38")
                    : (pal.isDark ? "77,199,165" : "6,117,78");
                  const aOuter = pal.isDark ? 0.30 : 0.26;
                  const aInner = pal.isDark ? 0.14 : 0.13;

                  let runStart = -1;
                  const flushRun = (startIdx, endIdx) => {
                    const seg = [];
                    if (startIdx > 0 && pts[startIdx].i === pts[startIdx - 1].i + 1) {
                      seg.push(interp(pts[startIdx - 1], pts[startIdx], th));
                    }
                    let extremeY = yTh;
                    for (let k = startIdx; k <= endIdx; k += 1) {
                      seg.push(pts[k]);
                      extremeY = isOb ? Math.min(extremeY, pts[k].y) : Math.max(extremeY, pts[k].y);
                    }
                    if (endIdx < pts.length - 1 && pts[endIdx + 1].i === pts[endIdx].i + 1) {
                      seg.push(interp(pts[endIdx], pts[endIdx + 1], th));
                    }
                    if (seg.length < 2) return;

                    const yTop = isOb ? Math.min(extremeY, yTh - 1) : yTh;
                    const yBot = isOb ? yTh : Math.max(extremeY, yTh + 1);
                    const grad = ctx.createLinearGradient(0, yTop, 0, yBot);
                    if (isOb) {
                      grad.addColorStop(0, `rgba(${rgb},${aOuter})`);
                      grad.addColorStop(1, `rgba(${rgb},${aInner})`);
                    } else {
                      grad.addColorStop(0, `rgba(${rgb},${aInner})`);
                      grad.addColorStop(1, `rgba(${rgb},${aOuter})`);
                    }

                    ctx.beginPath();
                    ctx.moveTo(seg[0].x, yTh);
                    for (const p of seg) ctx.lineTo(p.x, p.y);
                    ctx.lineTo(seg[seg.length - 1].x, yTh);
                    ctx.closePath();
                    ctx.fillStyle = grad;
                    ctx.fill();

                    ctx.beginPath();
                    ctx.moveTo(seg[0].x, seg[0].y);
                    for (let k = 1; k < seg.length; k += 1) ctx.lineTo(seg[k].x, seg[k].y);
                    ctx.strokeStyle = col;
                    ctx.lineWidth = 2;
                    ctx.stroke();
                  };

                  for (let k = 0; k < pts.length; k += 1) {
                    const hit = isOb ? pts[k].v >= 70 : pts[k].v <= 30;
                    const contiguous = runStart !== -1 && pts[k].i === pts[k - 1].i + 1;
                    if (hit) {
                      if (runStart === -1) runStart = k;
                      else if (!contiguous) {
                        flushRun(runStart, k - 1);
                        runStart = k;
                      }
                    } else if (runStart !== -1) {
                      flushRun(runStart, k - 1);
                      runStart = -1;
                    }
                  }
                  if (runStart !== -1) flushRun(runStart, pts.length - 1);
                }
                ctx.restore();
              });
            }
          })
        }];
      }
    };
  }

  function createRsiExtremeLinesPrimitive(series, pal) {
    return {
      paneViews() {
        return [{
          zOrder: () => "bottom",
          renderer: () => ({
            draw(target) {
              target.useMediaCoordinateSpace(({ context, mediaSize }) => {
                const y80 = series.priceToCoordinate(80);
                const y20 = series.priceToCoordinate(20);
                const w = mediaSize.width;
                const levels = [
                  { y: y80, lbl: "80", color: pal.isDark ? "rgba(242,54,69,0.62)" : "rgba(220,38,38,0.62)" },
                  { y: y20, lbl: "20", color: pal.isDark ? "rgba(77,199,165,0.62)" : "rgba(6,117,78,0.62)" }
                ];
                context.save();
                context.font = '700 10.5px Consolas, "SFMono-Regular", monospace';
                context.textAlign = "center";
                context.textBaseline = "middle";
                for (const lv of levels) {
                  if (lv.y === null) continue;
                  const py = Math.round(lv.y) + 0.5;
                  context.strokeStyle = lv.color;
                  context.lineWidth = 1;
                  context.setLineDash([2, 3]);
                  context.beginPath();
                  context.moveTo(0, py);
                  context.lineTo(w, py);
                  context.stroke();

                  const boxW = 22, boxH = 14;
                  const bx = w - boxW - 4, by = py - boxH / 2;
                  context.setLineDash([]);
                  context.fillStyle = pal.panel;
                  context.fillRect(bx, by, boxW, boxH);
                  context.fillStyle = lv.color;
                  context.fillText(lv.lbl, bx + boxW / 2, py + 0.5);
                }
                context.restore();
              });
            }
          })
        }];
      }
    };
  }

  const RANGE_LABELS = { "1W": "1 周", "1M": "1 月", "3M": "3 月", "6M": "半年", "YTD": "今年以来", "1Y": "1 年", "ALL": "全部" };

  function renderChart(preserveRange = null) {
    const accData = PORTFOLIO_DATA.accounts[account];
    const allItems = [...accData.holdings, ...accData.closedToday];
    const asset = allItems.find((a) => a.id === symbol);
    const pal = getPalette();

    $("[data-chart-mode-group]").hidden = Boolean(asset);
    $("[data-range-group]").hidden = Boolean(asset);
    $("[data-kline-period-group]").hidden = !asset;
    $("[data-back]").hidden = !asset;
    $("[data-tv-legend]").hidden = true;
    $("[data-tv-bench-legend]").hidden = Boolean(asset) || chartMode !== "twr";
    $("[data-tv-tooltip]").hidden = true;
    document.querySelectorAll("[data-rsi-pane]").forEach((el) => { el.hidden = !asset; });
    chartWrap.classList.toggle("stock-main", Boolean(asset));

    const rawCandles = asset ? PORTFOLIO_DATA.candles[asset.id] : null;
    const periodData = asset && rawCandles ? buildPeriodBars(rawCandles, klinePeriod) : null;
    const periodName = klinePeriod === "D" ? "日K" : klinePeriod === "W" ? "周K" : "月K";
    const isStockView = Boolean(asset && periodData);
    const fsBtn = $("[data-kline-fullscreen]");
    if (fsBtn) fsBtn.hidden = !isStockView;
    if (!isStockView && klineFullscreen) setKlineFullscreen(false);
    const hasAvgCost = Boolean(asset && !asset.isClosed && asset.avgCost > 0 && asset.chartAvgCost > 0);
    const leftAxisVisible = isStockView && klineLeftAxisOpen;

    const leftRail = $("[data-left-axis-rail]");
    if (leftRail) {
      leftRail.hidden = !isStockView;
      const toggleBtn = $("[data-left-axis-toggle]");
      toggleBtn.classList.toggle("is-active", klineLeftAxisOpen);
      toggleBtn.setAttribute("aria-pressed", String(klineLeftAxisOpen));
      toggleBtn.title = klineLeftAxisOpen ? "收起左侧百分比刻度" : "展开左侧百分比刻度";
      const refBtn = $("[data-left-axis-ref]");
      refBtn.hidden = !leftAxisVisible || !hasAvgCost;
      const isCostRef = klineLeftAxisRef === "cost" && hasAvgCost;
      $("[data-left-axis-ref-label]").textContent = isCostRef ? "均价" : "现价";
      if (isStockView && leftAxisVisible && hasAvgCost) {
        const lastBarPreview = periodData.candles[periodData.candles.length - 1];
        const prevBarPreview = periodData.candles.length > 1 ? periodData.candles[periodData.candles.length - 2] : lastBarPreview;
        const closeToneColor = lastBarPreview && prevBarPreview && lastBarPreview.close >= prevBarPreview.close ? pal.up : pal.down;
        const refColor = isCostRef ? pal.muted : closeToneColor;
        refBtn.style.background = refColor;
        refBtn.style.borderColor = refColor;
        refBtn.style.color = "#ffffff";
      } else {
        refBtn.style.background = "";
        refBtn.style.borderColor = "";
        refBtn.style.color = "";
      }
    }
    $("[data-tv-legend]").classList.toggle("has-left-axis", leftAxisVisible);
    $("[data-tv-rsi-legend]").classList.toggle("has-left-axis", leftAxisVisible);

    const sigPill = $("[data-signal-pill]");
    const klinePriceEl = $("[data-chart-kline-price]");
    const updateSignalPill = (rVal, u, l, closeVal) => {
      const bollPos = u !== null && l !== null && u > l ? Math.round(((closeVal - l) / (u - l)) * 100) : null;
      let label = `RSI ${rVal !== null ? rVal.toFixed(1) : "—"}${bollPos !== null ? ` · BOLL ${bollPos}%` : ""}`;
      let cls = "signal-pill";
      if (rVal !== null && rVal <= 30) { label = `超卖 · ${label}`; cls += " oversold"; }
      else if (rVal !== null && rVal >= 70) { label = `超买 · ${label}`; cls += " overbought"; }
      sigPill.className = cls;
      sigPill.textContent = label;
      sigPill.hidden = false;
    };
    if (asset && periodData) {
      const lastIdx = periodData.candles.length - 1;
      updateSignalPill(periodData.rsi[lastIdx], periodData.boll.upper[lastIdx], periodData.boll.lower[lastIdx], periodData.candles[lastIdx].close);
      if (klinePriceEl) klinePriceEl.hidden = false;
    } else {
      sigPill.hidden = true;
      if (klinePriceEl) { klinePriceEl.hidden = true; klinePriceEl.textContent = ""; }
    }

    destroyTvChart();

    if (typeof window.LightweightCharts === "undefined") {
      chartWrap.textContent = "本地图表库未能加载，请重新生成看板。";
      return;
    }

    const { createChart, AreaSeries, BaselineSeries, CandlestickSeries, LineSeries, LineStyle, LineType } = window.LightweightCharts;

    const baseChartOpts = (height, showTimeAxis) => ({
      width: chartWrap.clientWidth || 800,
      height,
      layout: {
        background: { color: pal.panel },
        textColor: pal.muted,
        fontFamily: 'Consolas, "SFMono-Regular", Menlo, monospace',
        fontSize: 11
      },
      grid: {
        vertLines: { visible: false },
        horzLines: { color: pal.isDark ? "rgba(255,255,255,0.045)" : "rgba(0,0,0,0.045)" }
      },
      crosshair: {
        vertLine: { color: pal.muted, width: 1, style: LineStyle.Dashed, labelBackgroundColor: pal.accent },
        horzLine: { color: pal.muted, width: 1, style: LineStyle.Dashed, labelBackgroundColor: pal.accent }
      },
      rightPriceScale: {
        borderColor: pal.border,
        minimumWidth: 84,
        scaleMargins: { top: 0.12, bottom: 0.21 }
      },
      timeScale: {
        borderColor: pal.border,
        visible: showTimeAxis,
        timeVisible: false,
        rightOffset: 6,
        barSpacing: 8
      }
    });

    if (asset && periodData) {
      const bars = periodData.candles;
      const barTimes = bars.map((b) => b.time);
      const barByTime = new Map(bars.map((b) => [b.time, b]));

      $("[data-chart-title]").textContent = `${asset.id} · ${periodName}`;
      const detailEl = $("[data-chart-detail]");
      if (periodData.boll.middle.at(-1) == null) {
        detailEl.textContent = "历史不足以计算 BOLL";
        detailEl.hidden = false;
      } else {
        detailEl.textContent = "";
        detailEl.hidden = true;
      }

      tvChart = createChart(chartWrap, {
        ...baseChartOpts(chartWrap.clientHeight || 310, false),
        leftPriceScale: leftAxisVisible ? {
          visible: true,
          borderColor: pal.border,
          minimumWidth: 68,
          scaleMargins: { top: 0.12, bottom: 0.21 }
        } : { visible: false },
        handleScale: leftAxisVisible ? {
          axisPressedMouseMove: { time: true, price: false },
          axisDoubleClickReset: { time: true, price: false },
          mouseWheel: true,
          pinch: true
        } : undefined
      });
      tvRsiChart = createChart(rsiWrap, {
        ...baseChartOpts(rsiWrap.clientHeight || 156, true),
        grid: { vertLines: { color: pal.border, style: LineStyle.Dotted }, horzLines: { visible: false } },
        handleScale: {
          axisPressedMouseMove: { time: true, price: false },
          axisDoubleClickReset: { time: true, price: false },
          mouseWheel: true,
          pinch: true
        },
        leftPriceScale: leftAxisVisible ? {
          visible: true,
          borderColor: pal.border,
          minimumWidth: 68,
          ticksVisible: false,
          autoScale: true,
          scaleMargins: { top: 0.08, bottom: 0.08 }
        } : { visible: false },
        rightPriceScale: {
          borderColor: pal.border,
          minimumWidth: 84,
          ticksVisible: false,
          autoScale: true,
          scaleMargins: { top: 0.08, bottom: 0.08 }
        }
      });

      const candleSeries = tvChart.addSeries(CandlestickSeries, {
        upColor: pal.up, downColor: pal.down,
        borderUpColor: pal.up, borderDownColor: pal.down,
        wickUpColor: pal.up, wickDownColor: pal.down,
        priceLineVisible: false,
        lastValueVisible: false
      });
      candleSeries.setData(bars);

      const lastBar = bars[bars.length - 1];
      if (lastBar) {
        const lastPrev = bars.length > 1 ? bars[bars.length - 2].close : lastBar.open;
        const lastToneColor = lastBar.close >= lastPrev ? pal.up : pal.down;
        candleSeries.createPriceLine({
          price: lastBar.close,
          color: lastToneColor, lineWidth: 1, lineStyle: LineStyle.Dotted, axisLabelVisible: true, title: "现价"
        });
      }

      if (!asset.isClosed && asset.avgCost > 0) {
        candleSeries.createPriceLine({
          price: asset.chartAvgCost,
          color: pal.muted, lineWidth: 1.2, lineStyle: LineStyle.Dashed, axisLabelVisible: true, title: "均价"
        });
      }

      const mkLineData = (arr) => barTimes.map((t, i) => (arr[i] !== null ? { time: t, value: arr[i] } : null)).filter(Boolean);
      const bollUpperSeries = tvChart.addSeries(LineSeries, { color: pal.bollUpper, lineWidth: 1, priceLineVisible: false, lastValueVisible: false });
      const bollMidSeries   = tvChart.addSeries(LineSeries, { color: pal.bollMid,   lineWidth: 1.2, priceLineVisible: false, lastValueVisible: false });
      const bollLowerSeries = tvChart.addSeries(LineSeries, { color: pal.bollLower, lineWidth: 1, priceLineVisible: false, lastValueVisible: false });
      bollUpperSeries.setData(mkLineData(periodData.boll.upper));
      bollMidSeries.setData(mkLineData(periodData.boll.middle));
      bollLowerSeries.setData(mkLineData(periodData.boll.lower));

      if (leftAxisVisible && lastBar) {
        const leftRefPrice = (klineLeftAxisRef === "cost" && hasAvgCost) ? asset.chartAvgCost : lastBar.close;
        const fmtRelPct = (p) => {
          if (!(leftRefPrice > 0)) return "";
          const v = ((p - leftRefPrice) / leftRefPrice) * 100;
          if (Math.abs(v) < 0.005) return "0.00%";
          return `${v > 0 ? "+" : ""}${v.toFixed(2)}%`;
        };
        const leftMirrorSeries = tvChart.addSeries(CandlestickSeries, {
          priceScaleId: "left",
          upColor: "rgba(0,0,0,0)",
          downColor: "rgba(0,0,0,0)",
          borderVisible: false,
          wickVisible: false,
          priceLineVisible: false,
          lastValueVisible: false,
          priceFormat: { type: "custom", minMove: 0.01, formatter: fmtRelPct }
        });
        const mirrorBars = bars.map((b, i) => {
          const u = periodData.boll.upper[i];
          const l = periodData.boll.lower[i];
          const hi = u !== null ? Math.max(b.high, u) : b.high;
          const lo = l !== null ? Math.min(b.low, l) : b.low;
          return { time: b.time, open: b.open, high: hi, low: lo, close: b.close };
        });
        leftMirrorSeries.setData(mirrorBars);

        const lastPrev = bars.length > 1 ? bars[bars.length - 2].close : lastBar.open;
        const lastToneColor = lastBar.close >= lastPrev ? pal.up : pal.down;
        leftMirrorSeries.createPriceLine({
          price: lastBar.close,
          lineVisible: false,
          axisLabelVisible: true,
          axisLabelColor: lastToneColor,
          axisLabelTextColor: "#ffffff",
          title: ""
        });
        if (hasAvgCost) {
          leftMirrorSeries.createPriceLine({
            price: asset.chartAvgCost,
            lineVisible: false,
            axisLabelVisible: true,
            axisLabelColor: pal.muted,
            axisLabelTextColor: "#ffffff",
            title: ""
          });
        }
      }

      const rawStockEvs = (accData.stockEvents && accData.stockEvents[asset.id]) || accData.bsTrades[asset.id] || [];
      const evMap = new Map();
      for (const ev of rawStockEvs) {
        const bKey = getBucketKey(ev.date, klinePeriod);
        const targetTime = periodData.bucketToBarTime.get(bKey);
        if (!targetTime) continue;
        const mKey = `${targetTime}_${ev.side}`;
        if (!evMap.has(mKey)) evMap.set(mKey, { date: targetTime, side: ev.side, items: [] });
        evMap.get(mKey).items.push(ev);
      }
      const stockEvByDate = new Map();
      const stockBadgeItems = [];
      const sideStyle = {
        B: { bg: pal.badgeB, position: "below" },
        S: { bg: pal.badgeS, position: "above" },
        T: { bg: pal.badgeT, position: "above" },
        D: { bg: pal.badgeD, position: "below" },
      };
      for (const group of evMap.values()) {
        const arr = stockEvByDate.get(group.date) || [];
        arr.push(group);
        stockEvByDate.set(group.date, arr);
        const bar = barByTime.get(group.date);
        const st = sideStyle[group.side];
        if (!bar || !st) continue;
        stockBadgeItems.push({
          time: group.date,
          price: st.position === "below" ? bar.low : bar.high,
          position: st.position,
          bg: st.bg,
          fg: pal.badgeFg,
          text: group.side,
        });
      }
      if (stockBadgeItems.length && typeof candleSeries.attachPrimitive === "function") {
        candleSeries.attachPrimitive(createCircleHaloMarkersPrimitive(tvChart, candleSeries, stockBadgeItems, pal.badgeRing));
      }

      const rsiData = barTimes.map((t, i) => (periodData.rsi[i] !== null ? { time: t, value: periodData.rsi[i] } : {time: t}));
      const fixedRsiRange = () => ({ priceRange: { minValue: 0, maxValue: 100 } });

      const rsiSeries = tvRsiChart.addSeries(LineSeries, {
        color: pal.rsi,
        lineWidth: 1.8,
        priceLineVisible: false,
        lastValueVisible: false,
        priceFormat: {
          type: "custom",
          minMove: 0.1,
          formatter: (p) => {
            const r = Math.round(p * 10) / 10;
            if (r === 0 || r === 50 || r === 100 || r === 30 || r === 70) return String(r);
            if (r === 20 || r === 40 || r === 60 || r === 80) return "";
            return r.toFixed(1);
          }
        },
        autoscaleInfoProvider: fixedRsiRange
      });
      rsiSeries.setData(rsiData);
      if (leftAxisVisible) {
        const rsiLeftSpacer = tvRsiChart.addSeries(LineSeries, {
          priceScaleId: "left",
          color: "rgba(0,0,0,0)",
          lineWidth: 1,
          priceLineVisible: false,
          lastValueVisible: false,
          crosshairMarkerVisible: false,
          priceFormat: { type: "custom", minMove: 1, formatter: () => "" },
          autoscaleInfoProvider: fixedRsiRange
        });
        rsiLeftSpacer.setData(rsiData);
      }

      if (typeof rsiSeries.attachPrimitive === "function") {
        rsiSeries.attachPrimitive(createRsiExtremeLinesPrimitive(rsiSeries, pal));
        rsiSeries.attachPrimitive(createRsiThresholdFillPrimitive(tvRsiChart, rsiSeries, rsiData, pal));
      }

      rsiSeries.createPriceLine({ price: 100, lineVisible: false, axisLabelVisible: true, axisLabelColor: pal.panel, axisLabelTextColor: pal.muted, title: "" });
      rsiSeries.createPriceLine({ price: 70, color: pal.isDark ? "rgba(242,54,69,0.85)" : "rgba(220,38,38,0.85)", lineWidth: 2, lineStyle: LineStyle.Dashed, axisLabelVisible: true, title: "" });
      rsiSeries.createPriceLine({ price: 50, color: pal.isDark ? "rgba(161,161,170,0.34)" : "rgba(107,114,128,0.38)", lineWidth: 1, lineStyle: LineStyle.Dotted, axisLabelVisible: true, axisLabelColor: pal.panel, axisLabelTextColor: pal.muted, title: "" });
      rsiSeries.createPriceLine({ price: 30, color: pal.isDark ? "rgba(77,199,165,0.85)" : "rgba(6,117,78,0.85)", lineWidth: 2, lineStyle: LineStyle.Dashed, axisLabelVisible: true, title: "" });
      rsiSeries.createPriceLine({ price: 0, lineVisible: false, axisLabelVisible: true, axisLabelColor: pal.panel, axisLabelTextColor: pal.muted, title: "" });

      let syncingRange = false;
      tvChart.timeScale().subscribeVisibleLogicalRangeChange((r) => {
        if (syncingRange || !r || !tvRsiChart) return;
        syncingRange = true;
        tvRsiChart.timeScale().setVisibleLogicalRange(r);
        syncingRange = false;
      });
      tvRsiChart.timeScale().subscribeVisibleLogicalRangeChange((r) => {
        if (syncingRange || !r || !tvChart) return;
        syncingRange = true;
        tvChart.timeScale().setVisibleLogicalRange(r);
        syncingRange = false;
      });

      const defaultSpan = klinePeriod === "D" ? 100 : klinePeriod === "W" ? 80 : bars.length;
      if (preserveRange) {
        tvChart.timeScale().setVisibleLogicalRange(preserveRange);
        tvRsiChart.timeScale().setVisibleLogicalRange(preserveRange);
      } else if (bars.length > defaultSpan) {
        const initRange = { from: bars.length - defaultSpan, to: bars.length + 4 };
        tvChart.timeScale().setVisibleLogicalRange(initRange);
        tvRsiChart.timeScale().setVisibleLogicalRange(initRange);
      } else {
        tvChart.timeScale().fitContent();
        tvRsiChart.timeScale().fitContent();
      }

      const idxByDate = new Map(barTimes.map((d, i) => [d, i]));
      const tooltipEl = $("[data-tv-tooltip]");

      const updateStockReadout = (dateIso, pointerPoint = null) => {
        const idx = idxByDate.get(dateIso) ?? (bars.length - 1);
        const c = bars[idx];
        const prevClose = idx > 0 ? bars[idx - 1].close : c.open;
        const chg = c.close - prevClose;
        const chgPct = prevClose > 0 ? (chg / prevClose) * 100 : 0;
        const chgTone = tone(chg);
        const mid = periodData.boll.middle[idx];
        const upB = periodData.boll.upper[idx];
        const loB = periodData.boll.lower[idx];
        const rVal = periodData.rsi[idx];
        const dayEvs = stockEvByDate.get(c.time) || [];
        const formatEvSummary = (ev) => {
          if (ev.side === "B" || ev.side === "S") return `${ev.side === "B" ? "买入" : "卖出"} ${fmtQty(ev.qty)} 股 @ ${usd(ev.price)}`;
          if (ev.side === "T") return `转仓${ev.dir === "in" ? "转入" : "转出"} ${fmtQty(ev.qty)} 股`;
          if (ev.side === "D") {
            const ps = ev.perShareGross != null
              ? `（每股 ${fmtPerShare(ev.perShareGross)} / ${fmtPerShare(ev.perShareNet)}）`
              : "（待同步除息公告后显示每股数据）";
            return `分红 税前 ${usd(ev.gross)} / 税后 ${usd(ev.net)}${ps}`;
          }
          return "";
        };
        const formatEvTooltip = (ev) => {
          if (ev.side === "D") {
            if (ev.perShareGross != null && ev.shares != null) {
              return `${escapeHtml(ev.date)} 分红 (${fmtQty(ev.shares)} 股)<div class="tv-tt-bs-sub">总额 税前 ${usd(ev.gross)} / 税后 ${usd(ev.net)} · 每股 ${fmtPerShare(ev.perShareGross)} / ${fmtPerShare(ev.perShareNet)}</div>`;
            }
            return `${escapeHtml(ev.date)} 分红<div class="tv-tt-bs-sub">总额 税前 ${usd(ev.gross)} / 税后 ${usd(ev.net)} · 待行情同步除息公告后显示每股数据</div>`;
          }
          return `${escapeHtml(ev.date)} ${escapeHtml(formatEvSummary(ev))}`;
        };

        if (klinePriceEl) {
          klinePriceEl.className = `card-kline-price ${chgTone}`;
          klinePriceEl.textContent = `${c.close.toFixed(2)} (${signedPct(chgPct)})`;
        }
        updateSignalPill(rVal, upB, loB, c.close);
        const rsiToneColor = rVal !== null && rVal >= 70 ? pal.up : rVal !== null && rVal <= 30 ? pal.down : pal.rsi;
        $("[data-tv-rsi-legend]").innerHTML =
          `<span style="color:${pal.muted}">RSI(14)</span> <strong style="color:${rsiToneColor}">${rVal !== null ? rVal.toFixed(2) : "—"}</strong>`;

        $("[data-chart-readout]").textContent = `${c.time} · 收 ${usd(c.close)}`;
        $("[data-chart-event]").textContent = dayEvs.length
          ? dayEvs.flatMap((g) => g.items).map(formatEvSummary).filter(Boolean).join("；")
          : "";

        if (pointerPoint && pointerPoint.x >= 0 && pointerPoint.y >= 0 && pointerPoint.x <= chartWrap.clientWidth && pointerPoint.y <= chartWrap.clientHeight) {
          const rsiBlock = rVal !== null
            ? `<div class="tv-tt-sep"></div><div class="tv-tt-section">RSI</div><div class="tv-tt-row"><span class="tv-tt-k">RSI(14)</span><span class="tv-tt-v" style="color:${rsiToneColor}">${rVal.toFixed(2)}</span></div>`
            : "";
          const bollBlock = mid !== null
            ? `<div class="tv-tt-sep"></div><div class="tv-tt-section">BOLL(20, 2)</div>` +
              `<div class="tv-tt-row"><span class="tv-tt-k">上轨</span><span class="tv-tt-v" style="color:${pal.bollUpper}">${usd(upB)}</span></div>` +
              `<div class="tv-tt-row"><span class="tv-tt-k">中轨</span><span class="tv-tt-v" style="color:${pal.bollMid}">${usd(mid)}</span></div>` +
              `<div class="tv-tt-row"><span class="tv-tt-k">下轨</span><span class="tv-tt-v" style="color:${pal.bollLower}">${usd(loB)}</span></div>`
            : "";
          const bsHtml = dayEvs.length
            ? `<div class="tv-tt-bs">${dayEvs.flatMap((g) => g.items).map(formatEvTooltip).join("<br>")}</div>`
            : "";
          tooltipEl.innerHTML =
            `<div class="tv-tt-date">${c.time} · ${periodName}</div>` +
            `<div class="tv-tt-row"><span class="tv-tt-k">开盘</span><span class="tv-tt-v ${chgTone}">${usd(c.open)}</span></div>` +
            `<div class="tv-tt-row"><span class="tv-tt-k">最高</span><span class="tv-tt-v ${chgTone}">${usd(c.high)}</span></div>` +
            `<div class="tv-tt-row"><span class="tv-tt-k">最低</span><span class="tv-tt-v ${chgTone}">${usd(c.low)}</span></div>` +
            `<div class="tv-tt-row"><span class="tv-tt-k">收盘</span><span class="tv-tt-v ${chgTone}">${usd(c.close)}</span></div>` +
            `<div class="tv-tt-row"><span class="tv-tt-k">涨跌</span><span class="tv-tt-v ${chgTone}">${signedUsd(chg)} (${signedPct(chgPct)})</span></div>` +
            rsiBlock + bollBlock + bsHtml;
          tooltipEl.hidden = false;
          const ttW = tooltipEl.offsetWidth || 174;
          const leftAxisW = leftAxisVisible && tvChart ? Math.round(tvChart.priceScale("left").width() || 68) : 0;
          const rightAxisW = tvChart ? Math.round(tvChart.priceScale("right").width() || 84) : 84;
          const cursorX = pointerPoint.x + leftAxisW;
          const pos = computeKlineTooltipPos(cursorX, chartWrap.clientWidth, leftAxisW, ttW, rightAxisW);
          tooltipEl.style.left = pos.left !== null ? `${pos.left}px` : "auto";
          tooltipEl.style.right = pos.right !== null ? `${pos.right}px` : "auto";
          tooltipEl.style.top = `${pos.top}px`;
        } else {
          tooltipEl.hidden = true;
        }
      };

      let syncingCross = false;
      let activeIdx = null;
      let keyboardDriven = false;
      let navToken = 0;

      const syncCrosshairAtIndex = (idx, withTooltip = true) => {
        if (!tvChart || idx < 0 || idx >= bars.length) return;
        const bar = bars[idx];
        const tStr = bar.time;
        const rVal = periodData.rsi[idx];
        syncingCross = true;
        if (typeof tvChart.setCrosshairPosition === "function") {
          tvChart.setCrosshairPosition(bar.close, tStr, candleSeries);
        }
        if (tvRsiChart) {
          if (rVal !== null && typeof tvRsiChart.setCrosshairPosition === "function") {
            tvRsiChart.setCrosshairPosition(rVal, tStr, rsiSeries);
          } else if (typeof tvRsiChart.clearCrosshairPosition === "function") {
            tvRsiChart.clearCrosshairPosition();
          }
        }
        let point = null;
        if (withTooltip) {
          const rawX = tvChart.timeScale().timeToCoordinate(tStr);
          const rawY = candleSeries.priceToCoordinate(bar.close);
          if (rawX !== null) {
            point = {
              x: rawX,
              y: rawY !== null ? rawY : Math.round((chartWrap.clientHeight || 310) * 0.35)
            };
          }
        }
        updateStockReadout(tStr, point);
        syncingCross = false;
      };

      klineKeyNav = {
        move(step) {
          if (!tvChart || !bars.length) return;
          const vr = tvChart.timeScale().getVisibleLogicalRange();
          const res = stepKlineCursor(activeIdx, step, bars.length, vr);
          if (!res) return;
          activeIdx = res.idx;
          keyboardDriven = true;
          const token = ++navToken;
          if (res.range) {
            syncingRange = true;
            tvChart.timeScale().setVisibleLogicalRange(res.range);
            if (tvRsiChart) tvRsiChart.timeScale().setVisibleLogicalRange(res.range);
            syncingRange = false;
          }
          syncCrosshairAtIndex(activeIdx, true);
          if (res.range && typeof requestAnimationFrame === "function") {
            requestAnimationFrame(() => {
              if (token === navToken && keyboardDriven && activeIdx === res.idx) {
                syncCrosshairAtIndex(activeIdx, true);
              }
            });
          }
        },
        clear() {
          if (!keyboardDriven && activeIdx === null) return false;
          navToken++;
          activeIdx = null;
          keyboardDriven = false;
          syncingCross = true;
          if (tvChart && typeof tvChart.clearCrosshairPosition === "function") tvChart.clearCrosshairPosition();
          if (tvRsiChart && typeof tvRsiChart.clearCrosshairPosition === "function") tvRsiChart.clearCrosshairPosition();
          updateStockReadout(barTimes[barTimes.length - 1], null);
          syncingCross = false;
          return true;
        }
      };

      tvChart.subscribeCrosshairMove((param) => {
        if (syncingCross) return;
        syncingCross = true;
        if (!param || !param.time || !param.point) {
          if (!keyboardDriven) {
            activeIdx = null;
            updateStockReadout(barTimes[barTimes.length - 1], null);
            if (tvRsiChart && typeof tvRsiChart.clearCrosshairPosition === "function") tvRsiChart.clearCrosshairPosition();
          }
        } else {
          keyboardDriven = false;
          const tStr = isoTime(param.time);
          const idx = idxByDate.get(tStr);
          activeIdx = idx !== undefined ? idx : null;
          updateStockReadout(tStr, param.point);
          if (tvRsiChart && idx !== undefined && periodData.rsi[idx] !== null && typeof tvRsiChart.setCrosshairPosition === "function") {
            tvRsiChart.setCrosshairPosition(periodData.rsi[idx], tStr, rsiSeries);
          } else if (tvRsiChart && idx !== undefined) tvRsiChart.clearCrosshairPosition();
        }
        syncingCross = false;
      });
      tvRsiChart.subscribeCrosshairMove((param) => {
        if (syncingCross) return;
        syncingCross = true;
        if (!param || !param.time || !param.point) {
          if (!keyboardDriven) {
            activeIdx = null;
            updateStockReadout(barTimes[barTimes.length - 1], null);
            if (tvChart && typeof tvChart.clearCrosshairPosition === "function") tvChart.clearCrosshairPosition();
          }
        } else {
          keyboardDriven = false;
          const tStr = isoTime(param.time);
          const idx = idxByDate.get(tStr);
          activeIdx = idx !== undefined ? idx : null;
          updateStockReadout(tStr, null);
          const bar = barByTime.get(tStr);
          if (tvChart && bar && typeof tvChart.setCrosshairPosition === "function") {
            tvChart.setCrosshairPosition(bar.close, tStr, candleSeries);
          }
        }
        syncingCross = false;
      });

      updateStockReadout(barTimes[barTimes.length - 1], null);

      const extraEl = $("[data-chart-extra]");
      if (account === "all" && asset.schwabQty > 0 && asset.ibkrQty > 0) {
        extraEl.hidden = false;
        extraEl.textContent = `分仓：嘉信 ${fmtQty(asset.schwabQty)} · 盈透 ${fmtQty(asset.ibkrQty)}`;
      } else {
        extraEl.hidden = true;
      }
    } else {
      const s = accData.series;
      const first = getRangeStartIdx(s.dates, rangeKey);
      const sliceDays = s.dates.slice(first);
      const valueSeries = s.values.slice(first);
      const twrSeries = rebaseTwr(s, first);
      const isTwr = chartMode === "twr";
      const segmentCount = new Set(s.twrSegments.slice(first).filter((v) => v != null)).size;
      const cumNetFlows = [];
      let runningFlow = 0;
      for (const fl of (s.extFlows || [])) {
        runningFlow += fl || 0;
        cumNetFlows.push(Number(runningFlow.toFixed(2)));
      }
      const netFlowSeries = cumNetFlows.slice(first);
      const endTwr = twrSeries.at(-1);
      const isPositiveTwr = endTwr != null && endTwr >= 0;
      const endVal = valueSeries.at(-1);
      const endFlow = netFlowSeries.at(-1);
      const valDiff = valueSeries[0] != null && endVal != null ? endVal - valueSeries[0] : null;
      const isPositiveVal = endVal != null && endFlow != null ? endVal >= endFlow : (valDiff == null || valDiff >= 0);
      const wfUpLine = pal.isDark ? "#e56b6f" : pal.up;
      const wfDownLine = pal.down;
      const lineColor = isTwr
        ? (endTwr == null ? pal.accent : isPositiveTwr ? pal.up : pal.down)
        : (isPositiveVal ? wfUpLine : wfDownLine);

      $("[data-chart-title]").textContent = isTwr ? "组合收益率走势 (TWR)" : "组合价值走势";
      $("[data-chart-detail]").hidden = false;
      $("[data-chart-detail]").innerHTML = sliceDays.length
        ? (isTwr
            ? `${RANGE_LABELS[rangeKey]} (${sliceDays[0]} ~ ${sliceDays[sliceDays.length - 1]}) <span class="${tone(endTwr)}">${signedPct(endTwr)}</span>${segmentCount > 1 ? ` · 最后一段（共 ${segmentCount} 段）` : ""}`
            : `${RANGE_LABELS[rangeKey]} (${sliceDays[0]} ~ ${sliceDays[sliceDays.length - 1]}) <span class="${tone(valDiff)}">${signedUsd(valDiff)}</span>`)
        : "";

      tvChart = createChart(chartWrap, {
        ...baseChartOpts(chartWrap.clientHeight || 360, true),
        timeScale: {
          borderColor: pal.border,
          visible: true,
          timeVisible: false,
          rightOffset: 0,
          fixLeftEdge: true,
          fixRightEdge: true
        }
      });

      const areaSeries = tvChart.addSeries(AreaSeries, {
        lineColor,
        lineWidth: 2.2,
        lineType: LineType ? LineType.Curved : 2,
        crosshairMarkerVisible: true,
        crosshairMarkerRadius: 5,
        crosshairMarkerBorderWidth: 2,
        crosshairMarkerBorderColor: pal.panel,
        crosshairMarkerBackgroundColor: lineColor,
        topColor: isTwr
          ? (endTwr == null ? (pal.isDark ? "rgba(244,244,245,0.18)" : "rgba(24,24,27,0.12)") : isPositiveTwr ? (pal.isDark ? "rgba(242,54,69,0.26)" : "rgba(220,38,38,0.16)") : (pal.isDark ? "rgba(77,199,165,0.26)" : "rgba(6,117,78,0.16)"))
          : (isPositiveVal
              ? (pal.isDark ? "rgba(229,107,111,0.22)" : "rgba(220,38,38,0.14)")
              : (pal.isDark ? "rgba(77,199,165,0.20)" : "rgba(6,117,78,0.14)")),
        bottomColor: isTwr
          ? "rgba(0,0,0,0)"
          : (isPositiveVal
              ? (pal.isDark ? "rgba(229,107,111,0.02)" : "rgba(220,38,38,0.01)")
              : (pal.isDark ? "rgba(77,199,165,0.02)" : "rgba(6,117,78,0.01)")),
        priceFormat: isTwr
          ? { type: "custom", minMove: 0.01, formatter: formatReturnValue, tickmarksFormatter: formatReturnTicks }
          : { type: "custom", formatter: (p) => `$${Math.round(p).toLocaleString("en-US")}` }
      });

      areaSeries.setData(sliceDays.map((time, i) => {
        const value = (isTwr ? twrSeries : valueSeries)[i];
        return value == null ? {time} : {time, value};
      }));

      const benchReturns = {};
      if (isTwr && PORTFOLIO_DATA.benchmarks) {
        const benchCfg = {
          SPY: { line: pal.spyLine, dot: pal.spyDot, text: pal.spyText },
          QQQ: { line: pal.qqqLine, dot: pal.qqqDot, text: pal.qqqText },
        };
        for (const sym of ["SPY", "QQQ"]) {
          const rawPairs = PORTFOLIO_DATA.benchmarks[sym];
          if (!rawPairs || !rawPairs.length) continue;
          const byDate = new Map(rawPairs);
          let baseClose = null;
          for (const d of sliceDays) {
            if (byDate.has(d)) { baseClose = byDate.get(d); break; }
          }
          if (!baseClose || baseClose <= 0) continue;
          const seriesVals = sliceDays.map((d) => (byDate.has(d) ? Number((((byDate.get(d) / baseClose) - 1) * 100).toFixed(4)) : null));
          benchReturns[sym] = seriesVals;
          if (showBenchmarks[sym]) {
            const bLine = tvChart.addSeries(LineSeries, {
              color: benchCfg[sym].line,
              lineWidth: 1.15,
              lineType: LineType ? LineType.Curved : 2,
              lineStyle: LineStyle.Dashed,
              priceLineVisible: false,
              lastValueVisible: false,
              crosshairMarkerVisible: true,
              crosshairMarkerRadius: 3.5,
              crosshairMarkerBorderWidth: 1.5,
              crosshairMarkerBorderColor: pal.panel,
              crosshairMarkerBackgroundColor: benchCfg[sym].dot,
              priceFormat: { type: "custom", minMove: 0.01, formatter: formatReturnValue },
            });
            bLine.setData(sliceDays.map((time, i) => (seriesVals[i] == null ? { time } : { time, value: seriesVals[i] })));
          }
        }
      }

      if (isTwr) {
        areaSeries.createPriceLine({ price: 0, color: pal.faint, lineWidth: 1, lineStyle: LineStyle.Dashed, axisLabelVisible: false, title: "" });
      } else if (netFlowSeries.length === sliceDays.length) {
        const netFlowLine = tvChart.addSeries(LineSeries, {
          color: pal.isDark ? "rgba(212,212,216,0.45)" : "rgba(107,114,128,0.55)",
          lineWidth: 1.2,
          lineStyle: LineStyle.Dashed,
          priceLineVisible: false,
          lastValueVisible: false,
          crosshairMarkerVisible: false,
          priceFormat: { type: "custom", formatter: (p) => `$${Math.round(p).toLocaleString("en-US")}` }
        });
        netFlowLine.setData(sliceDays.map((time, i) => ({ time, value: netFlowSeries[i] })));
      }

      const eventBadges = [];
      sliceDays.forEach((t, i) => {
        const ev = s.events[t];
        const price = (isTwr ? twrSeries : valueSeries)[i];
        if (!ev || price == null) return;
        const kind = ev.includes("入金") ? "入金" : ev.includes("出金") ? "出金" : "转仓";
        const dot = kind === "入金"
          ? (pal.isDark ? "#e6a95c" : "#c97a10")
          : kind === "出金"
            ? (pal.isDark ? "#5fc3a4" : "#0b8057")
            : (pal.isDark ? "#8aa6cc" : "#5b7db5");
        eventBadges.push({ time: t, text: kind, dot });
      });
      if (eventBadges.length && typeof areaSeries.attachPrimitive === "function") {
        areaSeries.attachPrimitive(createBadgeMarkersPrimitive(tvChart, areaSeries, eventBadges, pal));
      }

      tvChart.timeScale().fitContent();

      const idxInSlice = new Map(sliceDays.map((d, i) => [d, i]));
      const benchLegendEl = $("[data-tv-bench-legend]");
      const tooltipEl = $("[data-tv-tooltip]");
      const updatePortReadout = (dateIso, pointerPoint = null) => {
        const i = idxInSlice.get(dateIso) ?? (sliceDays.length - 1);
        if (i < 0) return;
        const pctDay = twrSeries[i];
        const vDay = valueSeries[i];
        const fDay = netFlowSeries[i];
        const evText = s.events[sliceDays[i]] || "";
        $("[data-chart-readout]").innerHTML = isTwr
          ? `${sliceDays[i]} 收盘 · ${segmentCount > 1 ? "分段" : "区间"}收益 <strong class="${tone(pctDay)}">${signedPct(pctDay)}</strong> · 总价值 <strong>${vDay == null ? "—" : usd(vDay)}</strong>`
          : `${sliceDays[i]} 收盘 · 总价值 <strong>${vDay == null ? "—" : usd(vDay)}</strong> · 净存入 <strong>${fDay == null ? "—" : usd(fDay)}</strong> · ${segmentCount > 1 ? "分段" : "区间"}收益 <strong class="${tone(pctDay)}">${signedPct(pctDay)}</strong>`;
        $("[data-chart-event]").textContent = evText;
        if (isTwr && benchLegendEl) {
          const rows = [
            `<div class="tv-leg-row"><span class="leg-dot" style="background:${lineColor}"></span><span class="leg-name">投资组合</span><span class="leg-val ${tone(pctDay)}">${signedPct(pctDay)}</span></div>`,
          ];
          const bMeta = { SPY: { dot: pal.spyDot, text: pal.spyText }, QQQ: { dot: pal.qqqDot, text: pal.qqqText } };
          for (const sym of ["SPY", "QQQ"]) {
            if (!benchReturns[sym]) continue;
            const bVal = benchReturns[sym][i];
            const isOn = Boolean(showBenchmarks[sym]);
            rows.push(
              `<button class="tv-leg-row tv-leg-btn ${isOn ? "" : "off"}" type="button" data-bench-toggle="${sym}" aria-pressed="${isOn}">` +
              `<span class="leg-dot" style="background:${bMeta[sym].dot}"></span><span class="leg-name">${sym}</span>` +
              `<span class="leg-val" style="color:${bMeta[sym].text}">${signedPct(bVal)}</span></button>`
            );
          }
          benchLegendEl.innerHTML = rows.join("");
          benchLegendEl.hidden = false;
        }
        if (pointerPoint && pointerPoint.x >= 0 && pointerPoint.y >= 0 && pointerPoint.x <= chartWrap.clientWidth && pointerPoint.y <= chartWrap.clientHeight) {
          const benchRows = isTwr
            ? ["SPY", "QQQ"].filter((sym) => showBenchmarks[sym] && benchReturns[sym]).map((sym) => {
                const col = sym === "SPY" ? pal.spyText : pal.qqqText;
                return `<div class="tv-tt-row"><span class="tv-tt-k">${sym}</span><span class="tv-tt-v" style="color:${col}">${signedPct(benchReturns[sym][i])}</span></div>`;
              }).join("")
            : "";
          const flowRow = !isTwr
            ? `<div class="tv-tt-row"><span class="tv-tt-k">净存入</span><span class="tv-tt-v">${fDay == null ? "—" : usd(fDay)}</span></div>`
            : "";
          const evHtml = evText ? `<div class="tv-tt-bs">${escapeHtml(evText)}</div>` : "";
          tooltipEl.innerHTML =
            `<div class="tv-tt-date">${sliceDays[i]} · 收盘</div>` +
            `<div class="tv-tt-row"><span class="tv-tt-k">投资组合</span><span class="tv-tt-v ${tone(pctDay)}">${signedPct(pctDay)}</span></div>` +
            `<div class="tv-tt-row"><span class="tv-tt-k">总价值</span><span class="tv-tt-v">${vDay == null ? "—" : usd(vDay)}</span></div>` +
            flowRow + benchRows + evHtml;
          tooltipEl.hidden = false;
          const ttW = tooltipEl.offsetWidth || 178;
          const ttH = tooltipEl.offsetHeight || 110;
          const leftPos = pointerPoint.x + 18 + ttW > chartWrap.clientWidth - 70
            ? Math.max(10, pointerPoint.x - ttW - 18)
            : pointerPoint.x + 18;
          const topPos = Math.max(12, Math.min(chartWrap.clientHeight - ttH - 12, pointerPoint.y - 20));
          tooltipEl.style.left = `${leftPos}px`;
          tooltipEl.style.top = `${topPos}px`;
        } else {
          tooltipEl.hidden = true;
        }
      };
      updatePortReadout(sliceDays[sliceDays.length - 1], null);
      tvChart.subscribeCrosshairMove((param) => {
        if (!param || !param.time || !param.point) updatePortReadout(sliceDays[sliceDays.length - 1], null);
        else updatePortReadout(isoTime(param.time), param.point);
      });
      $("[data-chart-extra]").hidden = true;
    }

    tvResizeObserver = new ResizeObserver(resizeActiveCharts);
    tvResizeObserver.observe(chartWrap);
    if (rsiWrap) tvResizeObserver.observe(rsiWrap);
  }

  function render(updateChart = true) {
    const accData = PORTFOLIO_DATA.accounts[account];
    const dir = sortDir === "desc" ? -1 : 1;
    const held = [...accData.holdings].sort((a, b) => {
      const metric = (item) => {
        if (sortBy === "pnl") return item.dayGain ?? -Infinity;
        if (sortBy === "unrealized") return item.unrealized;
        if (sortBy === "totalReturn") return item.totalReturn ?? -Infinity;
        return item.mv;
      };
      const va = metric(a), vb = metric(b);
      if (va === vb || Math.abs(va - vb) < 1e-6) return a.id.localeCompare(b.id);
      return (va - vb) * dir;
    });
    const closedToday = accData.closedToday;

    const ledger = PORTFOLIO_DATA.ledgerByBroker;
    const brokers = account === "all" ? ["charles_schwab", "ibkr"] : [account === "schwab" ? "charles_schwab" : "ibkr"];
    const coverage = brokers.map((broker) => {
      const label = broker === "ibkr" ? "盈透" : "嘉信";
      const entry = ledger[broker];
      return `${label}报表 ${entry.coverageEnd || "未知"} · 最近流水 ${entry.lastActivity || "无"}`;
    });
    $("[data-market-meta]").title = [
      `行情更新 ${PORTFOLIO_DATA.fetchedAt || "未知"}`, ...coverage, ...PORTFOLIO_DATA.qualityFlags,
    ].join("\n");
    $("[data-ledger-status]").textContent = `${coverage.join(" / ")}${accData.pendingEvents ? ` · 待纳入 ${accData.pendingEvents} 条` : ""}`;
    $("[data-holding-count]").textContent = `${held.length} 只持仓`;
    $("[data-value]").textContent = usd(accData.totalValue);
    $("[data-sec-mv]").textContent = usd(accData.secTotal);
    $("[data-sec-pct]").textContent = pct(accData.secPct);
    $("[data-cash-pct]").textContent = pct(accData.cashWeight);
    $("[data-cash-usd]").textContent = usd(accData.cashUsdEquiv);

    const allocBarEl = $("[data-alloc-bar]");
    if (allocBarEl) {
      const secBarPct = Math.max(0, Math.min(100, Number(accData.secPct) || 0));
      const cashBarPct = Math.max(0, 100 - secBarPct);
      $("[data-alloc-sec]").style.width = `${secBarPct.toFixed(2)}%`;
      $("[data-alloc-cash]").style.width = `${cashBarPct.toFixed(2)}%`;
      allocBarEl.style.gap = (secBarPct > 0 && cashBarPct > 0) ? "2px" : "0px";
      allocBarEl.title = `证券市值 ${pct(accData.secPct)} · 现金 ${pct(accData.cashWeight)}`;
    }

    const cashLines = CCY_ORDER
      .filter((ccy) => Math.abs(accData.cashBalances[ccy] || 0) > 1e-6)
      .map((ccy) => `<span class="cash-ccy">${ccy}</span><span class="cash-amt">${fmtCcy(ccy, accData.cashBalances[ccy])}</span>`);
    $("[data-cash-lines]").innerHTML = cashLines.length ? cashLines.join("") : '<span class="split-pct">—</span>';

    const unEl = $("[data-unrealized]");
    unEl.textContent = signedUsd(accData.unrealized);
    unEl.className = `kpi-val ${tone(accData.unrealized)}`;
    const unPctEl = $("[data-unrealized-pct]");
    unPctEl.textContent = accData.unrealizedPct === null ? "—" : signedPct(accData.unrealizedPct);
    unPctEl.className = `kpi-badge ${tone(accData.unrealized)}`;

    const dayVal = accData.daySecurityPnl !== undefined ? accData.daySecurityPnl : accData.dayPnl;
    const dayPctVal = accData.daySecurityPnlPct !== undefined ? accData.daySecurityPnlPct : accData.dayPnlPct;
    $("[data-lastday-summary]").innerHTML =
      `<span class="lastday-amt ${tone(dayVal)}">${signedUsd(dayVal)}</span>` +
      `<span class="lastday-pct ${tone(dayVal)}">${dayPctVal === null ? "—" : signedPct(dayPctVal)}</span>`;
    $("[data-lastday-summary]").title = dayVal == null ? "日盈亏需要上一会话的完整估值" : "";

    const trEl = $("[data-total-return]");
    trEl.textContent = signedUsd(accData.totalReturn);
    trEl.className = `kpi-val ${tone(accData.totalReturn)}`;
    trEl.title = "";
    const trPctEl = $("[data-total-return-pct]");
    trPctEl.textContent = accData.totalReturnPct === null ? "—" : signedPct(accData.totalReturnPct);
    trPctEl.className = `kpi-badge ${tone(accData.totalReturn)}`;
    if (activePopoverKey) refreshKpiPopover();

    $("[data-realized]").innerHTML =
      `<span class="${tone(accData.realizedGain)}">${signedUsd(accData.realizedGain)} (${accData.realizedPct === null ? "—" : signedPct(accData.realizedPct)})</span>`;
    $("[data-total-div]").innerHTML = `<span class="${tone(accData.totalDivNet)}">${signedUsd(accData.totalDivNet)}</span>`;
    const refundEl = $("[data-pending-refund]");
    if (refundEl) {
      const refVal = accData.pendingTaxRefund ?? 0;
      refundEl.innerHTML = `<span class="${tone(refVal)}">${usd(refVal)}</span>`;
    }

    ["pnl", "unrealized", "totalReturn", "weight", "value"].forEach((key) => {
      const th = $(`th[data-sort="${key}"]`);
      const arrow = $(`[data-arrow="${key}"]`);
      if (!th || !arrow) return;
      const active = sortBy === key;
      th.classList.toggle("active", active);
      arrow.textContent = active ? (sortDir === "desc" ? "↓" : "↑") : "";
    });

    const renderTickerCell = (a, tags) => {
      const symDesc = SYMBOL_NAMES[a.id] || "";
      return `<td><div class="ticker-wrap">${renderTickerIcon(a.id)}<div class="ticker-info"><div class="ticker-cell"><button type="button" class="ticker-btn" tabindex="-1">${escapeHtml(a.id)}</button>${tags.join("")}</div>${symDesc ? `<span class="ticker-desc" title="${escapeHtml(symDesc)}">${escapeHtml(symDesc)}</span>` : ""}</div></div></td>`;
    };

    const rowHtml = (a) => {
      const isClosed = a.isClosed;
      const isSelected = symbol === a.id;
      const tags = [];
      if (isClosed) tags.push('<span class="tag tag-closed">清仓</span>');
      else {
        if (a.boughtToday) tags.push('<span class="tag tag-buy">买</span>');
        if (a.soldToday) tags.push('<span class="tag tag-sell">卖</span>');
      }
      if (a.divToday) tags.push('<span class="tag tag-div">派息</span>');
      const isCoreWeight = !isClosed && a.weight != null && a.weight > 5;
      const totalRetTip = !isClosed
        ? `未实现盈亏 ${signedUsd(a.unrealized)} · 已实现 ${signedUsd(a.realizedGain ?? 0)} · 税后股息 ${signedUsd(a.totalDivNet ?? 0)}`
        : "";

      return `
        <tr class="clickable ${isClosed ? "closed-row" : ""} ${isSelected ? "selected" : ""}" data-row-symbol="${escapeHtml(a.id)}" tabindex="0" role="button" aria-pressed="${isSelected}">
          ${renderTickerCell(a, tags)}
          <td class="${isClosed ? "muted-cell" : "cell-soft"}">${fmtQty(a.qty)}</td>
          <td><div class="cell-stack"><span class="cell-mid">${usd(a.close)}</span><span class="cell-secondary">${isClosed ? "—" : usd(a.avgCost)}</span></div></td>
          <td><div class="cell-stack"><span class="cell-primary ${tone(a.dayGain)}">${signedUsd(a.dayGain)}</span><span class="cell-secondary ${tone(a.dayGain)}">${a.dayPct === null ? "—" : signedPct(a.dayPct)}</span></div></td>
          <td>${isClosed ? '<span class="muted-cell">—</span>' : `<div class="cell-stack"><span class="cell-mid ${tone(a.unrealized)}">${signedUsd(a.unrealized)}</span><span class="cell-secondary ${tone(a.unrealized)}">${a.unrealizedPct === null ? "—" : signedPct(a.unrealizedPct)}</span></div>`}</td>
          <td title="${escapeHtml(totalRetTip)}">${isClosed ? '<span class="muted-cell">—</span>' : `<div class="cell-stack"><span class="cell-mid ${tone(a.totalReturn)}">${signedUsd(a.totalReturn)}</span><span class="cell-secondary ${tone(a.totalReturn)}">${a.totalReturnPct === null ? "—" : signedPct(a.totalReturnPct)}</span></div>`}</td>
          <td class="${isClosed ? "muted-cell" : (isCoreWeight ? "strong-cell" : "cell-soft")}">${isClosed ? "—" : pct(a.weight)}</td>
          <td class="${isClosed ? "muted-cell" : (isCoreWeight ? "strong-cell" : "cell-mid")}">${isClosed ? "—" : usd(a.mv)}</td>
        </tr>`;
    };

    const bodyParts = held.map(rowHtml);
    const hasAdj = closedToday.length || Math.abs(accData.lastDayDivNet) > 1e-6 || accData.lastDayCashFees.length;
    if (hasAdj) {
      bodyParts.push('<tr class="section-divider"><td colspan="8">当日清仓与现金收益对账项</td></tr>');
      closedToday.forEach((a) => bodyParts.push(rowHtml(a)));
      if (Math.abs(accData.lastDayDivNet) > 1e-6) {
        bodyParts.push(`
          <tr class="adj-row">
            <td><span class="strong-cell">当日分红净额</span><span class="adj-sub">税前 ${usd(accData.lastDayDivGross)} · 扣税 -${usd(accData.lastDayDivTax)}</span></td>
            <td class="muted-cell">—</td><td class="muted-cell">—</td>
            <td><div class="cell-stack"><span class="cell-primary ${tone(accData.lastDayDivNet)}">${signedUsd(accData.lastDayDivNet)}</span><span class="cell-secondary">—</span></div></td>
            <td class="muted-cell">—</td><td class="muted-cell">—</td><td class="muted-cell">—</td><td class="muted-cell">—</td>
          </tr>`);
      }
      accData.lastDayCashFees.forEach((f) => {
        bodyParts.push(`
          <tr class="adj-row">
            <td><span class="strong-cell">现金调整</span><span class="adj-sub">${escapeHtml(f.label)}</span></td>
            <td class="muted-cell">—</td><td class="muted-cell">—</td>
            <td><div class="cell-stack"><span class="cell-primary ${tone(f.amount)}">${signedUsd(f.amount)}</span><span class="cell-secondary">—</span></div></td>
            <td class="muted-cell">—</td><td class="muted-cell">—</td><td class="muted-cell">—</td><td class="muted-cell">—</td>
          </tr>`);
      });
    }
    $("[data-tbody]").innerHTML = bodyParts.join("");

    $("[data-tfoot]").innerHTML = `
      <tr>
        <td>合计</td><td class="muted-cell">—</td><td class="muted-cell">—</td>
        <td><div class="cell-stack"><span class="cell-primary ${tone(accData.dayPnl)}">${signedUsd(accData.dayPnl)}</span><span class="cell-secondary ${tone(accData.dayPnl)}">${accData.dayPnlPct === null ? "—" : signedPct(accData.dayPnlPct)}</span></div></td>
        <td><div class="cell-stack"><span class="cell-mid ${tone(accData.unrealized)}">${signedUsd(accData.unrealized)}</span><span class="cell-secondary ${tone(accData.unrealized)}">${accData.unrealizedPct === null ? "—" : signedPct(accData.unrealizedPct)}</span></div></td>
        <td title="全账户总盈亏（含未实现、已实现、累计税后股息及现金/汇兑项）"><div class="cell-stack"><span class="cell-mid ${tone(accData.totalReturn)}">${signedUsd(accData.totalReturn)}</span><span class="cell-secondary ${tone(accData.totalReturn)}">${accData.totalReturnPct === null ? "—" : signedPct(accData.totalReturnPct)}</span></div></td>
        <td class="strong-cell">${pct(accData.secPct)}</td>
        <td class="strong-cell">${usd(accData.secTotal)}</td>
      </tr>`;

    const holdingsPill = $("[data-holdings-summary-pill]");
    if (holdingsPill) {
      const hasBoxx = held.some((a) => a.id === "BOXX");
      if (hasBoxx) {
        const nonBoxxItems = held.filter((a) => a.id !== "BOXX");
        const nonBoxxWeight = nonBoxxItems.reduce((sum, a) => sum + (Number(a.weight) || 0), 0);
        const nonBoxxValue = nonBoxxItems.reduce((sum, a) => sum + (Number(a.value) || 0), 0);
        holdingsPill.innerHTML = `非 BOXX 占比 <strong>${pct(nonBoxxWeight)}</strong> · ${usd(nonBoxxValue)}`;
        holdingsPill.title = "除去 BOXX 之外当前所有持仓的仓位权重与市值累加";
        holdingsPill.hidden = false;
      } else {
        holdingsPill.hidden = true;
      }
    }

    // 收息标的明细独立卡片（与持仓表同为 8 列，支持独立列头排序，默认按市值升序）
    ["divGross", "divNet", "divTax", "weight", "value"].forEach((key) => {
      const th = $(`th[data-div-sort="${key}"]`);
      const arrow = $(`[data-div-arrow="${key}"]`);
      if (!th || !arrow) return;
      const active = divSortBy === key;
      th.classList.toggle("active", active);
      arrow.textContent = active ? (divSortDir === "desc" ? "↓" : "↑") : "";
    });
    const divCard = $("#dividend-card");
    const divDir = divSortDir === "desc" ? -1 : 1;
    const divHeld = [...accData.holdings]
      .filter((a) => a.showTotalDividend || (a.lastDiv && a.lastDiv.showDividend))
      .sort((a, b) => {
        const metric = (item) => {
          if (divSortBy === "divGross") return item.lastDiv?.gross ?? -1;
          if (divSortBy === "divNet") return item.lastDiv?.net ?? -1;
          if (divSortBy === "divTax") return item.totalDivTax ?? -1;
          return item.mv;
        };
        const va = metric(a), vb = metric(b);
        if (va === vb || Math.abs(va - vb) < 1e-6) return a.id.localeCompare(b.id);
        return (va - vb) * divDir;
      });
    if (divCard) {
      if (!divHeld.length) {
        divCard.hidden = true;
      } else {
        divCard.hidden = false;
        const ibkrRefundRatios = { GPIX: 0.85, GPIQ: 0.85, SPYI: 0.95, QQQI: 0.95 };
        const ibkrMap = Object.fromEntries((PORTFOLIO_DATA.accounts.ibkr?.holdings || []).map((h) => [h.id, h]));
        let divGrossSum = 0, divNetSum = 0, totalDivGrossSum = 0, totalDivTaxSum = 0, totalDivNetSum = 0;
        let monthlyGrossWeighted = 0, monthlyNetWeighted = 0, grossCovered = 0, netCovered = 0;
        let divMvSum = 0, divWeightSum = 0, refundSum = 0;

        const divRowsHtml = divHeld.map((a) => {
          const isSelected = symbol === a.id;
          const tags = [];
          if (a.boughtToday) tags.push('<span class="tag tag-buy">买</span>');
          if (a.soldToday) tags.push('<span class="tag tag-sell">卖</span>');
          if (a.divToday) tags.push('<span class="tag tag-div">派息</span>');
          const act = a.lastDiv || {};
          const effNetYield = act.monthlyNetYield ?? act.estimatedMonthlyNetYield ?? null;
          const isEstNet = Boolean(act.monthlyNetYield == null && act.estimatedMonthlyNetYield != null);
          const ratio = account === "schwab" ? 0 : (ibkrRefundRatios[a.id] || 0);
          const ibHolding = account === "ibkr" ? a : ibkrMap[a.id];
          const estRefund = ratio && ibHolding ? (ibHolding.totalDivTax ?? 0) * ratio : 0;

          divMvSum += a.mv;
          divWeightSum += a.weight ?? 0;
          divGrossSum += act.gross ?? 0;
          divNetSum += act.net ?? 0;
          if (act.monthlyGrossYield != null) {
            monthlyGrossWeighted += a.mv * act.monthlyGrossYield;
            grossCovered += a.mv;
          }
          if (effNetYield != null) {
            monthlyNetWeighted += a.mv * effNetYield;
            netCovered += a.mv;
          }
          totalDivGrossSum += a.totalDivGross ?? 0;
          totalDivTaxSum += a.totalDivTax ?? 0;
          totalDivNetSum += a.totalDivNet ?? 0;
          refundSum += estRefund;

          const cumDivText = (a.totalDivGross > 0 || a.totalDivNet > 0)
            ? `累计股息：税前 ${usd(a.totalDivGross)} / 税后 ${usd(a.totalDivNet)}（扣税 ${usd(a.totalDivTax)}）`
            : "累计股息：尚无实际到账";
          const divTip = [
            cumDivText,
            ...(act.date ? [`最近发放 ${act.date}`, `已匹配扣税 ${usd(act.tax)}`, act.entitledQty == null ? "尚未核实权益股数" : `权益 ${fmtQty(act.entitledQty)} 股`] : []),
            ...(act.sampleCount ? [`自 ${act.yieldCoverageStart} 起取 ${act.monthCount} 个月，含 ${act.sampleCount} 笔派息`, "月均每股派息 ÷ 当前收盘价"] : []),
            ...(isEstNet ? ["尚无实际入账，税后月率默认按 10% 预扣税估算"] : []),
          ].join("\n");
          const isCoreWeight = a.weight != null && a.weight > 5;
          const grossCell = `<div class="cell-stack"><span class="${act.gross != null ? "cell-mid" : "muted-cell"}">${act.gross != null ? usd(act.gross) : "—"}</span><span class="cell-secondary">${pct(act.monthlyGrossYield, 2)}</span></div>`;
          const netCell = `<div class="cell-stack"><span class="${act.net != null ? "cell-primary" : "muted-cell"}">${act.net != null ? usd(act.net) : "—"}</span><span class="cell-secondary">${pct(effNetYield, 2)}</span></div>`;
          const taxCell = a.totalDivTax > 0
            ? `<div class="cell-stack"><span class="cell-mid">${usd(a.totalDivTax)}</span>${estRefund > 0.005 ? `<span class="cell-secondary">待退 +${usd(estRefund)}</span>` : ""}</div>`
            : '<span class="muted-cell">—</span>';
          const taxTip = [
            cumDivText,
            a.totalDivTax > 0
              ? `累计预扣税 ${usd(a.totalDivTax)}${estRefund > 0.005 ? ` · 盈透预计次年退税 ${usd(estRefund)}（${Math.round(ratio * 100)}%）` : ""}`
              : "尚无预扣税记录",
          ].join("\n");

          return `
            <tr class="clickable ${isSelected ? "selected" : ""}" data-row-symbol="${escapeHtml(a.id)}" title="${escapeHtml(cumDivText)}" tabindex="0" role="button" aria-pressed="${isSelected}">
              ${renderTickerCell(a, tags)}
              <td class="cell-soft">${fmtQty(a.qty)}</td>
              <td><div class="cell-stack"><span class="cell-mid">${usd(a.close)}</span><span class="cell-secondary">${usd(a.avgCost)}</span></div></td>
              <td title="${escapeHtml(divTip)}">${grossCell}</td>
              <td title="${escapeHtml(divTip)}">${netCell}</td>
              <td title="${escapeHtml(taxTip)}">${taxCell}</td>
              <td class="${isCoreWeight ? "strong-cell" : "cell-soft"}">${pct(a.weight)}</td>
              <td class="${isCoreWeight ? "strong-cell" : "cell-mid"}">${usd(a.mv)}</td>
            </tr>`;
        }).join("");

        $("[data-div-tbody]").innerHTML = divRowsHtml;
        const grossAvg = grossCovered ? monthlyGrossWeighted / grossCovered : null;
        const netAvg = netCovered ? monthlyNetWeighted / netCovered : null;
        $("[data-div-summary-pill]").textContent = `${divHeld.length} 只收息标的 · 权重 ${pct(divWeightSum)}`;
        const footCumTip = `累计股息合计：税前 ${usd(totalDivGrossSum)} / 税后 ${usd(totalDivNetSum)}（扣税 ${usd(totalDivTaxSum)}）`;
        $("[data-div-tfoot]").innerHTML = `
          <tr title="${escapeHtml(footCumTip)}">
            <td>收息合计</td><td class="muted-cell">—</td><td class="muted-cell">—</td>
            <td><div class="cell-stack"><span class="cell-mid">${usd(divGrossSum)}</span><span class="cell-secondary">${pct(grossAvg, 2)}</span></div></td>
            <td><div class="cell-stack"><span class="cell-primary">${usd(divNetSum)}</span><span class="cell-secondary">${pct(netAvg, 2)}</span></div></td>
            <td><div class="cell-stack"><span class="cell-mid">${usd(totalDivTaxSum)}</span>${refundSum > 0.005 ? `<span class="cell-secondary">待退 +${usd(refundSum)}</span>` : ""}</div></td>
            <td class="strong-cell">${pct(divWeightSum)}</td>
            <td class="strong-cell">${usd(divMvSum)}</td>
          </tr>`;
      }
    }

    renderCnhFlowSection();
    if (updateChart) renderChart();
  }

  function renderCnhFlowSection() {
    const allAcc = PORTFOLIO_DATA.accounts.all;
    const schwabAcc = PORTFOLIO_DATA.accounts.schwab;
    const ibkrAcc = PORTFOLIO_DATA.accounts.ibkr;
    const cs = allAcc && allAcc.cnhSummary;
    const card = $("#cnh-flow-card");
    if (!card || !cs || !cs.investedCnh) {
      if (card) card.hidden = true;
      return;
    }
    card.hidden = false;
    const pal = getPalette();
    const fxPill = $("[data-cnh-fx-pill]");
    if (fxPill) {
      const fxSrc = PORTFOLIO_DATA.fxSource || "账本参考汇率";
      fxPill.textContent = `1 USD = ${cs.usdToCnh ? cs.usdToCnh.toFixed(4) : "—"} CNH · ${fxSrc}`;
    }

    const totalUsd = Math.max(0.01, allAcc.totalValue || 0);
    const schwabRatio = Math.max(0, Math.min(1, (schwabAcc.totalValue || 0) / totalUsd));
    const ibkrRatio = Math.max(0, 1 - schwabRatio);
    const cnhIn = Math.max(0, cs.netDepositCnh || 0);
    const hkdEq = Math.max(0, cs.hkdToCnhEquiv || 0);
    const totalIn = Math.max(0.01, cnhIn + hkdEq);
    const totalH = 116;
    const cnhH = Math.max(18, Math.round((cnhIn / totalIn) * totalH));
    const hkdH = hkdEq > 0 ? Math.max(12, totalH - cnhH) : 0;
    const schwabH = Math.max(14, Math.round(schwabRatio * totalH));
    const ibkrH = Math.max(14, totalH - schwabH);
    const ribbon = (x1, y1a, y1b, x2, y2a, y2b, fill, op = 0.25) => {
      const mx = (x1 + x2) / 2;
      return `<path d="M ${x1} ${y1a} C ${mx} ${y1a}, ${mx} ${y2a}, ${x2} ${y2a} L ${x2} ${y2b} C ${mx} ${y2b}, ${mx} ${y1b}, ${x1} ${y1b} Z" fill="${fill}" fill-opacity="${op}"/>`;
    };
    const yTop = 34;
    const hkdY = yTop + cnhH + 8;
    const ibkrY = yTop + schwabH + 10;
    const exCount = (cs.fxExchanges || []).length;
    const avgExTxt = cs.avgExchangeUsdToCnh ? `${exCount}笔换汇 · 均${cs.avgExchangeUsdToCnh.toFixed(2)}` : `${exCount}笔换汇`;

    const hsbcIcon = (x, y, sz = 18) => `
      <svg x="${x}" y="${y}" width="${sz}" height="${sz}" viewBox="0 0 64 64">
        <rect x="1" y="1" width="62" height="62" rx="14" fill="#ffffff" stroke="${pal.border}" stroke-width="2"/>
        <polygon points="8,32 20,20 20,44" fill="#db0011"/>
        <polygon points="56,32 44,20 44,44" fill="#db0011"/>
        <polygon points="20,20 44,20 32,32" fill="#db0011"/>
        <polygon points="20,44 44,44 32,32" fill="#db0011"/>
      </svg>`;
    const ibkrIcon = (x, y, sz = 18) => `
      <svg x="${x}" y="${y}" width="${sz}" height="${sz}" viewBox="0 0 64 64">
        <defs><clipPath id="ibkrClip_${x}_${y}"><rect x="0" y="0" width="64" height="64" rx="14"/></clipPath></defs>
        <g clip-path="url(#ibkrClip_${x}_${y})">
          <rect x="0" y="0" width="64" height="64" fill="#000000"/>
          <polygon points="0,0 24,0 12,32 0,32" fill="#e11d2a"/>
          <polygon points="0,32 12,32 34,64 0,64" fill="#a80d18"/>
          <circle cx="38" cy="32" r="12.5" fill="#e11d2a"/>
        </g>
      </svg>`;
    const schwabIcon = (x, y, sz = 18) => `
      <svg x="${x}" y="${y}" width="${sz}" height="${sz}" viewBox="0 0 64 64">
        <rect x="0" y="0" width="64" height="64" rx="14" fill="#00a0df"/>
        <text x="32" y="29" text-anchor="middle" fill="#ffffff" font-size="18.5" font-weight="700" font-family="Georgia, 'Times New Roman', serif" letter-spacing="0.4">SCH</text>
        <text x="32" y="48" text-anchor="middle" fill="#ffffff" font-size="18.5" font-weight="700" font-family="Georgia, 'Times New Roman', serif" letter-spacing="0.4">WAB</text>
      </svg>`;
    const cnhIcon = (x, y, sz = 18) => `
      <svg x="${x}" y="${y}" width="${sz}" height="${sz}" viewBox="0 0 64 64">
        <rect x="0" y="0" width="64" height="64" rx="32" fill="${pal.sankeyResult}"/>
        <text x="32" y="44" text-anchor="middle" fill="#ffffff" font-size="36" font-weight="700" font-family="-apple-system, BlinkMacSystemFont, 'SF Pro Display', 'PingFang SC', sans-serif">¥</text>
      </svg>`;
    const appleFont = "-apple-system, BlinkMacSystemFont, 'SF Pro Text', 'PingFang SC', 'Helvetica Neue', sans-serif";
    const strongTxt = pal.textStrong || pal.text;

    $("#cnh-sankey-svg").innerHTML = `
      <defs>
        <linearGradient id="gCnhIbkr" x1="0" y1="0" x2="1" y2="0">
          <stop offset="0%" stop-color="${pal.sankeyCnh}" stop-opacity="0.85"/>
          <stop offset="50%" stop-color="${pal.sankeyCnh}" stop-opacity="0.45"/>
          <stop offset="100%" stop-color="${pal.sankeyIbkr}" stop-opacity="0.85"/>
        </linearGradient>
        <linearGradient id="gHkdIbkr" x1="0" y1="0" x2="1" y2="0">
          <stop offset="0%" stop-color="${pal.sankeyHkd}" stop-opacity="0.85"/>
          <stop offset="100%" stop-color="${pal.sankeyIbkr}" stop-opacity="0.85"/>
        </linearGradient>
        <linearGradient id="gIbkrSchwab" x1="0" y1="0" x2="1" y2="0">
          <stop offset="0%" stop-color="${pal.sankeyIbkr}" stop-opacity="0.85"/>
          <stop offset="50%" stop-color="${pal.sankeySchwab}" stop-opacity="0.50"/>
          <stop offset="100%" stop-color="${pal.sankeySchwab}" stop-opacity="0.85"/>
        </linearGradient>
        <linearGradient id="gIbkrHold" x1="0" y1="0" x2="1" y2="0">
          <stop offset="0%" stop-color="${pal.sankeyIbkr}" stop-opacity="0.80"/>
          <stop offset="100%" stop-color="${pal.sankeyIbkr}" stop-opacity="0.80"/>
        </linearGradient>
        <linearGradient id="gSchwabRes" x1="0" y1="0" x2="1" y2="0">
          <stop offset="0%" stop-color="${pal.sankeySchwab}" stop-opacity="0.85"/>
          <stop offset="50%" stop-color="${pal.sankeyResult}" stop-opacity="0.48"/>
          <stop offset="100%" stop-color="${pal.sankeyResult}" stop-opacity="0.85"/>
        </linearGradient>
        <linearGradient id="gIbkrRes" x1="0" y1="0" x2="1" y2="0">
          <stop offset="0%" stop-color="${pal.sankeyIbkr}" stop-opacity="0.85"/>
          <stop offset="50%" stop-color="${pal.sankeyResult}" stop-opacity="0.50"/>
          <stop offset="100%" stop-color="${pal.sankeyResult}" stop-opacity="0.85"/>
        </linearGradient>
      </defs>
      ${hsbcIcon(76, 0, 18)}
      <text x="99" y="13" fill="${pal.muted}" font-size="11" font-weight="500" font-family="${appleFont}">汇丰投入</text>
      ${ibkrIcon(232, 0, 18)}
      <text x="255" y="13" fill="${pal.muted}" font-size="11" font-weight="500" font-family="${appleFont}">盈透换汇</text>
      ${schwabIcon(382, 0, 18)}
      ${ibkrIcon(402, 0, 18)}
      <text x="425" y="13" fill="${pal.muted}" font-size="11" font-weight="500" font-family="${appleFont}">分券商 (USD)</text>
      ${cnhIcon(558, 0, 18)}
      <text x="581" y="13" fill="${pal.muted}" font-size="11" font-weight="500" font-family="${appleFont}">人民币汇算</text>

      ${ribbon(88, yTop, yTop + cnhH, 238, yTop + 4, yTop + 4 + cnhH, "url(#gCnhIbkr)", 0.22)}
      ${hkdH ? ribbon(88, hkdY, hkdY + hkdH, 238, yTop + 4 + cnhH, yTop + 4 + totalH, "url(#gHkdIbkr)", 0.24) : ""}
      ${ribbon(244, yTop + 4, yTop + 4 + schwabH, 398, yTop, yTop + schwabH, "url(#gIbkrSchwab)", 0.22)}
      ${ribbon(244, yTop + 4 + schwabH, yTop + 4 + totalH, 398, ibkrY, ibkrY + ibkrH, "url(#gIbkrHold)", 0.22)}
      ${ribbon(404, yTop, yTop + schwabH, 564, yTop + 4, yTop + 4 + schwabH, "url(#gSchwabRes)", 0.20)}
      ${ribbon(404, ibkrY, ibkrY + ibkrH, 564, yTop + 4 + schwabH, yTop + 4 + totalH, "url(#gIbkrRes)", 0.22)}

      <rect x="82" y="${yTop}" width="6" height="${cnhH}" rx="3" fill="${pal.sankeyCnh}"/>
      <text x="72" y="${yTop + cnhH / 2 - 4}" text-anchor="end" fill="${strongTxt}" font-size="12" font-weight="600" font-family="${appleFont}">¥${Math.round(cnhIn).toLocaleString("en-US")}</text>
      <text x="72" y="${yTop + cnhH / 2 + 11}" text-anchor="end" fill="${pal.muted}" font-size="10" font-family="${appleFont}">CNH 净入金</text>

      ${hkdH ? `<rect x="82" y="${hkdY}" width="6" height="${hkdH}" rx="3" fill="${pal.sankeyHkd}"/>
        <text x="72" y="${hkdY + hkdH / 2 - 1}" text-anchor="end" fill="${strongTxt}" font-size="11" font-weight="600" font-family="${appleFont}">HK$${Math.round(cs.netDepositHkd).toLocaleString("en-US")}</text>
        <text x="72" y="${hkdY + hkdH / 2 + 11}" text-anchor="end" fill="${pal.muted}" font-size="9.5" font-family="${appleFont}">≈ ¥${Math.round(hkdEq).toLocaleString("en-US")}</text>` : ""}

      <rect x="238" y="${yTop + 4}" width="6" height="${totalH}" rx="3" fill="${pal.sankeyIbkr}"/>
      <text x="241" y="${yTop + totalH + 22}" text-anchor="middle" fill="${pal.muted}" font-size="10" font-family="${appleFont}">${escapeHtml(avgExTxt)}</text>
      <text x="321" y="${yTop + schwabH / 2 + 4}" text-anchor="middle" fill="${pal.muted}" font-size="10" font-family="${appleFont}">转仓 ⇄</text>

      <rect x="398" y="${yTop}" width="6" height="${schwabH}" rx="3" fill="${pal.sankeySchwab}"/>
      ${schwabIcon(412, yTop + schwabH / 2 - 16, 18)}
      <text x="436" y="${yTop + schwabH / 2 - 2}" fill="${strongTxt}" font-size="12" font-weight="600" font-family="${appleFont}">$${Math.round(schwabAcc.totalValue).toLocaleString("en-US")}</text>
      <text x="412" y="${yTop + schwabH / 2 + 14}" fill="${pal.muted}" font-size="10" font-family="${appleFont}">嘉信 ${(schwabRatio * 100).toFixed(1)}%</text>

      <rect x="398" y="${ibkrY}" width="6" height="${ibkrH}" rx="3" fill="${pal.sankeyIbkr}"/>
      ${ibkrIcon(412, ibkrY + ibkrH / 2 - 14, 18)}
      <text x="436" y="${ibkrY + ibkrH / 2}" fill="${strongTxt}" font-size="11.5" font-weight="600" font-family="${appleFont}">$${Math.round(ibkrAcc.totalValue).toLocaleString("en-US")}</text>
      <text x="412" y="${ibkrY + ibkrH / 2 + 14}" fill="${pal.muted}" font-size="10" font-family="${appleFont}">盈透 ${(ibkrRatio * 100).toFixed(1)}%</text>

      <rect x="564" y="${yTop + 4}" width="6" height="${totalH}" rx="3" fill="${pal.sankeyResult}"/>
      <text x="579" y="${yTop + totalH / 2}" fill="${strongTxt}" font-size="13" font-weight="600" font-family="${appleFont}">¥${Math.round(cs.totalValueCnh).toLocaleString("en-US")}</text>
      <text x="579" y="${yTop + totalH / 2 + 15}" fill="${pal.muted}" font-size="10" font-family="${appleFont}">× ${cs.usdToCnh ? cs.usdToCnh.toFixed(4) : "—"}</text>
    `;

    const avgLabel = cs.avgExchangeUsdToCnh ? `均价 ${cs.avgExchangeUsdToCnh.toFixed(2)} → ${cs.usdToCnh ? cs.usdToCnh.toFixed(2) : "—"}` : "汇率变动";
    $("[data-cnh-decomp]").innerHTML = `
      <div>
        <div class="decomp-head">
          <span>人民币总盈亏</span>
          <span class="decomp-head-meta">${cny(cs.investedCnh)} → ${cny(cs.totalValueCnh)}</span>
        </div>
        <div class="decomp-main">
          <strong class="decomp-val ${tone(cs.cnhReturn)}">${signedCny(cs.cnhReturn)}</strong>
          <span class="kpi-badge ${tone(cs.cnhReturn)}">${signedPct(cs.cnhReturnPct)}</span>
        </div>
      </div>
      <div class="apple-decomp-list">
        <div class="apple-decomp-row">
          <span class="apple-decomp-label">股票 / 投资收益<span class="apple-decomp-sub">(美元收益折算)</span></span>
          <span class="apple-decomp-val ${tone(cs.cnhStockReturn)}">${signedCny(cs.cnhStockReturn)} (${signedPct(cs.cnhStockReturnPct)})</span>
        </div>
        <div class="apple-decomp-row">
          <span class="apple-decomp-label">汇率影响<span class="apple-decomp-sub">(${escapeHtml(avgLabel)})</span></span>
          <span class="apple-decomp-val ${tone(cs.cnhFxImpact)}">${signedCny(cs.cnhFxImpact)} (${signedPct(cs.cnhFxImpactPct)})</span>
        </div>
      </div>
      <div class="decomp-foot">
        <span>收益率拆解</span>
        <span>${signedPct(cs.cnhStockReturnPct)} + (${signedPct(cs.cnhFxImpactPct)}) = <strong class="${tone(cs.cnhReturn)}">${signedPct(cs.cnhReturnPct)}</strong></span>
      </div>
    `;

    const exList = cs.fxExchanges || [];
    const fxDetails = $("[data-fx-details]");
    if (fxDetails) {
      fxDetails.hidden = exList.length === 0;
      $("[data-fx-summary]").textContent = `历次盈透汇兑明细（共 ${exCount} 笔换汇${cs.avgExchangeUsdToCnh ? ` · 加权均价 1 USD = ${cs.avgExchangeUsdToCnh.toFixed(4)} CNH` : ""}）`;
      $("[data-fx-tbody]").innerHTML = exList.map((ex) => `
        <tr>
          <td>${escapeHtml(ex.date)}</td>
          <td>盈透换汇 (${escapeHtml(ex.fromCcy)}→USD)</td>
          <td>${fmtCcy(ex.fromCcy, ex.fromAmount)}</td>
          <td>${usd(ex.toUsd)}</td>
          <td>${ex.fxRatePerUsd ? `1 USD = ${ex.fxRatePerUsd.toFixed(4)} ${escapeHtml(ex.fromCcy)}` : "—"}</td>
          <td>${cny(ex.cnhEquiv)}</td>
        </tr>`).join("");
    }
  }

  const selectSymbol = (nextSym) => {
    const turningOn = symbol !== nextSym;
    symbol = turningOn ? nextSym : "";
    render();
    if (turningOn) {
      const chartRect = $("#chart-card").getBoundingClientRect();
      if (chartRect.top < 54 || chartRect.bottom < 160) {
        $("#chart-card").scrollIntoView({ behavior: "smooth", block: "start" });
      }
    }
  };

  let activePopoverKey = null;
  let activePopoverBtn = null;
  let popoverHideTimer = null;

  function latestNonNull(arr) {
    if (!Array.isArray(arr)) return null;
    for (let i = arr.length - 1; i >= 0; i -= 1) {
      if (arr[i] !== null && arr[i] !== undefined) return arr[i];
    }
    return null;
  }

  function buildTotalReturnPopoverHtml(accData) {
    const twrLast = latestNonNull(accData.series && accData.series.twr);
    const hasDivDetail = accData.totalDivGross != null && accData.totalDivTax != null;
    const divSub = hasDivDetail ? `税前 ${usd(accData.totalDivGross)} − 扣税 ${usd(accData.totalDivTax)}` : "";
    const hasFx = Math.abs(accData.fxPnl || 0) > 1e-6;
    const extraRows = [];
    if (hasFx) {
      extraRows.push(
        `<div class="kpi-pop-row"><span class="kpi-pop-k"><span>外币汇兑损益</span><span class="kpi-pop-k-sub">出入金锁定当日汇率，外币留存随汇率重估</span></span><span class="kpi-pop-v ${tone(accData.fxPnl)}">${signedUsd(accData.fxPnl)}</span></div>`,
      );
    }
    if (Math.abs(accData.otherCashPnl || 0) > 1e-6) {
      extraRows.push(
        `<div class="kpi-pop-row"><span class="kpi-pop-k">费用与返佣</span><span class="kpi-pop-v ${tone(accData.otherCashPnl)}">${signedUsd(accData.otherCashPnl)}</span></div>`,
      );
    }
    if (Math.abs(accData.transferBasisAdjustment || 0) > 1e-6) {
      extraRows.push(
        `<div class="kpi-pop-row"><span class="kpi-pop-k">转仓成本调整</span><span class="kpi-pop-v ${tone(accData.transferBasisAdjustment)}">${signedUsd(accData.transferBasisAdjustment)}</span></div>`,
      );
    }
    const pctText = accData.totalReturnPct === null ? "—" : signedPct(accData.totalReturnPct);
    return `
      <div class="kpi-pop-header">
        <div class="kpi-pop-heading">
          <span class="kpi-pop-title">总收益拆解</span>
          <span class="kpi-pop-caption">组合价值 ${usd(accData.totalValue)} − 历史净投入 ${usd(accData.netFlows)}</span>
        </div>
        <span class="kpi-pop-pill">净值口径</span>
      </div>
      <div class="kpi-pop-hero">
        <span class="kpi-pop-hero-val ${tone(accData.totalReturn)}">${signedUsd(accData.totalReturn)}</span>
        <span class="kpi-pop-hero-pct ${tone(accData.totalReturn)}">${pctText}</span>
      </div>
      <div class="kpi-pop-group">
        <div class="kpi-pop-row"><span class="kpi-pop-k">未实现收益</span><span class="kpi-pop-v ${tone(accData.unrealized)}">${signedUsd(accData.unrealized)}</span></div>
        <div class="kpi-pop-row"><span class="kpi-pop-k">已实现收益</span><span class="kpi-pop-v ${tone(accData.realizedGain)}">${signedUsd(accData.realizedGain)}</span></div>
        <div class="kpi-pop-row"><span class="kpi-pop-k"><span>总股息（税后）</span>${divSub ? `<span class="kpi-pop-k-sub">${divSub}</span>` : ""}</span><span class="kpi-pop-v ${tone(accData.totalDivNet)}">${signedUsd(accData.totalDivNet)}</span></div>
        ${extraRows.join("")}
      </div>
      <div class="kpi-pop-group">
        <div class="kpi-pop-row"><span class="kpi-pop-k"><span>简单累计收益率</span><span class="kpi-pop-k-sub">${signedUsd(accData.totalReturn)} ÷ ${usd(accData.netFlows)}</span></span><span class="kpi-pop-v ${tone(accData.totalReturn)}">${pctText}</span></div>
        ${twrLast !== null ? `<div class="kpi-pop-row"><span class="kpi-pop-k"><span>时间加权收益率 (TWR)</span><span class="kpi-pop-k-sub">剔除资金进出时点影响</span></span><span class="kpi-pop-v ${tone(twrLast)}">${signedPct(twrLast)}</span></div>` : ""}
      </div>
      ${hasFx ? `<div class="kpi-pop-footnote">汇率说明：每次外币出入金固定按当日汇率折算本金，换汇按实际成交金额记账，因此外币升贬值计入总收益（Wealthfolio 会按其汇率表重算本金基准）。</div>` : ""}`;
  }

  function buildLastDayPopoverHtml(accData) {
    const dayVal = accData.daySecurityPnl !== undefined ? accData.daySecurityPnl : accData.dayPnl;
    const dayPctVal = accData.daySecurityPnlPct !== undefined ? accData.daySecurityPnlPct : accData.dayPnlPct;
    if (dayVal === null || dayVal === undefined) {
      return `
        <div class="kpi-pop-header">
          <div class="kpi-pop-heading">
            <span class="kpi-pop-title">最后一个交易日</span>
            <span class="kpi-pop-caption">需要上一交易日的完整收盘估值</span>
          </div>
          <span class="kpi-pop-pill">IBKR 口径</span>
        </div>`;
    }
    const holdPnl = accData.dayHoldingPnl ?? dayVal;
    const closedPnl = accData.dayClosedPnl ?? 0;
    const closedSyms = (accData.closedToday || []).map((c) => escapeHtml(c.id)).join("、");
    const priorVal = accData.priorTotalValue;
    const pctText = dayPctVal === null ? "—" : signedPct(dayPctVal);
    const extraNotes = [];
    if (Math.abs(accData.lastDayDivNet || 0) > 1e-6) {
      extraNotes.push(`当日到账税后股息 ${signedUsd(accData.lastDayDivNet)}`);
    }
    const cashOther = accData.dayPnl != null ? Math.round((accData.dayPnl - dayVal - (accData.lastDayDivNet || 0)) * 100) / 100 : 0;
    if (Math.abs(cashOther) > 1e-6) {
      extraNotes.push(`外币汇兑/现金费用 ${signedUsd(cashOther)}`);
    }
    return `
      <div class="kpi-pop-header">
        <div class="kpi-pop-heading">
          <span class="kpi-pop-title">最后一个交易日</span>
          <span class="kpi-pop-caption">现持仓当日涨跌 + 当日平仓价差</span>
        </div>
        <span class="kpi-pop-pill">IBKR Daily P&amp;L</span>
      </div>
      <div class="kpi-pop-hero">
        <span class="kpi-pop-hero-val ${tone(dayVal)}">${signedUsd(dayVal)}</span>
        <span class="kpi-pop-hero-pct ${tone(dayVal)}">${pctText}</span>
      </div>
      <div class="kpi-pop-group">
        <div class="kpi-pop-row"><span class="kpi-pop-k">现持仓当日涨跌（${(accData.holdings || []).length} 只）</span><span class="kpi-pop-v ${tone(holdPnl)}">${signedUsd(holdPnl)}</span></div>
        ${Math.abs(closedPnl) > 1e-6 || closedSyms ? `<div class="kpi-pop-row"><span class="kpi-pop-k">当日平仓价差${closedSyms ? `（${closedSyms}）` : ""}</span><span class="kpi-pop-v ${tone(closedPnl)}">${signedUsd(closedPnl)}</span></div>` : ""}
        <div class="kpi-pop-row kpi-pop-row-total"><span class="kpi-pop-k">证券日盈亏合计</span><span class="kpi-pop-v ${tone(dayVal)}">${signedUsd(dayVal)}</span></div>
      </div>
      <div class="kpi-pop-group">
        <div class="kpi-pop-row"><span class="kpi-pop-k"><span>日盈亏比例</span><span class="kpi-pop-k-sub">${signedUsd(dayVal)} ÷ 前日总价值 ${priorVal != null ? usd(priorVal) : "—"}</span></span><span class="kpi-pop-v ${tone(dayVal)}">${pctText}</span></div>
      </div>
      ${extraNotes.length ? `<div class="kpi-pop-footnote">未计入项：${extraNotes.join("、")}（全组合净值日变动 ${signedUsd(accData.dayPnl)}）。</div>` : ""}`;
  }

  function positionKpiPopover(btn) {
    const pop = $("[data-kpi-popover]");
    if (!pop || !btn) return;
    const rect = btn.getBoundingClientRect();
    const pad = 12;
    const popW = pop.offsetWidth || 336;
    const popH = pop.offsetHeight || 240;
    const btnCenterX = rect.left + rect.width / 2;
    let left = btnCenterX - popW / 2;
    if (left + popW > window.innerWidth - pad) left = window.innerWidth - popW - pad;
    if (left < pad) left = pad;
    let placement = "bottom";
    let top = rect.bottom + 10;
    if (top + popH > window.innerHeight - pad && rect.top - popH - 10 >= pad) {
      top = rect.top - popH - 10;
      placement = "top";
    }
    const arrowX = Math.max(18, Math.min(popW - 18, btnCenterX - left));
    pop.dataset.placement = placement;
    pop.style.setProperty("--arrow-x", `${Math.round(arrowX)}px`);
    pop.style.left = `${Math.round(left)}px`;
    pop.style.top = `${Math.round(top)}px`;
  }

  function refreshKpiPopover() {
    const pop = $("[data-kpi-popover]");
    if (!pop || !activePopoverKey || !activePopoverBtn) return;
    const accData = PORTFOLIO_DATA.accounts[account];
    pop.innerHTML = activePopoverKey === "totalReturn"
      ? buildTotalReturnPopoverHtml(accData)
      : buildLastDayPopoverHtml(accData);
    pop.hidden = false;
    positionKpiPopover(activePopoverBtn);
    requestAnimationFrame(() => pop.classList.add("is-open"));
  }

  function openKpiPopover(key, btn) {
    clearTimeout(popoverHideTimer);
    if (activePopoverBtn && activePopoverBtn !== btn) activePopoverBtn.classList.remove("active");
    activePopoverKey = key;
    activePopoverBtn = btn;
    btn.classList.add("active");
    refreshKpiPopover();
  }

  function closeKpiPopover() {
    clearTimeout(popoverHideTimer);
    const pop = $("[data-kpi-popover]");
    if (pop) {
      pop.classList.remove("is-open");
      pop.hidden = true;
    }
    if (activePopoverBtn) activePopoverBtn.classList.remove("active");
    activePopoverKey = null;
    activePopoverBtn = null;
  }

  function scheduleCloseKpiPopover() {
    clearTimeout(popoverHideTimer);
    popoverHideTimer = setTimeout(closeKpiPopover, 140);
  }

  document.querySelectorAll("[data-kpi-info]").forEach((btn) => {
    btn.addEventListener("mouseenter", () => openKpiPopover(btn.dataset.kpiInfo, btn));
    btn.addEventListener("mouseleave", scheduleCloseKpiPopover);
    btn.addEventListener("focus", () => openKpiPopover(btn.dataset.kpiInfo, btn));
    btn.addEventListener("blur", scheduleCloseKpiPopover);
  });
  const kpiPopoverEl = $("[data-kpi-popover]");
  if (kpiPopoverEl) {
    kpiPopoverEl.addEventListener("mouseenter", () => clearTimeout(popoverHideTimer));
    kpiPopoverEl.addEventListener("mouseleave", scheduleCloseKpiPopover);
  }
  window.addEventListener("resize", () => { if (activePopoverKey) positionKpiPopover(activePopoverBtn); });
  window.addEventListener("scroll", () => { if (activePopoverKey) positionKpiPopover(activePopoverBtn); }, { passive: true });

  document.addEventListener("click", (e) => {
    const infoBtn = e.target.closest("[data-kpi-info]");
    if (infoBtn) {
      e.stopPropagation();
      if (activePopoverBtn === infoBtn) closeKpiPopover();
      else openKpiPopover(infoBtn.dataset.kpiInfo, infoBtn);
      return;
    }
    if (activePopoverKey && !e.target.closest("[data-kpi-popover]")) {
      closeKpiPopover();
    }
    const themeBtn = e.target.closest("#theme-btn");
    if (themeBtn) {
      const next = html.dataset.theme === "dark" ? "light" : "dark";
      html.dataset.theme = next;
      themeBtn.textContent = next === "dark" ? "切换浅色" : "切换深色";
      try { localStorage.setItem("relife_portfolio_theme", next); } catch {}
      renderCnhFlowSection();
      renderChart();
      return;
    }
    const benchBtn = e.target.closest("[data-bench-toggle]");
    if (benchBtn) {
      const sym = benchBtn.dataset.benchToggle;
      showBenchmarks[sym] = !showBenchmarks[sym];
      renderChart();
      return;
    }
    const accBtn = e.target.closest("[data-account]");
    if (accBtn) {
      account = accBtn.dataset.account;
      document.querySelectorAll("[data-account]").forEach((b) => b.setAttribute("aria-pressed", String(b === accBtn)));
      const accData = PORTFOLIO_DATA.accounts[account];
      if (symbol && !accData.holdings.some((a) => a.id === symbol) && !accData.closedToday.some((a) => a.id === symbol)) symbol = "";
      render();
      return;
    }
    const modeBtn = e.target.closest("[data-chart-mode]");
    if (modeBtn) {
      chartMode = modeBtn.dataset.chartMode;
      document.querySelectorAll("[data-chart-mode]").forEach((b) => b.setAttribute("aria-pressed", String(b === modeBtn)));
      renderChart();
      return;
    }
    if (e.target.closest("[data-left-axis-toggle]")) {
      const savedRange = tvChart ? tvChart.timeScale().getVisibleLogicalRange() : null;
      klineLeftAxisOpen = !klineLeftAxisOpen;
      renderChart(savedRange);
      return;
    }
    if (e.target.closest("[data-left-axis-ref]")) {
      const savedRange = tvChart ? tvChart.timeScale().getVisibleLogicalRange() : null;
      klineLeftAxisRef = klineLeftAxisRef === "close" ? "cost" : "close";
      renderChart(savedRange);
      return;
    }
    if (e.target.closest("[data-kline-fullscreen]")) {
      setKlineFullscreen(!klineFullscreen);
      return;
    }
    const klineBtn = e.target.closest("[data-kline-period]");
    if (klineBtn) {
      klinePeriod = klineBtn.dataset.klinePeriod;
      document.querySelectorAll("[data-kline-period]").forEach((b) => b.setAttribute("aria-pressed", String(b === klineBtn)));
      renderChart();
      return;
    }
    const rangeBtn = e.target.closest("[data-range]");
    if (rangeBtn) {
      rangeKey = rangeBtn.dataset.range;
      document.querySelectorAll("[data-range]").forEach((b) => b.setAttribute("aria-pressed", String(b === rangeBtn)));
      renderChart();
      return;
    }
    const sortTh = e.target.closest("th[data-sort]");
    if (sortTh) {
      const key = sortTh.dataset.sort;
      if (sortBy === key) sortDir = sortDir === "desc" ? "asc" : "desc";
      else { sortBy = key; sortDir = "desc"; }
      render(false);
      return;
    }
    const divSortTh = e.target.closest("th[data-div-sort]");
    if (divSortTh) {
      const key = divSortTh.dataset.divSort;
      if (divSortBy === key) divSortDir = divSortDir === "desc" ? "asc" : "desc";
      else { divSortBy = key; divSortDir = "desc"; }
      render(false);
      return;
    }
    if (e.target.closest("[data-back]")) { symbol = ""; render(); return; }
    const row = e.target.closest("tr[data-row-symbol]");
    if (row) selectSymbol(row.dataset.rowSymbol);
  });

  document.addEventListener("fullscreenchange", () => {
    if (!document.fullscreenElement && klineFullscreen) syncFullscreenUi(false);
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      if (activePopoverKey) { closeKpiPopover(); return; }
      if (klineFullscreen) { e.preventDefault(); setKlineFullscreen(false); return; }
      if (klineKeyNav && klineKeyNav.clear()) { e.preventDefault(); return; }
      return;
    }
    const target = e.target;
    const isEditable = target && (target.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(target.tagName));
    if ((e.key === "f" || e.key === "F") && klineKeyNav && !activePopoverKey && !isEditable && !e.ctrlKey && !e.metaKey && !e.altKey) {
      e.preventDefault();
      setKlineFullscreen(!klineFullscreen);
      return;
    }
    if ((e.key === "ArrowLeft" || e.key === "ArrowRight") && klineKeyNav && !activePopoverKey && !isEditable && !e.ctrlKey && !e.metaKey && !e.altKey) {
      e.preventDefault();
      const step = (e.key === "ArrowLeft" ? -1 : 1) * (e.shiftKey ? 5 : 1);
      klineKeyNav.move(step);
      return;
    }
    if (e.key !== "Enter" && e.key !== " ") return;
    const row = e.target.closest("tr[data-row-symbol]");
    if (!row) return;
    e.preventDefault();
    selectSymbol(row.dataset.rowSymbol);
  });

  try {
    const saved = localStorage.getItem("relife_portfolio_theme");
    if (saved === "light" || saved === "dark") {
      html.dataset.theme = saved;
      $("#theme-btn").textContent = saved === "dark" ? "切换浅色" : "切换深色";
    }
  } catch {}

  render();
})();
