const assert = require("node:assert/strict");
const {readFileSync} = require("node:fs");
const path = require("node:path");
const {test} = require("node:test");
const vm = require("node:vm");

const source = readFileSync(path.join(__dirname, "../portfolio/portfolio.js"), "utf8");
const start = source.indexOf("  function computeBoll(");
const end = source.indexOf("  const getPalette");
const {buildPeriodBars, computeWilderRsi, getRangeStartIdx, rebaseTwr, formatReturnValue, formatReturnTicks, stepKlineCursor, computeKlineTooltipPos} = vm.runInNewContext(
  source.slice(start, end) + "\n({buildPeriodBars, computeWilderRsi, getRangeStartIdx, rebaseTwr, formatReturnValue, formatReturnTicks, stepKlineCursor, computeKlineTooltipPos})",
);

test("右侧收益率刻度为零保留符号位，正负刻度和零的小数点对齐", () => {
  const labels = Array.from(formatReturnTicks([-12.5, -1.25, -0.000001, 0, 1.25, 10]));
  assert.deepEqual(labels.map((v) => v.replace(/\u00a0/g, " ")), ["-12.50%", " -1.25%", "  0.00%", "  0.00%", " +1.25%", "+10.00%"]);
  assert.equal(new Set(labels.map((tick) => tick.indexOf("."))).size, 1);
  assert.equal(formatReturnValue(-0.000001), "0.00%");
  assert.equal(formatReturnValue(0), "0.00%");
  assert.equal(formatReturnValue(1.25), "+1.25%");
});

test("一周使用区间前的收盘，今年以来保留上一年末，起点缺口仍正确重设基准", () => {
  const week = ["2026-12-09", "2026-12-10", "2026-12-11", "2026-12-14", "2026-12-15", "2026-12-16"];
  assert.equal(getRangeStartIdx(week, "1W"), 0);
  assert.equal(getRangeStartIdx(["2025-12-30", "2025-12-31", "2026-01-02"], "YTD"), 1);
  const series = {twr: [5, 10, null, 21], twrSegments: [0, 0, null, 0]};
  const interval = rebaseTwr(series, 1);
  assert.equal(interval[0], 0);
  assert.equal(interval[1], null);
  assert.ok(Math.abs(interval[2] - 10) < 1e-8);
  const gapStart = {twr: [50, null, 65, 81.5], twrSegments: [0, null, 0, 0]};
  const rebased = rebaseTwr(gapStart, 1);
  assert.equal(rebased[0], null);
  assert.equal(rebased[1], 0);
  assert.ok(Math.abs(rebased[2] - 10) < 1e-8);
});

test("月 K 支持紧凑 OHLC，长历史预热，短历史保留 K 线", () => {
  const candles = Array.from({length: 24}, (_, i) => [new Date(Date.UTC(2024, i, 5)).toISOString().slice(0, 10), 10, 12, 9, 10]);
  const long = buildPeriodBars(candles, "M");
  assert.equal(long.candles.length, 5);
  assert.equal(long.boll.middle[0], 10);
  assert.equal(long.rsi[0], 50);
  const short = buildPeriodBars(candles.slice(0, 6), "M");
  assert.equal(short.candles.length, 6);
  assert.equal(short.rsi.at(-1), null);
  assert.equal(computeWilderRsi(new Array(15).fill(10)).at(-1), 50);
});

test("K 线键盘左右移动支持首次落点、边界截断与视口自动平移", () => {
  const vr = {from: 20, to: 124};
  const plain = (v) => JSON.parse(JSON.stringify(v));
  assert.deepEqual(plain(stepKlineCursor(null, -1, 120, vr)), {idx: 118, range: null});
  assert.deepEqual(plain(stepKlineCursor(null, 1, 120, vr)), {idx: 119, range: null});
  assert.deepEqual(plain(stepKlineCursor(0, -1, 120, {from: -2, to: 102})), {idx: 0, range: null});
  assert.deepEqual(plain(stepKlineCursor(119, 1, 120, vr)), {idx: 119, range: null});
  assert.deepEqual(plain(stepKlineCursor(23, -1, 120, vr)), {idx: 22, range: {from: 19, to: 123}});
  assert.deepEqual(plain(stepKlineCursor(100, 5, 120, {from: 0, to: 104})), {idx: 105, range: {from: 4, to: 108}});
});

test("K 线信息框默认固定左上并避开左轴，光标进入最左侧框区时自动让到右上", () => {
  const plain = (v) => JSON.parse(JSON.stringify(v));
  assert.deepEqual(plain(computeKlineTooltipPos(620, 960, 0, 174, 84)), {side: "left", left: 14, right: null, top: 12});
  assert.deepEqual(plain(computeKlineTooltipPos(620, 960, 68, 174, 84)), {side: "left", left: 82, right: null, top: 12});
  assert.deepEqual(plain(computeKlineTooltipPos(120, 960, 0, 174, 84)), {side: "right", left: null, right: 94, top: 12});
  assert.deepEqual(plain(computeKlineTooltipPos(180, 960, 68, 174, 84)), {side: "right", left: null, right: 94, top: 12});
});
