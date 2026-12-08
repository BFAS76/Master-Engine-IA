export const ALLOWED_COMMANDS = Object.freeze([
  "health",
  "state",
  "quote",
  "ohlcv",
  "studies",
]);

export const READ_ONLY_CDP_METHODS = Object.freeze(["Runtime.evaluate"]);
export const CDP_TRANSPORT_SUPPORTS_INJECTION = true;

const CDP_HTTP_ORIGIN = "http://127.0.0.1:9222";
const DEFAULT_TIMEOUT_MS = 5_000;
const MAX_BARS = 200;
const MAX_STATE_STUDIES = 100;
// Project policy: tolerate at most 60 seconds of positive clock skew.
const MAX_FUTURE_CLOCK_SKEW_MS = 60_000;
const CLOSED_TRANSPORTS = new WeakSet();

const EXPRESSIONS = Object.freeze({
  health: `(() => ({ ok: true, href: location.href }))()`,
  state: `(() => {
    const chart = window.TradingViewApi._activeChartWidgetWV.value();
    const studies = [];
    try {
      for (const study of chart.getAllStudies()) {
        studies.push({ id: study.id, name: study.name || study.title || "unknown" });
      }
    } catch (_) {}
    return {
      href: location.href,
      symbol: chart.symbol(),
      resolution: chart.resolution(),
      chartType: chart.chartType(),
      studies,
    };
  })()`,
  quote: `(() => {
    const chart = window.TradingViewApi._activeChartWidgetWV.value();
    const bars = chart._chartWidget.model().mainSeries().bars();
    const last = bars && typeof bars.lastIndex === "function"
      ? bars.valueAt(bars.lastIndex())
      : null;
    if (!last) return null;
    let symbolInfo = {};
    try { symbolInfo = chart.symbolExt() || {}; } catch (_) {}
    return {
      href: location.href,
      symbol: symbolInfo.full_name || symbolInfo.pro_name || chart.symbol(),
      exchange: symbolInfo.exchange || null,
      resolution: chart.resolution(),
      chartType: chart.chartType(),
      description: symbolInfo.description || null,
      time: last[0],
      open: last[1],
      high: last[2],
      low: last[3],
      close: last[4],
      last: last[4],
      volume: last.length > 5 && last[5] != null ? last[5] : null,
    };
  })()`,
  ohlcv: `(() => {
    const chart = window.TradingViewApi._activeChartWidgetWV.value();
    const bars = chart._chartWidget.model().mainSeries().bars();
    let symbolInfo = {};
    try { symbolInfo = chart.symbolExt() || {}; } catch (_) {}
    const result = [];
    if (bars && typeof bars.lastIndex === "function") {
      const end = bars.lastIndex();
      const start = Math.max(bars.firstIndex(), end - 199);
      for (let index = start; index <= end; index += 1) {
        const value = bars.valueAt(index);
        if (!value) continue;
        result.push({
          time: value[0],
          open: value[1],
          high: value[2],
          low: value[3],
          close: value[4],
          volume: value.length > 5 && value[5] != null ? value[5] : null,
        });
      }
    }
    return {
      href: location.href,
      symbol: symbolInfo.full_name || symbolInfo.pro_name || chart.symbol(),
      exchange: symbolInfo.exchange || null,
      resolution: chart.resolution(),
      chartType: chart.chartType(),
      timestamp_unit: "unix_seconds",
      bars: result,
    };
  })()`,
  studies: `(() => {
    const widget = window.TradingViewApi._activeChartWidgetWV.value()._chartWidget;
    const sources = widget.model().model().dataSources();
    const studies = [];
    for (const source of sources) {
      if (!source.metaInfo) continue;
      try {
        const meta = source.metaInfo();
        const name = meta.description || meta.shortDescription || "";
        const view = source.dataWindowView && source.dataWindowView();
        const items = view && view.items && view.items();
        const fields = items ? Array.from(items).filter(
          item => item._title && item._value !== undefined && item._value !== "∅",
        ) : [];
        const titles = new Set(fields.map(item => item._title));
        const values = new Map();
        const nextOrdinal = new Map();
        for (const item of fields) {
          const title = item._title;
          let key = title;
          if (values.has(key)) {
            let ordinal = nextOrdinal.get(title) ?? 2;
            // Preserve display order and skip labels already used by the chart.
            do {
              key = title + " (" + ordinal++ + ")";
            } while (titles.has(key));
            nextOrdinal.set(title, ordinal);
          }
          values.set(key, item._value);
        }
        if (name && values.size > 0) studies.push({ name, values: Object.fromEntries(values) });
      } catch (_) {}
    }
    return studies;
  })()`,
});

function finiteNumber(value, field) {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError(`${field} must be a finite real number`);
  }
  return value;
}

function nonEmptyString(value, field) {
  if (typeof value !== "string" || value.trim() === "") {
    throw new TypeError(`${field} must be a non-empty string`);
  }
  return value.trim();
}

export function normalizeStatePayload(payload) {
  if (!payload || typeof payload !== "object" || Array.isArray(payload)) {
    throw new TypeError("state payload must be an object");
  }

  const rawHref = nonEmptyString(payload.href, "state href");
  let url;
  try {
    url = new URL(rawHref);
  } catch {
    throw new TypeError("state href must be an absolute URL");
  }
  const hostname = url.hostname.toLowerCase();
  const trustedHost = hostname === "tradingview.com" || hostname.endsWith(".tradingview.com");
  const chartPage = url.pathname === "/chart" || url.pathname.startsWith("/chart/");
  if (url.protocol !== "https:" || !trustedHost || !chartPage) {
    throw new RangeError("state href must be an HTTPS TradingView chart URL");
  }

  const symbol = nonEmptyString(payload.symbol, "state symbol");
  if (symbol.length > 128 || !/^[A-Za-z0-9._:=!/\-]+$/.test(symbol)) {
    throw new RangeError("state symbol is invalid");
  }
  const resolution = nonEmptyString(payload.resolution, "state resolution");
  if (resolution.length > 16 || !/^[A-Za-z0-9]+$/.test(resolution)) {
    throw new RangeError("state resolution is invalid");
  }
  if (!Number.isSafeInteger(payload.chartType) || payload.chartType < 0) {
    throw new TypeError("state chartType must be a non-negative integer");
  }
  if (!Array.isArray(payload.studies)) {
    throw new TypeError("state studies must be an array");
  }
  if (payload.studies.length > MAX_STATE_STUDIES) {
    throw new RangeError(`state studies must contain at most ${MAX_STATE_STUDIES} entries`);
  }

  const studies = payload.studies.map((study, index) => {
    if (!study || typeof study !== "object" || Array.isArray(study)) {
      throw new TypeError(`state study ${index} must be an object`);
    }
    const id = nonEmptyString(study.id, `state study ${index} id`);
    const name = nonEmptyString(study.name, `state study ${index} name`);
    if (id.length > 128 || name.length > 256) {
      throw new RangeError(`state study ${index} is too long`);
    }
    return { id, name };
  });

  return {
    href: url.href,
    symbol,
    resolution,
    chartType: payload.chartType,
    studies,
  };
}

function utcTimestamp(rawTime, index, { now = Date.now } = {}) {
  if (!Number.isSafeInteger(rawTime) || rawTime <= 0) {
    throw new RangeError(`bar ${index} time must be a positive integer`);
  }
  const milliseconds = rawTime * 1_000;
  if (!Number.isSafeInteger(milliseconds)) {
    throw new RangeError(`bar ${index} time must produce a valid UTC date`);
  }
  const date = new Date(milliseconds);
  if (!Number.isFinite(date.getTime())) {
    throw new RangeError(`bar ${index} time must produce a valid UTC date`);
  }
  const nowMilliseconds = now();
  if (typeof nowMilliseconds !== "number" || !Number.isFinite(nowMilliseconds)) {
    throw new TypeError("clock must return finite milliseconds");
  }
  if (milliseconds > nowMilliseconds + MAX_FUTURE_CLOCK_SKEW_MS) {
    throw new RangeError(`bar ${index} time is in the future beyond allowed clock skew`);
  }
  return date.toISOString();
}

export function normalizeBars(rawBars, timestampUnit, clock = {}) {
  if (timestampUnit !== "unix_seconds") {
    throw new RangeError("timestamp_unit must be unix_seconds");
  }
  if (!Array.isArray(rawBars)) throw new TypeError("bars must be an array");
  const selected = rawBars.slice(-MAX_BARS);
  let previousTime = -Infinity;
  return selected.map((raw, index) => {
    if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
      throw new TypeError(`bar ${index} must be an object`);
    }
    const rawTime = raw.time;
    const timeUtc = utcTimestamp(rawTime, index, clock);
    const open = finiteNumber(raw.open, `bar ${index} open`);
    const high = finiteNumber(raw.high, `bar ${index} high`);
    const low = finiteNumber(raw.low, `bar ${index} low`);
    const close = finiteNumber(raw.close, `bar ${index} close`);
    if (rawTime <= previousTime) throw new RangeError("bar times must be strictly increasing");
    previousTime = rawTime;
    if (low > open || open > high || low > close || close > high) {
      throw new RangeError(`bar ${index} has invalid OHLC ordering`);
    }
    let volume = null;
    if (raw.volume !== undefined && raw.volume !== null) {
      volume = finiteNumber(raw.volume, `bar ${index} volume`);
      if (volume < 0) throw new RangeError(`bar ${index} volume must not be negative`);
    }
    return { raw_time: rawTime, time_utc: timeUtc, open, high, low, close, volume };
  });
}

export function normalizeOhlcvPayload(payload, clock = {}) {
  if (!payload || typeof payload !== "object" || Array.isArray(payload)) {
    throw new TypeError("OHLCV payload must be an object");
  }
  const rawHref = nonEmptyString(payload.href, "OHLCV href");
  let url;
  try {
    url = new URL(rawHref);
  } catch {
    throw new TypeError("OHLCV href must be an absolute URL");
  }
  const hostname = url.hostname.toLowerCase();
  const trustedHost = hostname === "tradingview.com" || hostname.endsWith(".tradingview.com");
  const chartPage = url.pathname === "/chart" || url.pathname.startsWith("/chart/");
  if (url.protocol !== "https:" || !trustedHost || !chartPage) {
    throw new RangeError("OHLCV href must be an HTTPS TradingView chart URL");
  }
  const symbol = nonEmptyString(payload.symbol, "symbol");
  const resolution = nonEmptyString(payload.resolution, "resolution");
  const exchange = nonEmptyString(payload.exchange, "exchange");
  if (!Number.isSafeInteger(payload.chartType) || payload.chartType < 0) {
    throw new TypeError("OHLCV chartType must be a non-negative integer");
  }
  const timestampUnit = payload.timestamp_unit;
  const bars = normalizeBars(payload.bars, timestampUnit, clock);
  return {
    href: url.href,
    symbol,
    exchange,
    resolution,
    chartType: payload.chartType,
    timestamp_unit: timestampUnit,
    bars,
    last_bar_state: "unknown",
  };
}

export function normalizeQuotePayload(payload, clock = {}) {
  if (!payload || typeof payload !== "object" || Array.isArray(payload)) {
    throw new TypeError("quote payload must be an object");
  }
  const rawHref = nonEmptyString(payload.href, "quote href");
  let url;
  try {
    url = new URL(rawHref);
  } catch {
    throw new TypeError("quote href must be an absolute URL");
  }
  const hostname = url.hostname.toLowerCase();
  const trustedHost = hostname === "tradingview.com" || hostname.endsWith(".tradingview.com");
  const chartPage = url.pathname === "/chart" || url.pathname.startsWith("/chart/");
  if (url.protocol !== "https:" || !trustedHost || !chartPage) {
    throw new RangeError("quote href must be an HTTPS TradingView chart URL");
  }
  const symbol = nonEmptyString(payload.symbol, "symbol");
  let exchange = null;
  if (payload.exchange !== undefined && payload.exchange !== null) {
    exchange = nonEmptyString(payload.exchange, "exchange");
  }
  const resolution = nonEmptyString(payload.resolution, "quote resolution");
  if (resolution.length > 16 || !/^[A-Za-z0-9]+$/.test(resolution)) {
    throw new RangeError("quote resolution is invalid");
  }
  if (!Number.isSafeInteger(payload.chartType) || payload.chartType < 0) {
    throw new TypeError("quote chartType must be a non-negative integer");
  }
  const rawTime = payload.time;
  const timeUtc = utcTimestamp(rawTime, "quote", clock);
  const open = finiteNumber(payload.open, "quote open");
  const high = finiteNumber(payload.high, "quote high");
  const low = finiteNumber(payload.low, "quote low");
  const close = finiteNumber(payload.close, "quote close");
  const last = finiteNumber(payload.last, "quote last");
  if (low > open || open > high || low > close || close > high) {
    throw new RangeError("quote has invalid OHLC ordering");
  }
  if (last !== close) throw new RangeError("quote last price must equal close");
  let volume = null;
  if (payload.volume !== undefined && payload.volume !== null) {
    volume = finiteNumber(payload.volume, "quote volume");
    if (volume < 0) throw new RangeError("quote volume must not be negative");
  }
  return {
    href: url.href,
    symbol,
    exchange,
    resolution,
    chartType: payload.chartType,
    raw_time: rawTime,
    time_utc: timeUtc,
    open,
    high,
    low,
    close,
    last,
    volume,
  };
}

function safeExceptionMessage(details) {
  const candidate = details?.exception?.description ?? details?.text ?? "CDP evaluation failed";
  return String(candidate).replace(/[\r\n]+/g, " ").slice(0, 300);
}

export function unwrapEvaluation(response) {
  if (!response || typeof response !== "object" || Array.isArray(response)) {
    throw new TypeError("invalid CDP evaluation response");
  }
  if (response.exceptionDetails) {
    throw new Error(`CDP evaluation failed: ${safeExceptionMessage(response.exceptionDetails)}`);
  }
  const remoteObject = response.result;
  if (!remoteObject || typeof remoteObject !== "object" || Array.isArray(remoteObject)) {
    throw new TypeError("CDP evaluation response has no RemoteObject");
  }
  if (!Object.prototype.hasOwnProperty.call(remoteObject, "value")) {
    throw new TypeError("CDP RemoteObject value is missing");
  }
  return remoteObject.value;
}

async function closeTransportOnce(transport) {
  if (CLOSED_TRANSPORTS.has(transport)) return;
  CLOSED_TRANSPORTS.add(transport);
  await transport.close();
}

export async function requestWithTimeout(
  transport,
  method,
  params = {},
  timeoutMs = DEFAULT_TIMEOUT_MS,
) {
  if (!READ_ONLY_CDP_METHODS.includes(method)) {
    throw new Error(`CDP method is not allowed: ${method}`);
  }
  if (!Number.isInteger(timeoutMs) || timeoutMs <= 0) {
    throw new RangeError("timeoutMs must be a positive integer");
  }
  let timer;
  const timeout = new Promise((_, reject) => {
    timer = setTimeout(async () => {
      try { await closeTransportOnce(transport); } finally {
        reject(new Error(`CDP request timed out after ${timeoutMs} ms`));
      }
    }, timeoutMs);
  });
  try {
    return await Promise.race([transport.request(method, params), timeout]);
  } finally {
    clearTimeout(timer);
  }
}

async function evaluate(transport, expression, timeoutMs) {
  const response = await requestWithTimeout(
    transport,
    "Runtime.evaluate",
    { expression, returnByValue: true, awaitPromise: false },
    timeoutMs,
  );
  return unwrapEvaluation(response);
}

export function createDispatcher({ transportFactory = createCdpTransport, timeoutMs = DEFAULT_TIMEOUT_MS } = {}) {
  if (typeof transportFactory !== "function") throw new TypeError("transportFactory must be a function");
  return async function dispatch(args) {
    if (!Array.isArray(args) || args.length !== 1) {
      throw new Error("expected exactly one command and no additional arguments");
    }
    const [command] = args;
    if (!ALLOWED_COMMANDS.includes(command)) throw new Error(`unsupported command: ${command}`);
    const transport = await transportFactory();
    try {
      const value = await evaluate(transport, EXPRESSIONS[command], timeoutMs);
      if (command === "ohlcv") return normalizeOhlcvPayload(value);
      if (command === "quote") return normalizeQuotePayload(value);
      if (command === "state") return normalizeStatePayload(value);
      return value;
    } finally {
      await closeTransportOnce(transport);
    }
  };
}

async function discoverTarget(timeoutMs) {
  const response = await fetch(`${CDP_HTTP_ORIGIN}/json/list`, {
    method: "GET",
    signal: AbortSignal.timeout(timeoutMs),
  });
  if (!response.ok) throw new Error(`CDP target discovery failed with HTTP ${response.status}`);
  const targets = await response.json();
  if (!Array.isArray(targets)) throw new Error("CDP target list is invalid");
  return selectChartTarget(targets).webSocketDebuggerUrl;
}

export function selectChartTarget(targets) {
  if (!Array.isArray(targets)) throw new TypeError("CDP target list is invalid");
  for (const target of targets) {
    if (!target || target.type !== "page" || typeof target.url !== "string") continue;
    let pageUrl;
    try { pageUrl = new URL(target.url); } catch { continue; }
    const hostname = pageUrl.hostname.toLowerCase();
    const trustedHost = hostname === "tradingview.com" || hostname.endsWith(".tradingview.com");
    const chartPage = pageUrl.pathname === "/chart" || pageUrl.pathname.startsWith("/chart/");
    if (
      pageUrl.protocol === "https:" &&
      trustedHost &&
      chartPage &&
      typeof target.webSocketDebuggerUrl === "string"
    ) {
      return target;
    }
  }
  throw new Error("no structurally valid TradingView chart target found");
}

function validateEndpoint(value) {
  const endpoint = new URL(value);
  if (endpoint.protocol !== "ws:" || endpoint.hostname !== "127.0.0.1" || endpoint.port !== "9222") {
    throw new Error("CDP WebSocket endpoint is not restricted to 127.0.0.1:9222");
  }
  return endpoint.href;
}

export function createSafeSocketCloser(socket, onClosed = () => {}) {
  if (!socket || typeof socket.close !== "function") {
    throw new TypeError("socket must provide close()");
  }
  let closed = false;
  return function closeOnce() {
    if (closed) return;
    closed = true;
    try { onClosed(); } catch (_) {}
    try { socket.close(); } catch (_) {}
  };
}

export async function createCdpTransport(
  timeoutMs = DEFAULT_TIMEOUT_MS,
  { discover = discoverTarget, WebSocketImpl = globalThis.WebSocket } = {},
) {
  const endpoint = validateEndpoint(await discover(timeoutMs));
  const socket = new WebSocketImpl(endpoint);
  const pending = new Map();
  let nextId = 1;
  let socketClosed = false;
  const closeSocketOnce = createSafeSocketCloser(socket, () => { socketClosed = true; });

  try {
    await new Promise((resolve, reject) => {
      let settled = false;
      const cleanup = () => {
        clearTimeout(timer);
        socket.removeEventListener("open", onOpen);
        socket.removeEventListener("error", onError);
        socket.removeEventListener("close", onClose);
      };
      const fail = (message) => {
        if (settled) return;
        settled = true;
        cleanup();
        closeSocketOnce();
        reject(new Error(message));
      };
      const onOpen = () => {
        if (settled) return;
        settled = true;
        cleanup();
        resolve();
      };
      const onError = () => fail("CDP WebSocket connection failed");
      const onClose = () => fail("CDP WebSocket handshake closed before opening");
      const timer = setTimeout(() => fail("CDP WebSocket connection timed out"), timeoutMs);
      socket.addEventListener("open", onOpen);
      socket.addEventListener("error", onError);
      socket.addEventListener("close", onClose);
    });
  } catch (error) {
    closeSocketOnce();
    throw error;
  }

  socket.addEventListener("message", (event) => {
    let message;
    try { message = JSON.parse(String(event.data)); } catch { return; }
    if (!Number.isInteger(message.id) || !pending.has(message.id)) return;
    const { resolve, reject } = pending.get(message.id);
    pending.delete(message.id);
    if (message.error) reject(new Error(String(message.error.message || "CDP request failed").slice(0, 300)));
    else resolve(message.result);
  });

  socket.addEventListener("close", () => {
    socketClosed = true;
    for (const { reject } of pending.values()) reject(new Error("CDP transport closed"));
    pending.clear();
  });

  return {
    request(method, params) {
      if (socketClosed || socket.readyState !== WebSocketImpl.OPEN) {
        return Promise.reject(new Error("CDP transport is not open"));
      }
      const id = nextId;
      nextId += 1;
      return new Promise((resolve, reject) => {
        pending.set(id, { resolve, reject });
        socket.send(JSON.stringify({ id, method, params }));
      });
    },
    async close() { closeSocketOnce(); },
  };
}

export async function runCommand(command) {
  const dispatch = createDispatcher();
  return dispatch([command]);
}
