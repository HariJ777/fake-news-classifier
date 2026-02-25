/* ═══════════════════════════════════════════
   FakeGuard — app.js
   Handles API calls, UI animations, history
   ═══════════════════════════════════════════ */

const HISTORY_KEY = "fakeguard_history";
const MAX_HISTORY = 10;

// ── DOM refs ──────────────────────────────
const newsInput       = document.getElementById("news-input");
const charCount       = document.getElementById("char-count");
const clearBtn        = document.getElementById("clear-btn");
const analyzeBtn      = document.getElementById("analyze-btn");
const sampleBtn       = document.getElementById("sample-btn");
const errorMsg        = document.getElementById("error-msg");
const resultCard      = document.getElementById("result-card");
const resultIcon      = document.getElementById("result-icon");
const resultLabel     = document.getElementById("result-label");
const ringFill        = document.getElementById("ring-fill");
const ringPct         = document.getElementById("ring-pct");
const barReal         = document.getElementById("bar-real");
const barFake         = document.getElementById("bar-fake");
const pctReal         = document.getElementById("pct-real");
const pctFake         = document.getElementById("pct-fake");
const metaWords       = document.getElementById("meta-words");
const copyBtn         = document.getElementById("copy-btn");
const historyList     = document.getElementById("history-list");
const historyEmpty    = document.getElementById("history-empty");
const clearHistoryBtn = document.getElementById("clear-history-btn");
const loadingOverlay  = document.getElementById("loading-overlay");
const modelStatus     = document.getElementById("model-status");

const RING_CIRC = 213.6; // 2 * π * 34

// ── State ──────────────────────────────────
let samples    = { real: [], fake: [] };
let lastResult = null;

// ── Startup ────────────────────────────────
window.addEventListener("DOMContentLoaded", () => {
  checkHealth();
  loadSamples();
  renderHistory();
  setupEvents();
});

// ── Health check ───────────────────────────
async function checkHealth() {
  try {
    const r = await fetch("/health");
    const d = await r.json();
    if (d.model_loaded) {
      setStatus("ready", "Model ready");
    } else {
      setStatus("error", "Model not loaded");
    }
  } catch {
    setStatus("error", "Server offline");
  }
}

function setStatus(cls, label) {
  modelStatus.className = `status-dot ${cls}`;
  modelStatus.querySelector("span:last-child").textContent = label;
}

// ── Load demo samples ──────────────────────
async function loadSamples() {
  try {
    const r = await fetch("/samples");
    if (r.ok) samples = await r.json();
  } catch { /* silent */ }
}

// ── Event listeners ────────────────────────
function setupEvents() {
  // Character counter
  newsInput.addEventListener("input", () => {
    const len = newsInput.value.length;
    charCount.textContent = `${len} / 5000`;
    charCount.style.color = len > 4500 ? "#ef4444" : "";
  });

  clearBtn.addEventListener("click", () => {
    newsInput.value = "";
    charCount.textContent = "0 / 5000";
    charCount.style.color = "";
    hideResult();
    hideError();
  });

  analyzeBtn.addEventListener("click", analyse);

  newsInput.addEventListener("keydown", e => {
    if (e.ctrlKey && e.key === "Enter") analyse();
  });

  sampleBtn.addEventListener("click", loadSample);

  copyBtn.addEventListener("click", copyResult);

  clearHistoryBtn.addEventListener("click", () => {
    localStorage.removeItem(HISTORY_KEY);
    renderHistory();
  });
}

// ── Main analysis ──────────────────────────
async function analyse() {
  const text = newsInput.value.trim();
  hideError();
  hideResult();

  if (!text) {
    showError("Please paste a news article or headline first.");
    return;
  }
  if (text.length < 10) {
    showError("Text is too short. Please provide at least a full headline.");
    return;
  }

  setLoading(true);

  try {
    const resp = await fetch("/predict", {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body:    JSON.stringify({ text }),
    });

    const data = await resp.json();

    if (!resp.ok) {
      showError(data.error || "An error occurred. Please try again.");
      return;
    }

    lastResult = { text, ...data };
    showResult(data);
    addToHistory(text, data);

  } catch (e) {
    showError("Could not reach the server. Make sure app.py is running.");
  } finally {
    setLoading(false);
  }
}

// ── Render result ──────────────────────────
function showResult(data) {
  const isReal   = data.label === "REAL";
  const confPct  = Math.round(data.confidence * 100);
  const realPct  = Math.round(data.probabilities.REAL * 100);
  const fakePct  = Math.round(data.probabilities.FAKE * 100);

  // Label + icon
  resultIcon.textContent = isReal ? "✅" : "⚠️";
  resultLabel.textContent = data.label;
  resultLabel.className   = `result-label ${isReal ? "real" : "fake"}`;

  // Card glow
  resultCard.className = `result-card verdict-${isReal ? "real" : "fake"}`;

  // SVG ring
  const offset = RING_CIRC - (RING_CIRC * data.confidence);
  ringFill.style.strokeDashoffset = RING_CIRC; // reset
  ringFill.style.stroke = isReal ? "#10b981" : "#ef4444";
  requestAnimationFrame(() => {
    requestAnimationFrame(() => {
      ringFill.style.strokeDashoffset = offset;
    });
  });
  // Animate counter
  animateNumber(ringPct, 0, confPct, 800, v => `${v}%`);

  // Probability bars
  setTimeout(() => {
    barReal.style.width = `${realPct}%`;
    barFake.style.width = `${fakePct}%`;
  }, 80);
  pctReal.textContent = `${realPct}%`;
  pctFake.textContent = `${fakePct}%`;

  // Meta
  metaWords.textContent = `${data.word_count} word${data.word_count !== 1 ? "s" : ""}`;

  // Show with animation
  resultCard.classList.remove("hidden");
  resultCard.classList.add("reveal");
  resultCard.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function hideResult() {
  resultCard.classList.add("hidden");
  resultCard.classList.remove("reveal", "verdict-real", "verdict-fake");
  barReal.style.width = "0%";
  barFake.style.width = "0%";
  ringFill.style.strokeDashoffset = RING_CIRC;
  ringPct.textContent = "0%";
}

// ── History ────────────────────────────────
function addToHistory(text, data) {
  const history = getHistory();
  history.unshift({
    text:       text.slice(0, 200),
    label:      data.label,
    confidence: data.confidence,
    ts:         Date.now(),
  });
  localStorage.setItem(HISTORY_KEY, JSON.stringify(history.slice(0, MAX_HISTORY)));
  renderHistory();
}

function getHistory() {
  try { return JSON.parse(localStorage.getItem(HISTORY_KEY)) || []; }
  catch { return []; }
}

function renderHistory() {
  const history = getHistory();
  historyList.innerHTML = "";

  if (!history.length) {
    historyList.appendChild(historyEmpty);
    return;
  }

  history.forEach(item => {
    const li = document.createElement("li");
    li.className = "history-item";
    li.setAttribute("role", "button");
    li.setAttribute("tabindex", "0");
    li.title = "Click to reload this text";

    const badge = document.createElement("span");
    badge.className = `history-badge ${item.label.toLowerCase()}`;
    badge.textContent = item.label;

    const textEl = document.createElement("span");
    textEl.className = "history-text";
    textEl.textContent = item.text;

    const conf = document.createElement("span");
    conf.className = "history-conf";
    conf.textContent = `${Math.round(item.confidence * 100)}%`;

    li.append(badge, textEl, conf);

    li.addEventListener("click", () => {
      newsInput.value = item.text;
      charCount.textContent = `${item.text.length} / 5000`;
      newsInput.focus();
      newsInput.scrollIntoView({ behavior: "smooth", block: "nearest" });
    });

    historyList.appendChild(li);
  });
}

// ── Sample loader ──────────────────────────
function loadSample() {
  // Alternate real/fake for variety
  const allSamples = [
    ...(samples.real || []).map(t => ({ text: t, type: "real" })),
    ...(samples.fake || []).map(t => ({ text: t, type: "fake" })),
  ];
  if (!allSamples.length) {
    showError("Sample articles not loaded yet. Is the server running?");
    return;
  }
  const pick = allSamples[Math.floor(Math.random() * allSamples.length)];
  newsInput.value = pick.text;
  charCount.textContent = `${pick.text.length} / 5000`;
  hideError();
  hideResult();
  newsInput.focus();
}

// ── Copy result ────────────────────────────
async function copyResult() {
  if (!lastResult) return;
  const text =
    `FakeGuard Analysis\n` +
    `Verdict: ${lastResult.label} (${Math.round(lastResult.confidence * 100)}% confidence)\n` +
    `REAL: ${Math.round(lastResult.probabilities.REAL * 100)}% | ` +
    `FAKE: ${Math.round(lastResult.probabilities.FAKE * 100)}%\n\n` +
    `Article snippet: ${lastResult.text.slice(0, 150)}…`;
  try {
    await navigator.clipboard.writeText(text);
    copyBtn.textContent = "✅ Copied!";
    setTimeout(() => { copyBtn.innerHTML = "📋 Copy"; }, 2000);
  } catch {
    copyBtn.textContent = "⚠️ Failed";
    setTimeout(() => { copyBtn.innerHTML = "📋 Copy"; }, 2000);
  }
}

// ── Utilities ──────────────────────────────
function showError(msg) {
  errorMsg.textContent = msg;
  errorMsg.style.display = "block";
}
function hideError() {
  errorMsg.style.display = "none";
}

function setLoading(on) {
  analyzeBtn.disabled = on;
  loadingOverlay.classList.toggle("hidden", !on);
}

function animateNumber(el, from, to, duration, fmt) {
  const start = performance.now();
  function step(now) {
    const p = Math.min((now - start) / duration, 1);
    const ease = 1 - Math.pow(1 - p, 3);
    el.textContent = fmt(Math.round(from + (to - from) * ease));
    if (p < 1) requestAnimationFrame(step);
  }
  requestAnimationFrame(step);
}
