// Front end: settings, dictation, suggestions, the browser cache (L1) and the streaming result cards.
const $ = (sel) => document.querySelector(sel);

const ROUTES = {
  direct: { title: "Direct", sub: (l) => `The answer model reads and writes ${l}: every token is taxed.` },
  pivot_serial: { title: "Via English, one step at a time", sub: () => "Translate in → answer in English → translate the whole answer back." },
  pivot_pipelined: { title: "Via English, pipelined", sub: () => "Each English sentence is translated as soon as it is written, up to 4 at once." },
};
const LANG_NAME = { ml: "Malayalam", ta: "Tamil" };
const SPEECH_LANG = { ml: "ml-IN", ta: "ta-IN" };

const state = {
  lang: "ml", provider: null, mode: "smart", passcode: localStorage.getItem("passcode") || "",
  session: { l1: 0, l2: 0, miss: 0, spent: 0, saved: 0 }, maxT: 1000, runs: {},
};

// ---------- server calls ----------
async function api(path, options = {}) {
  const headers = { "x-passcode": state.passcode, ...(options.headers || {}) };
  let response = await fetch(path, { ...options, headers });
  if (response.status === 401) {
    state.passcode = prompt("Passcode for this demo:") || "";
    localStorage.setItem("passcode", state.passcode);
    response = await fetch(path, { ...options, headers: { ...headers, "x-passcode": state.passcode } });
  }
  if (!response.ok) throw new Error((await response.json().catch(() => ({}))).detail || response.statusText);
  return response;
}

async function* readEvents(response) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let cut;
    while ((cut = buffer.indexOf("\n\n")) >= 0) {
      const chunk = buffer.slice(0, cut);
      buffer = buffer.slice(cut + 2);
      const line = chunk.split("\n").find((l) => l.startsWith("data: "));
      if (line) yield JSON.parse(line.slice(6));
    }
  }
}

// ---------- L1: browser cache ----------
function normalise(text) {
  return text.normalize("NFC").toLowerCase().replace(/[\s‌‍]+/g, " ")
    .replace(/[?.!,;:।"'“”‘’()]/g, "").trim();
}
const l1Key = (lang, q) => `l1:${lang}|${normalise(q)}`;
const l1Get = (lang, q) => JSON.parse(localStorage.getItem(l1Key(lang, q)) || "null");
const l1Put = (lang, q, value) => localStorage.setItem(l1Key(lang, q), JSON.stringify(value));

// ---------- settings ----------
function pick(attr, value) {
  document.querySelectorAll(`[data-${attr}]`).forEach((b) => b.setAttribute("aria-pressed", String(b.dataset[attr] === value)));
}

function bindChips() {
  document.querySelectorAll("[data-lang]").forEach((b) => b.onclick = () => { state.lang = b.dataset.lang; pick("lang", state.lang); });
  document.querySelectorAll("[data-mode]").forEach((b) => b.onclick = () => { state.mode = b.dataset.mode; pick("mode", state.mode); });
}

async function loadConfig() {
  const config = await (await api("/api/config")).json();
  const box = $("#providers");
  box.innerHTML = "";
  for (const [id, label] of [["claude", "Claude"], ["openai", "ChatGPT"]]) {
    const button = document.createElement("button");
    button.className = "chip";
    button.dataset.provider = id;
    const models = config.models[id];
    button.title = `answers: ${models.answer} · translates: ${models.translate}`;
    button.textContent = label;
    button.disabled = !config.providers.includes(id);
    button.onclick = () => { state.provider = id; pick("provider", id); };
    box.append(button);
  }
  state.provider = config.providers[0] || null;
  pick("provider", state.provider);
  const c = config.cache;
  $("#m-method").textContent = `Server cache: ${c.entries} saved answers · near matches by ${c.method}, similarity ≥ ${c.threshold}` +
    (config.mock ? " · MOCK MODELS (no API calls)" : "");
}

// ---------- dictation ----------
function bindMic() {
  const Recognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  const mic = $("#mic");
  if (!Recognition) { mic.title = "Dictation needs Chrome or Edge"; mic.disabled = true; return; }
  let active = null;
  mic.onclick = () => {
    if (active) { active.stop(); return; }
    const rec = new Recognition();
    rec.lang = SPEECH_LANG[state.lang];
    rec.interimResults = true;
    const before = $("#question").value;
    rec.onresult = (e) => {
      const said = Array.from(e.results).map((r) => r[0].transcript).join("");
      $("#question").value = (before ? before + " " : "") + said;
      suggestSoon();
    };
    rec.onend = () => { active = null; mic.classList.remove("listening"); };
    rec.start();
    active = rec;
    mic.classList.add("listening");
  };
}

// ---------- suggestions and snippets ----------
const snippets = () => JSON.parse(localStorage.getItem(`snippets:${state.lang}`) || "[]");
let suggestTimer;
function suggestSoon() { clearTimeout(suggestTimer); suggestTimer = setTimeout(showSuggestions, 150); }

async function showSuggestions() {
  const typed = $("#question").value.trim();
  const list = $("#suggestions");
  if (typed.length < 2) { list.hidden = true; return; }
  let past = [];
  try { past = await (await api(`/api/suggest?q=${encodeURIComponent(typed)}&lang=${state.lang}`)).json(); } catch { /* offline: snippets only */ }
  const lastWord = typed.split(/\s+/).pop();
  const snips = snippets().filter((s) => s.startsWith(lastWord) && s !== lastWord).slice(0, 3);
  list.innerHTML = "";
  for (const item of past) addSuggestion(list, item.question, "asked before · free from cache", () => { $("#question").value = item.question; });
  for (const s of snips) addSuggestion(list, s, "your snippet", () => {
    const q = $("#question").value; $("#question").value = q.slice(0, q.length - lastWord.length) + s + " ";
  });
  list.hidden = !list.children.length;
}

function addSuggestion(list, text, kind, onPick) {
  const li = document.createElement("li");
  li.innerHTML = `<span></span><span class="kind">${kind}</span>`;
  li.firstChild.textContent = text;
  li.onclick = () => { onPick(); list.hidden = true; $("#question").focus(); };
  list.append(li);
}

function renderSnippets() {
  const ul = $("#snippet-list");
  ul.innerHTML = "";
  for (const s of snippets()) {
    const li = document.createElement("li");
    const b = document.createElement("button");
    b.textContent = s;
    b.onclick = () => { $("#question").value += (/\s$|^$/.test($("#question").value) ? "" : " ") + s; };
    li.append(b);
    ul.append(li);
  }
}

function bindSnippets() {
  $("#snippets-toggle").onclick = () => { $("#snippets").hidden = !$("#snippets").hidden; renderSnippets(); };
  $("#snippet-save").onclick = () => {
    const text = $("#snippet-input").value.trim();
    if (!text) return;
    localStorage.setItem(`snippets:${state.lang}`, JSON.stringify([...new Set([...snippets(), text])]));
    $("#snippet-input").value = "";
    renderSnippets();
  };
}

// ---------- results ----------
function card(route) {
  const el = document.createElement("article");
  el.className = "card";
  const info = ROUTES[route];
  el.innerHTML = `<h3>${info.title}</h3><p class="sub">${info.sub(LANG_NAME[state.lang])}</p>
    <div class="timeline"></div>
    <div class="legend">${route === "direct"
      ? `<span><i style="background:var(--stage-direct)"></i>answer in ${LANG_NAME[state.lang]}</span>`
      : `<span><i style="background:var(--stage-in)"></i>translate question</span>
         <span><i style="background:var(--stage-answer)"></i>answer in English</span>
         <span><i style="background:var(--stage-out)"></i>translate answer${route === "pivot_pipelined" ? " (one bar per sentence)" : ""}</span>`}</div>
    <div class="answer"></div>
    <details hidden><summary>English the model worked in</summary><p></p></details>
    <div class="stats"><div><b class="first">–</b><span>first ${LANG_NAME[state.lang]} words</span></div>
      <div><b class="total">–</b><span>full answer</span></div>
      <div><b class="big-model">–</b><span>tokens on the answer model</span></div>
      <div><b class="small-model">–</b><span>tokens on the translator</span></div>
      <div><b class="cost">–</b><span>cost of this answer</span></div></div>
    <table class="usage"></table><p class="error"></p>`;
  return el;
}

function seconds(ms) { return ms == null ? "–" : `${(ms / 1000).toFixed(1)} s`; }

function drawTimeline(route) {
  const run = state.runs[route];
  const box = run.el.querySelector(".timeline");
  const scale = (t) => `${(100 * t / state.maxT).toFixed(2)}%`;
  const lanes = [];
  const lane = (cls, stages, thin = false) => {
    const segs = stages.map((s) => `<div class="seg s-${cls}" style="left:${scale(s.start)};width:${scale(Math.max(30, (s.end ?? run.now) - s.start))}"></div>`).join("");
    lanes.push(`<div class="lane${thin ? " thin" : ""}">${segs}</div>`);
  };
  const by = (name) => run.stages.filter((s) => s.name === name);
  if (route === "direct") lane("direct", by("answer"));
  else {
    lane("in", by("translate in"));
    lane("answer", by("answer"));
    if (route === "pivot_serial") lane("out", by("translate out"));
    else run.stages.filter((s) => s.name.startsWith("translate ") && s.name !== "translate in")
      .forEach((s) => lane("out", [s], true));
  }
  const marker = run.firstNative == null ? "" :
    `<div class="marker${run.firstNative > 0.7 * state.maxT ? " right" : ""}" style="left:${scale(run.firstNative)}"><span>first words ${seconds(run.firstNative)}</span></div>`;
  box.innerHTML = lanes.join("") + marker + `<div class="axis"><span>0 s</span><span>${seconds(state.maxT)}</span></div>`;
}

function redrawAll() { for (const r of Object.keys(state.runs)) drawTimeline(r); }

function handle(event) {
  if (event.type === "cache") return showCache(event);
  if (event.type === "stats") return;
  const run = state.runs[event.route];
  if (!run) return;
  run.now = event.t;
  state.maxT = Math.max(state.maxT, event.t * 1.05);
  if (event.type === "stage" && event.state === "start") run.stages.push({ name: event.stage, start: event.t, end: null });
  if (event.type === "stage" && event.state === "end") {
    const open = run.stages.findLast((s) => s.name === event.stage && s.end == null);
    if (open) open.end = event.t;
    if (event.english && event.stage === "answer") {
      const d = run.el.querySelector("details"); d.hidden = false; d.querySelector("p").textContent = event.english;
    }
  }
  if (event.type === "native") {
    if (run.firstNative == null) { run.firstNative = event.t; run.el.querySelector(".first").textContent = seconds(event.t); }
    run.el.querySelector(".answer").textContent += event.text;
  }
  if (event.type === "done") finish(run, event);
  if (event.type === "error") run.el.querySelector(".error").textContent = `Error: ${event.message}`;
  redrawAll();
}

function finish(run, event) {
  run.el.querySelector(".total").textContent = seconds(event.t);
  run.el.querySelector(".big-model").textContent = event.tokens_by_role.answer_model.toLocaleString();
  run.el.querySelector(".small-model").textContent = event.tokens_by_role.translator.toLocaleString();
  run.el.querySelector(".cost").textContent = event.cost_usd == null ? "n/a" : `$${event.cost_usd.toFixed(5)}`;
  run.el.querySelector(".usage").innerHTML = event.usage.map((u) =>
    `<tr><td>${u.stage}</td><td>${u.model}</td><td>${u.input} in · ${u.output} out${u.cost_usd == null ? "" : ` · $${u.cost_usd.toFixed(5)}`}</td></tr>`).join("");
  state.session.spent += event.tokens;
  if (event.route === run.primary) {
    l1Put(state.lang, run.question, { answer: event.answer, tokens: event.tokens, route: event.route, provider: state.provider });
  }
  updateMeter();
}

function showCache(event) {
  const banner = $("#cache-banner");
  banner.hidden = false;
  if (event.level === "miss") {
    state.session.miss += 1;
    banner.className = "banner";
    banner.innerHTML = "<b>Cache miss.</b> Not asked before: going to the model.";
  } else {
    state.session.l2 += 1;
    state.session.saved += event.tokens_saved;
    banner.className = "banner hit";
    banner.innerHTML = `<b class="big">L2 ${event.level} hit · ${event.lookup_ms} ms</b> 0 tokens spent,
      ${event.tokens_saved.toLocaleString()} saved. ${event.level === "near" ? `Matched “<span class=m></span>” (similarity ${event.similarity}).` : ""}`;
    banner.querySelector(".m")?.append(event.matched_question);
    showCachedAnswer(event.answer, `Served by the server cache (first answered via ${event.original_provider}, ${event.original_route}).`);
  }
  updateMeter();
}

function showCachedAnswer(answer, note) {
  const el = document.createElement("article");
  el.className = "card";
  el.innerHTML = `<h3>From cache</h3><p class="sub"></p><div class="answer"></div>`;
  el.querySelector(".sub").textContent = note;
  el.querySelector(".answer").textContent = answer;
  $("#results").replaceChildren(el);
}

function updateMeter() {
  const s = state.session;
  $("#m-l1").textContent = s.l1; $("#m-l2").textContent = s.l2; $("#m-miss").textContent = s.miss;
  $("#m-spent").textContent = s.spent.toLocaleString(); $("#m-saved").textContent = s.saved.toLocaleString();
  const total = s.l1 + s.l2 + s.miss;
  $("#m-hitrate").textContent = total ? `${Math.round(100 * (s.l1 + s.l2) / total)}%` : "–";
}

async function ask() {
  const question = $("#question").value.trim();
  if (!question || !state.provider) return;
  clearTimeout(suggestTimer);
  $("#suggestions").hidden = true;
  const useCache = $("#use-cache").checked;
  const routes = state.mode === "smart" ? ["pivot_pipelined"] : ["direct", "pivot_serial", "pivot_pipelined"];

  if (useCache) {
    const started = performance.now();
    const hit = l1Get(state.lang, question);
    if (hit) {
      const ms = (performance.now() - started).toFixed(2);
      state.session.l1 += 1; state.session.saved += hit.tokens;
      const banner = $("#cache-banner");
      banner.hidden = false; banner.className = "banner hit";
      banner.innerHTML = `<b class="big">L1 browser hit · ${ms} ms</b> 0 tokens spent, ${hit.tokens.toLocaleString()} saved. No network call.`;
      showCachedAnswer(hit.answer, `Served from this browser (first answered via ${hit.provider}, ${hit.route}).`);
      updateMeter();
      return;
    }
  }

  $("#cache-banner").hidden = true;
  $("#results").replaceChildren();
  state.runs = {}; state.maxT = 1000;
  for (const r of routes) {
    const el = card(r);
    $("#results").append(el);
    state.runs[r] = { el, stages: [], firstNative: null, now: 0, primary: routes[0], question };
  }
  $("#ask").disabled = true;
  $("#status").textContent = "Working…";
  try {
    const response = await api("/api/ask", {
      method: "POST", headers: { "content-type": "application/json" },
      body: JSON.stringify({ question, language: state.lang, provider: state.provider, routes, use_cache: useCache }),
    });
    for await (const event of readEvents(response)) handle(event);
    $("#status").textContent = "";
  } catch (error) {
    $("#status").textContent = `Error: ${error.message}`;
  } finally {
    $("#ask").disabled = false;
  }
}

// ---------- start ----------
bindChips();
bindMic();
bindSnippets();
$("#question").addEventListener("input", suggestSoon);
$("#question").addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) ask(); });
$("#ask").onclick = ask;
loadConfig().catch((e) => { $("#status").textContent = `Could not reach the server: ${e.message}`; });
