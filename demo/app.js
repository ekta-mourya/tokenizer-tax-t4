import { GpuSimulation } from "./sim.js";

const LANGUAGES = ["eng_Latn", "hin_Deva", "ben_Beng", "tam_Taml", "mal_Mlym"];
const NAMES = { eng_Latn: "English", hin_Deva: "Hindi", ben_Beng: "Bengali", tam_Taml: "Tamil", mal_Mlym: "Malayalam" };
const POLICY_LABELS = { fcfs: "FCFS", "token-vtc": "Token-VTC", "content-vtc": "Content-VTC" };
const TOTAL_USERS = 50;
const SVG_NS = "http://www.w3.org/2000/svg";
const COBALT = "#3355EA", MUTED = "#A9B1A6", INK = "#18241D", SOFT = "#46534B", LINE = "#CBCFC2", ORANGE = "#E8833A";

// ------------------------------------------------------------ data

function parseCsv(text) {
  const rows = [];
  let row = [], field = "", quoted = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (quoted) {
      if (c === '"' && text[i + 1] === '"') { field += '"'; i++; }
      else if (c === '"') quoted = false;
      else field += c;
    } else if (c === '"') quoted = true;
    else if (c === ",") { row.push(field); field = ""; }
    else if (c === "\n") { row.push(field); rows.push(row); row = []; field = ""; }
    else if (c !== "\r") field += c;
  }
  if (field || row.length) { row.push(field); rows.push(row); }
  const [header, ...body] = rows;
  return body.filter((r) => r.length === header.length).map((r) => Object.fromEntries(header.map((h, i) => [h, r[i]])));
}

async function load(name) {
  const response = await fetch(`data/${name}`);
  if (!response.ok) throw new Error(`could not load data/${name}`);
  const text = await response.text();
  return name.endsWith(".csv") ? parseCsv(text) : text;
}

function parseSlopes(h1Text) {
  // lines like: conc=8: slope=1.251 (95% bootstrap CI 1.225 to 1.430, n=5 languages)
  return [...h1Text.matchAll(/conc=(\d+): slope=([\d.]+) \(95% bootstrap CI ([\d.]+) to ([\d.]+)/g)]
    .map(([, users, slope, low, high]) => ({ users: +users, slope: +slope, low: +low, high: +high }));
}

// The official per-policy numbers, as analyze_gateway.py wrote them:
// "Content-VTC: Jain index 0.999, total content 82.8 tok/s, worst language 15.7 tok/s"
function parsePolicySummary(h3Text) {
  return Object.fromEntries([...h3Text.matchAll(/^([\w-]+): Jain index ([\d.]+), total content ([\d.]+) tok\/s, worst language ([\d.]+) tok\/s/gm)]
    .map(([, policy, jain, total, worst]) => [policy, { jain: +jain, total: +total, worst: +worst }]));
}

// ------------------------------------------------------------ svg helpers

function svg(width, height, label) {
  const el = document.createElementNS(SVG_NS, "svg");
  el.setAttribute("viewBox", `0 0 ${width} ${height}`);
  el.setAttribute("role", "img");
  el.setAttribute("aria-label", label);
  return el;
}

function add(parent, tag, attrs, text) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value);
  if (text !== undefined) el.textContent = text;
  parent.appendChild(el);
  return el;
}

// Horizontal grouped bars: groups of {label, bars: [{value, color, text}]}.
function groupedBars(container, groups, { label, max, barHeight = 22, gap = 6, groupGap = 22, labelWidth = 150 }) {
  const width = 900;
  const perGroup = groups[0].bars.length * (barHeight + gap) - gap;
  const height = groups.length * (perGroup + groupGap);
  const chart = svg(width, height, label);
  const scale = (v) => ((width - labelWidth - 90) * v) / max;
  groups.forEach((group, g) => {
    const top = g * (perGroup + groupGap);
    add(chart, "text", { x: labelWidth - 12, y: top + perGroup / 2 + 6, "text-anchor": "end", "font-size": 17, "font-weight": 700, fill: INK }, group.label);
    group.bars.forEach((bar, b) => {
      const y = top + b * (barHeight + gap);
      add(chart, "rect", { x: labelWidth, y, width: Math.max(2, scale(bar.value)), height: barHeight, rx: 4, fill: bar.color });
      add(chart, "text", { x: labelWidth + scale(bar.value) + 8, y: y + barHeight - 6, "font-size": 15, fill: SOFT }, bar.text);
    });
  });
  container.replaceChildren(chart);
}

// ------------------------------------------------------------ sections

function renderTax(tokenizer, capacity) {
  const cost = Object.fromEntries(capacity.map((r) => [r.lang, +r.cost_multiplier]));
  const ratio = Object.fromEntries(tokenizer.map((r) => [r.lang, +r.ratio_total]));
  groupedBars(document.getElementById("chart-tax"), LANGUAGES.map((lang) => ({
    label: NAMES[lang],
    bars: [
      { value: ratio[lang], color: MUTED, text: `${ratio[lang].toFixed(1)}× tokens` },
      { value: cost[lang], color: COBALT, text: `${cost[lang].toFixed(1)}× cost` },
    ],
  })), { label: "Token ratio and cost multiplier per language", max: Math.max(...Object.values(cost)) });
  fill("mal-ratio", ratio.mal_Mlym.toFixed(1));
  fill("mal-cost", cost.mal_Mlym.toFixed(1));
}

function renderWhy(master) {
  const peak = master.find((r) => r.approach === "A0" && !r.tag && r.lang === "mal_Mlym" && r.conc === "64");
  if (peak) fill("kv-peak", `${Math.round(100 * peak.kv_usage_max)}%`);
  const alone = master.find((r) => r.approach === "A0" && r.tag === "spill" && !r.mix.includes(","));
  const mixed = master.find((r) => r.approach === "A0" && r.tag === "spill" && r.mix.includes(",") && r.lang === "eng_Latn");
  if (alone && mixed) { fill("spill-alone", (+alone.ttft_p95).toFixed(2)); fill("spill-mixed", (+mixed.ttft_p95).toFixed(2)); }
}

function renderChunking(master) {
  const mixedRun = (approach, lang) => master.find((r) => r.approach === approach && r.tag === "spill" && r.mix.includes(",") && r.lang === lang);
  const settings = [["A0", "vLLM default"], ["A2-mnbt2048", "2,048-token budget"], ["A2-mnbt512", "512-token budget"]];
  groupedBars(document.getElementById("chart-chunking"), settings.map(([approach, label]) => {
    const english = mixedRun(approach, "eng_Latn"), malayalam = mixedRun(approach, "mal_Mlym");
    return { label, bars: [
      { value: +english.ttft_p95, color: COBALT, text: `English ${(+english.ttft_p95).toFixed(2)} s` },
      { value: +malayalam.ttft_p95, color: ORANGE, text: `Malayalam ${(+malayalam.ttft_p95).toFixed(2)} s` },
    ] };
  }), { label: "Measured p95 time to first token", max: 9, labelWidth: 210 });

  const buttons = document.querySelectorAll("[data-chunk]");
  buttons.forEach((button) => button.addEventListener("click", () => {
    buttons.forEach((b) => b.classList.toggle("active", b === button));
    drawTimeline(button.dataset.chunk);
  }));
  drawTimeline("whole");
}

// Illustrative GPU timeline: one Malayalam prefill and English decode steps.
function drawTimeline(mode) {
  const width = 900, height = 150, left = 120, unit = 24;
  const chart = svg(width, height, mode === "whole"
    ? "One long Malayalam prefill blocks English decode steps"
    : "Malayalam prefill split into chunks with English decode steps in between");
  add(chart, "text", { x: 0, y: 46, "font-size": 15, "font-weight": 700, fill: INK }, "GPU steps");
  const steps = mode === "whole"
    ? [["P", 12], ...Array(10).fill(["D", 1])]
    : [["P", 3], ["D", 1], ["P", 3], ["D", 1], ["P", 3], ["D", 1], ["P", 3], ["D", 1], ["D", 1], ["D", 1]];
  let x = left;
  let firstEnglishToken = null;
  steps.forEach(([kind, length]) => {
    const w = length * unit - 3;
    add(chart, "rect", { x, y: 24, width: w, height: 34, rx: 4, fill: kind === "P" ? ORANGE : COBALT });
    if (kind === "P" && length >= 3) add(chart, "text", { x: x + w / 2, y: 46, "text-anchor": "middle", "font-size": 13, fill: "#fff" }, length > 3 ? "Malayalam prefill, ~1,580 tokens" : "512");
    if (kind === "D" && firstEnglishToken === null) firstEnglishToken = x;
    x += length * unit;
  });
  add(chart, "line", { x1: left, x2: firstEnglishToken, y1: 86, y2: 86, stroke: INK, "stroke-width": 2 });
  add(chart, "line", { x1: firstEnglishToken, x2: firstEnglishToken, y1: 76, y2: 96, stroke: INK, "stroke-width": 2 });
  add(chart, "text", { x: left, y: 116, "font-size": 15, fill: INK },
    mode === "whole" ? "English user waits for the whole prefill before the next token" : "English tokens keep flowing between chunks");
  add(chart, "text", { x: left, y: 140, "font-size": 13, fill: SOFT }, "Orange: prefill work · Blue: decode steps that serve every running user");
  document.getElementById("timeline").replaceChildren(chart);
}

function renderSlopes(slopes) {
  const width = 520, height = 300, left = 52, right = 20, top = 20, bottom = 44;
  const chart = svg(width, height, "Cost-versus-token slope by number of users");
  const y = (v) => top + ((1.75 - v) / (1.75 - 0.9)) * (height - top - bottom);
  const x = (i) => left + ((i + 0.5) * (width - left - right)) / slopes.length;
  for (const v of [1, 1.2, 1.4, 1.6]) {
    add(chart, "line", { x1: left, x2: width - right, y1: y(v), y2: y(v), stroke: LINE });
    add(chart, "text", { x: left - 8, y: y(v) + 5, "text-anchor": "end", "font-size": 13, fill: SOFT }, v.toFixed(1));
  }
  add(chart, "line", { x1: left, x2: width - right, y1: y(1), y2: y(1), stroke: SOFT, "stroke-width": 2, "stroke-dasharray": "6 5" });
  add(chart, "polyline", { points: slopes.map((s, i) => `${x(i)},${y(s.slope)}`).join(" "), fill: "none", stroke: COBALT, "stroke-width": 3 });
  slopes.forEach((s, i) => {
    add(chart, "line", { x1: x(i), x2: x(i), y1: y(s.low), y2: y(s.high), stroke: COBALT, "stroke-width": 3, opacity: 0.4 });
    add(chart, "circle", { cx: x(i), cy: y(s.slope), r: 7, fill: COBALT });
    add(chart, "text", { x: x(i) + 10, y: y(s.slope) - 8, "font-size": 15, "font-weight": 700, fill: INK }, s.slope.toFixed(2));
    add(chart, "text", { x: x(i), y: height - 16, "text-anchor": "middle", "font-size": 13, fill: SOFT }, `${s.users} user${s.users > 1 ? "s" : ""}`);
  });
  document.getElementById("chart-slope").replaceChildren(chart);
}

function renderGatewayTable(measured) {
  const table = document.getElementById("table-gateway");
  const rows = [["Workload", "Policy", "Jain", "Total tok/s", "Worst tok/s"]];
  for (const [workload, summary] of [["Equal demand", measured.equal], ["60% English", measured.skew]]) {
    for (const [policy, s] of Object.entries(summary)) {
      rows.push([workload, policy === "Content-VTC" ? "Content-VTC (ours)" : policy, s.jain.toFixed(3), s.total.toFixed(1), s.worst.toFixed(1)]);
    }
  }
  table.replaceChildren(...rows.map((cells, i) => {
    const tr = document.createElement("tr");
    if (cells[1].includes("ours")) tr.className = "ours";
    for (const cell of cells) {
      const td = document.createElement(i === 0 ? "th" : "td");
      td.textContent = cell;
      tr.appendChild(td);
    }
    return tr;
  }));
}

function renderGallery() {
  const figures = [
    ["fig1_token_ratio.png", "Tokens needed vs English, FLORES+ devtest"],
    ["fig2_latency_vs_concurrency.png", "p95 latency as users grow"],
    ["fig3_content_throughput.png", "Content served per second as users grow"],
    ["fig4_h1_slope.png", "H1: cost-versus-token slope"],
    ["fig5_roofline.png", "T4 roofline: decode vs prefill"],
    ["fig6_gateway_fairness.png", "Gateway policies, equal demand"],
    ["fig6_gateway_fairness_gw_skew.png", "Gateway policies, 60% English"],
  ];
  document.getElementById("gallery").replaceChildren(...figures.map(([file, caption]) => {
    const figure = document.createElement("figure");
    figure.innerHTML = `<a href="figures/${file}"><img loading="lazy" src="figures/${file}" alt=""></a><figcaption></figcaption>`;
    figure.querySelector("img").alt = caption;
    figure.querySelector("figcaption").textContent = caption;
    return figure;
  }));
}

// ------------------------------------------------------------ simulator

function usersFor(englishSharePct) {
  const english = Math.round((TOTAL_USERS * englishSharePct) / 100);
  const others = LANGUAGES.slice(1);
  const users = { eng_Latn: english };
  others.forEach((lang, i) => {
    users[lang] = Math.floor((TOTAL_USERS - english) / others.length) + (i < (TOTAL_USERS - english) % others.length ? 1 : 0);
  });
  return users;
}

function startSimulator(tokenRatios, measured) {
  let policy = "fcfs";
  let englishShare = 20;
  let simulation;
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const restart = () => {
    simulation = new GpuSimulation({ tokenRatios, usersPerLanguage: usersFor(englishShare), policy });
    simulation.advance(30); // skip the start-up burst where every user arrives at once
  };

  const showMeasured = () => {
    const workload = englishShare === 20 ? measured.equal : englishShare === 60 ? measured.skew : null;
    const label = document.getElementById("kpi-measured-label");
    const value = document.getElementById("kpi-measured");
    if (workload) {
      value.textContent = workload[POLICY_LABELS[policy]].jain.toFixed(3);
      label.textContent = `Measured fairness on the T4 for this policy at ${englishShare}% English`;
    } else {
      value.textContent = "–";
      label.textContent = "Measured on the T4 at 20% and 60% English; move the slider there to compare";
    }
  };

  const render = () => {
    const snapshot = simulation.snapshot();
    const max = Math.max(1, ...snapshot.rows.map((r) => r.contentTokS));
    document.getElementById("sim-bars").replaceChildren(...snapshot.rows.map((row) => {
      const div = document.createElement("div");
      div.className = "sim-row";
      div.innerHTML = `<span></span><div class="sim-track"><div class="sim-fill"></div></div><span class="sim-meta"></span>`;
      div.children[0].textContent = NAMES[row.language];
      const bar = div.querySelector(".sim-fill");
      bar.style.width = `${(100 * row.contentTokS) / max}%`;
      bar.classList.toggle("english", row.language === "eng_Latn");
      div.children[2].textContent = `${row.contentTokS.toFixed(1)} tok/s · ${row.sharePct.toFixed(0)}%`;
      return div;
    }));
    const served = snapshot.rows.map((r) => r.contentTokS);
    document.getElementById("kpi-jain").textContent = snapshot.jain ? snapshot.jain.toFixed(3) : "–";
    document.getElementById("kpi-total").textContent = snapshot.total.toFixed(0);
    document.getElementById("kpi-worst").textContent = Math.min(...served).toFixed(1);
    document.getElementById("sim-clock").textContent =
      `Simulated GPU time: ${Math.round(snapshot.simulatedS)} s · numbers cover the last 120 simulated seconds`;
  };

  document.querySelectorAll("[data-policy]").forEach((button) => button.addEventListener("click", () => {
    policy = button.dataset.policy;
    document.querySelectorAll("[data-policy]").forEach((b) => b.classList.toggle("active", b === button));
    simulation.setPolicy(policy); // switched live, like the real gateway
    showMeasured();
  }));
  const slider = document.getElementById("english-share");
  slider.addEventListener("input", () => {
    englishShare = +slider.value;
    document.getElementById("english-share-label").textContent = `${englishShare}%`;
    restart();
    showMeasured();
    render();
  });

  restart();
  showMeasured();
  render();
  const tick = () => {
    simulation.advance(reduceMotion ? 120 : 2); // about 2 simulated seconds per frame
    render();
    if (!reduceMotion) requestAnimationFrame(tick);
  };
  if (reduceMotion) { tick(); setInterval(tick, 2000); } else requestAnimationFrame(tick);
}

// ------------------------------------------------------------ main

function fill(name, text) {
  document.querySelectorAll(`[data-fill="${name}"]`).forEach((el) => { el.textContent = text; });
}

async function main() {
  const [tokenizer, capacity, master, h1, h3Equal, h3Skew] = await Promise.all([
    load("tokenizer_tax.csv"), load("capacity.csv"), load("master_table.csv"), load("h1.txt"),
    load("h3.txt"), load("h3_gw_skew.txt"),
  ]);
  const measured = { equal: parsePolicySummary(h3Equal), skew: parsePolicySummary(h3Skew) };
  const tokenRatios = Object.fromEntries(tokenizer.map((r) => [r.lang, +r.ratio_total]));
  renderTax(tokenizer, capacity);
  renderWhy(master);
  renderChunking(master);
  renderSlopes(parseSlopes(h1));
  renderGatewayTable(measured);
  renderGallery();
  startSimulator(tokenRatios, measured);
}

main().catch((error) => {
  const banner = document.createElement("p");
  banner.className = "wrap note";
  banner.textContent = `Some results could not be loaded (${error.message}). If you opened index.html directly, run python demo/build.py and serve _site/ instead.`;
  document.querySelector("main").prepend(banner);
});
