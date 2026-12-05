// A small model of one GPU serving five languages, with the gateway's three
// scheduling policies. It runs in the browser for the demo and under Node for tests.
//
// The GPU model is continuous batching in miniature: every step, each running
// request either advances its prefill (sharing a per-step token budget) or emits
// one output token. Step time grows with the batch and with prefill work. The
// three constants are fitted to the T4 baseline: ~17 ms per token for one user,
// ~48 ms at 64 users, and ~0.6 s to prefill a 1,580-token Malayalam prompt.

export const STEP_BASE_S = 0.0165;
export const STEP_PER_SEQUENCE_S = 0.0005;
export const PREFILL_PER_TOKEN_S = 0.00037;

// Per request, in English tokens; each language needs ratio x as many.
export const ENGLISH_PROMPT_TOKENS = 220;
export const ENGLISH_OUTPUT_TOKENS = 128;

export const POLICIES = ["fcfs", "token-vtc", "content-vtc"];

export class FairScheduler {
  // Mirrors tokentax/scheduler.py, without the asyncio.
  constructor(policy, tokenRatios, promptWeight = 1, outputWeight = 2) {
    this.policy = policy;
    this.tokenRatios = tokenRatios;
    this.promptWeight = promptWeight;
    this.outputWeight = outputWeight;
    this.serviceReceived = new Map(); // the VTC counters
    this.waiting = new Map(); // language -> queued requests, oldest first
    this.arrivalOrder = [];
  }

  charge(request) {
    const cost = this.promptWeight * request.promptTokens + this.outputWeight * request.outputTokens;
    return this.policy === "content-vtc" ? cost / this.tokenRatios[request.language] : cost;
  }

  enqueue(request) {
    const queue = this.waiting.get(request.language) ?? [];
    if (queue.length === 0 && this.policy !== "fcfs") this.liftCounter(request.language);
    queue.push(request);
    this.waiting.set(request.language, queue);
    this.arrivalOrder.push(request);
  }

  // The next request to start, removed from the queues, or null.
  dispatch() {
    const next = this.policy === "fcfs" ? this.arrivalOrder[0] : this.leastServedHead();
    if (!next) return null;
    this.waiting.get(next.language).shift();
    this.arrivalOrder.splice(this.arrivalOrder.indexOf(next), 1);
    this.serviceReceived.set(next.language, (this.serviceReceived.get(next.language) ?? 0) + this.charge(next));
    return next;
  }

  setPolicy(policy) {
    this.policy = policy;
    for (const language of this.serviceReceived.keys()) this.serviceReceived.set(language, 0);
  }

  leastServedHead() {
    let best = null;
    for (const [language, queue] of this.waiting) {
      if (queue.length === 0) continue;
      if (!best || this.counter(language) < this.counter(best)) best = language;
    }
    return best ? this.waiting.get(best)[0] : null;
  }

  counter(language) {
    return this.serviceReceived.get(language) ?? 0;
  }

  // A client back from idle starts level with the least-served active client.
  liftCounter(language) {
    const active = [...this.waiting].filter(([, q]) => q.length > 0).map(([l]) => this.counter(l));
    const floor = active.length ? Math.min(...active) : 0;
    this.serviceReceived.set(language, Math.max(this.counter(language), floor));
  }
}

export class GpuSimulation {
  constructor({ tokenRatios, usersPerLanguage, policy = "fcfs", slots = 16, prefillBudget = 2048, windowS = 120 }) {
    this.tokenRatios = tokenRatios;
    this.slots = slots;
    this.prefillBudget = prefillBudget;
    this.windowS = windowS;
    this.now = 0;
    this.running = [];
    this.completed = []; // {language, finishedAt, outputTokens, ttft}
    this.scheduler = new FairScheduler(policy, tokenRatios);
    for (const [language, users] of Object.entries(usersPerLanguage)) {
      for (let i = 0; i < users; i++) this.submit(language);
    }
  }

  submit(language) {
    const ratio = this.tokenRatios[language];
    this.scheduler.enqueue({
      language,
      promptTokens: Math.round(ENGLISH_PROMPT_TOKENS * ratio),
      outputTokens: Math.round(ENGLISH_OUTPUT_TOKENS * ratio),
      arrivedAt: this.now,
    });
  }

  step() {
    while (this.running.length < this.slots) {
      const request = this.scheduler.dispatch();
      if (!request) break;
      this.running.push({ ...request, prefillLeft: request.promptTokens, generated: 0, firstTokenAt: null });
    }

    // Prefill shares the step's token budget, oldest request first.
    let budget = this.prefillBudget;
    let prefillTokens = 0;
    const decoding = this.running.filter((r) => r.prefillLeft === 0);
    for (const request of this.running) {
      if (request.prefillLeft === 0 || budget <= 0) continue;
      const chunk = Math.min(request.prefillLeft, budget);
      request.prefillLeft -= chunk;
      budget -= chunk;
      prefillTokens += chunk;
    }

    this.now += STEP_BASE_S + STEP_PER_SEQUENCE_S * this.running.length + PREFILL_PER_TOKEN_S * prefillTokens;

    for (const request of decoding) {
      request.generated += 1;
      request.firstTokenAt ??= this.now;
    }
    const finished = this.running.filter((r) => r.generated >= r.outputTokens);
    this.running = this.running.filter((r) => r.generated < r.outputTokens);
    for (const request of finished) {
      this.completed.push({
        language: request.language,
        finishedAt: this.now,
        outputTokens: request.outputTokens,
        ttft: request.firstTokenAt - request.arrivedAt, // includes time queued in the gateway
      });
      this.submit(request.language); // closed loop: the user asks again straight away
    }
  }

  advance(seconds) {
    const until = this.now + seconds;
    while (this.now < until) this.step();
    const cutoff = this.now - this.windowS;
    while (this.completed.length && this.completed[0].finishedAt < cutoff) this.completed.shift();
  }

  setPolicy(policy) {
    this.scheduler.setPolicy(policy);
  }

  // Content throughput, share and p95 first-token time per language over the window.
  snapshot() {
    const span = Math.min(this.windowS, this.now) || 1;
    const languages = Object.keys(this.tokenRatios);
    const rows = languages.map((language) => {
      const done = this.completed.filter((c) => c.language === language);
      const tokens = done.reduce((sum, c) => sum + c.outputTokens, 0);
      return {
        language,
        contentTokS: tokens / this.tokenRatios[language] / span,
        ttftP95: percentile(done.map((c) => c.ttft), 0.95),
        completed: done.length,
      };
    });
    const served = rows.map((r) => r.contentTokS);
    const total = served.reduce((a, b) => a + b, 0);
    for (const row of rows) row.sharePct = total ? (100 * row.contentTokS) / total : 0;
    return { rows, total, jain: jainIndex(served), simulatedS: this.now };
  }
}

export function percentile(values, q) {
  if (!values.length) return null;
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.min(sorted.length - 1, Math.floor(q * (sorted.length - 1) + 0.5))];
}

export function jainIndex(values) {
  const sumSquares = values.reduce((sum, v) => sum + v * v, 0);
  if (!values.length || sumSquares === 0) return null;
  const sum = values.reduce((a, b) => a + b, 0);
  return (sum * sum) / (values.length * sumSquares);
}
