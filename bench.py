"""Closed-loop streaming benchmark against a vLLM server (or the gateway in front of it).

Each of --conc simulated users sends a request, waits for the full answer, and
sends the next one. Prompts are content-matched: every language uses the same
FLORES+ sentence IDs. Output length is scaled by each language's token ratio, so
every language generates about the same amount of content.

Per request it records time to first token (TTFT), time per output token (TPOT)
and token counts; every second it scrapes the server's /metrics (KV-cache use,
running and waiting requests, preemptions). One row per language is appended to
results/summary.csv, and raw data goes to results/runs/<run_id>/.

Examples:
    python bench.py --model Qwen/Qwen2.5-1.5B-Instruct --mix eng_Latn:1 --conc 8
    python bench.py --model ... --mix eng_Latn:0.5,mal_Mlym:0.5 --conc 32 --tag spill
    python bench.py --model ... --mix eng_Latn:6,mal_Mlym:1 --conc 50 --sticky \\
        --base-url http://localhost:9100      # through the gateway
"""
import argparse
import asyncio
import csv
import importlib.metadata
import json
import random
import re
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import aiohttp

from tokentax.languages import ENGLISH, load_tokenizer_table
from tokentax.sse import SseDecoder, has_text
from tokentax.stats import mean, percentile

INSTRUCTION = "Continue the following text in the same language:\n\n"
MIN_OUTPUT_TOKENS = 8

# Prometheus lines we keep from vLLM's /metrics, e.g. vllm:kv_cache_usage_perc{...} 0.12
METRIC_LINE = re.compile(r"^(vllm:[A-Za-z_]+)(\{[^}]*\})?\s+([0-9.eE+-]+)$")
SCRAPED_METRICS = ("cache_usage", "num_requests_running", "num_requests_waiting", "preemption")

SUMMARY_FIELDS = [
    "run_id", "approach", "tag", "model", "server_flags", "mix", "conc", "lang", "ratio",
    "n_ok", "n_err", "req_s", "out_tok_s", "content_tok_s", "ttft_p50", "ttft_p95",
    "tpot_p50", "tpot_p95", "e2e_p95", "prompt_tok_mean", "out_tok_mean",
    "kv_usage_mean", "kv_usage_max", "running_mean", "waiting_mean", "preemptions",
]


# ---------------------------------------------------------------- workload

def parse_mix(mix: str) -> list[tuple[str, float]]:
    """'eng_Latn:6,mal_Mlym:1' -> [('eng_Latn', 6.0), ('mal_Mlym', 1.0)]"""
    pairs = []
    for item in mix.split(","):
        language, weight = item.split(":")
        pairs.append((language.strip(), float(weight)))
    return pairs


def assign_languages_to_users(mix: list[tuple[str, float]], users: int) -> list[str]:
    """Give each user one fixed language, splitting users by the mix weights."""
    total_weight = sum(weight for _, weight in mix)
    assignment = []
    for language, weight in mix:
        assignment += [language] * max(1, round(users * weight / total_weight))
    languages = [language for language, _ in mix]
    while len(assignment) < users:  # rounding can leave a user or two over
        assignment.append(languages[len(assignment) % len(languages)])
    return assignment[:users]


class PromptBuilder:
    """Builds content-matched prompts: request i starts at the same sentence in every language."""

    def __init__(self, sentences: dict[str, list[str]], token_ratios: dict[str, float],
                 sentences_per_prompt: int, english_output_tokens: int, shared_prefix: str, seed: int):
        self._sentences = sentences
        self._token_ratios = token_ratios
        self._sentences_per_prompt = sentences_per_prompt
        self._english_output_tokens = english_output_tokens
        self._shared_prefix = shared_prefix
        corpus_size = len(next(iter(sentences.values())))
        rng = random.Random(seed)
        self._start_positions = [rng.randrange(0, corpus_size - sentences_per_prompt) for _ in range(5000)]

    def build(self, request_number: int, language: str) -> tuple[str, int]:
        start = self._start_positions[request_number % len(self._start_positions)]
        passage = " ".join(self._sentences[language][start:start + self._sentences_per_prompt])
        max_tokens = max(MIN_OUTPUT_TOKENS, round(self._english_output_tokens * self._token_ratios[language]))
        return self._shared_prefix + INSTRUCTION + passage, max_tokens


# ---------------------------------------------------------------- client

@dataclass
class RequestResult:
    language: str
    user: int
    sent_at: float
    ok: bool = True
    ttft: float | None = None
    tpot: float | None = None
    e2e: float | None = None
    prompt_tokens: int = 0
    output_tokens: int = 0
    error: str = ""

    def as_row(self) -> dict:
        # Column names match the CSVs the analysis scripts already read.
        return {"lang": self.language, "worker": self.user, "t_send": self.sent_at, "ok": int(self.ok),
                "ttft": self.ttft, "tpot": self.tpot, "e2e": self.e2e, "prompt_tokens": self.prompt_tokens,
                "output_tokens": self.output_tokens, "error": self.error}


async def stream_completion(session: aiohttp.ClientSession, url: str, payload: dict,
                            result: RequestResult) -> None:
    """Send one streaming request and fill in its timings."""
    decoder = SseDecoder()
    first_token_at = None
    usage = {}
    async with session.post(url, json=payload) as response:
        response.raise_for_status()
        async for chunk in response.content.iter_any():
            for event in decoder.feed(chunk):
                if first_token_at is None and has_text(event):
                    first_token_at = time.perf_counter()
                usage = event.get("usage") or usage
    finished_at = time.perf_counter()
    first_token_at = first_token_at or finished_at

    result.prompt_tokens = usage.get("prompt_tokens", 0)
    result.output_tokens = usage.get("completion_tokens", 0)
    result.ttft = first_token_at - result.sent_at
    result.e2e = finished_at - result.sent_at
    result.tpot = (finished_at - first_token_at) / max(result.output_tokens - 1, 1)


@dataclass
class MetricsScraper:
    """Polls the server's Prometheus endpoint once a second until stopped."""

    url: str
    samples: list[dict] = field(default_factory=list)
    _stop: asyncio.Event = field(default_factory=asyncio.Event)

    async def run(self, session: aiohttp.ClientSession) -> None:
        while not self._stop.is_set():
            try:
                async with session.get(self.url) as response:
                    self.samples.append(parse_metrics(await response.text()))
            except (aiohttp.ClientError, asyncio.TimeoutError):
                pass  # a missed sample is fine
            await asyncio.sleep(1)

    def stop(self) -> None:
        self._stop.set()


def parse_metrics(text: str) -> dict:
    """Sum the vLLM metrics we care about across label sets, stamped with the time."""
    sample = {"t": time.perf_counter()}
    for line in text.splitlines():
        match = METRIC_LINE.match(line)
        if match and any(name in match.group(1) for name in SCRAPED_METRICS):
            sample[match.group(1)] = sample.get(match.group(1), 0.0) + float(match.group(3))
    return sample


# ---------------------------------------------------------------- summary

def metric_values(samples: list[dict], name: str) -> list[float]:
    return [value for sample in samples for key, value in sample.items() if name in key]


def preemptions_during(samples: list[dict]) -> float | None:
    """The preemption metric is a cumulative counter, so take last minus first."""
    key = next((k for s in samples for k in s if "preemption" in k), None)
    if key is None:
        return None
    values = [s[key] for s in samples if key in s]
    return values[-1] - values[0]


def rounded(value: float | None, digits: int) -> float | None:
    return round(value, digits) if value is not None else None


def summarize_language(language: str, results: list[RequestResult], window: tuple[float, float],
                       duration_s: float, token_ratio: float, window_samples: list[dict]) -> dict:
    start, end = window
    ok = [r for r in results if r.ok and r.language == language and start <= r.sent_at < end]
    errors = [r for r in results if not r.ok and r.language == language]
    output_tokens = sum(r.output_tokens for r in ok)

    def latency(attribute: str, q: float) -> float | None:
        return rounded(percentile((getattr(r, attribute) for r in ok), q), 4)

    def metric(name: str, aggregate) -> float | None:
        values = metric_values(window_samples, name)
        return round(aggregate(values), 4) if values else None

    return {
        "lang": language, "ratio": token_ratio, "n_ok": len(ok), "n_err": len(errors),
        "req_s": round(len(ok) / duration_s, 3),
        "out_tok_s": round(output_tokens / duration_s, 1),
        "content_tok_s": round(output_tokens / token_ratio / duration_s, 1),
        "ttft_p50": latency("ttft", 0.5), "ttft_p95": latency("ttft", 0.95),
        "tpot_p50": latency("tpot", 0.5), "tpot_p95": latency("tpot", 0.95),
        "e2e_p95": latency("e2e", 0.95),
        "prompt_tok_mean": round(sum(r.prompt_tokens for r in ok) / max(len(ok), 1), 1),
        "out_tok_mean": round(output_tokens / max(len(ok), 1), 1),
        "kv_usage_mean": metric("cache_usage", mean), "kv_usage_max": metric("cache_usage", max),
        "running_mean": metric("num_requests_running", mean),
        "waiting_mean": metric("num_requests_waiting", mean),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fieldnames = sorted({key for row in rows for key in row})
    with open(path, "w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def environment_info() -> dict:
    def command_output(command: str) -> str | None:
        try:
            return subprocess.run(command, shell=True, capture_output=True, text=True).stdout.strip() or None
        except OSError:
            return None

    try:
        vllm_version = importlib.metadata.version("vllm")
    except importlib.metadata.PackageNotFoundError:
        vllm_version = None
    return {
        "vllm": vllm_version,
        "gpu": command_output("nvidia-smi --query-gpu=name,driver_version --format=csv,noheader"),
        "git": command_output("git rev-parse --short HEAD"),
    }


def make_run_id(args: argparse.Namespace, languages: list[str]) -> str:
    short_languages = "+".join(language[:3] for language in languages)
    run_id = f"R-{datetime.now():%Y%m%d-%H%M%S}-{args.approach}-{short_languages}-c{args.conc}"
    return f"{run_id}-{args.tag}" if args.tag else run_id


# ---------------------------------------------------------------- main

async def run_benchmark(args: argparse.Namespace) -> None:
    token_ratios = {lang: p.token_ratio for lang, p in load_tokenizer_table(args.results / "tokenizer_tax.csv").items()}
    mix = parse_mix(args.mix)
    languages = [language for language, _ in mix]
    weights = [weight for _, weight in mix]
    sentences = {
        language: (args.data_dir / f"{language}.txt").read_text(encoding="utf-8").splitlines()
        for language in {*languages, ENGLISH}
    }
    shared_prefix = " ".join(sentences[ENGLISH][:args.shared_prefix]) + "\n\n" if args.shared_prefix else ""
    prompts = PromptBuilder(sentences, token_ratios, args.k, args.base_out, shared_prefix, args.seed)

    run_id = make_run_id(args, languages)
    run_dir = args.results / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    sticky_languages = assign_languages_to_users(mix, args.conc) if args.sticky else None
    language_picker = random.Random(args.seed + 1)
    base_url = args.base_url.rstrip("/")
    results: list[RequestResult] = []
    request_count = 0

    started = time.perf_counter()
    window = (started + args.warmup, started + args.warmup + args.duration)

    async def simulated_user(user: int, session: aiohttp.ClientSession) -> None:
        nonlocal request_count
        while time.perf_counter() < window[1]:
            language = sticky_languages[user] if sticky_languages else language_picker.choices(languages, weights)[0]
            request_count += 1
            prompt, max_tokens = prompts.build(request_count, language)
            payload = {
                "model": args.model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0.0,
                "ignore_eos": True,  # fixed output length, so languages stay comparable
                "stream": True, "stream_options": {"include_usage": True},
                "user": language,  # the gateway schedules by this; vLLM ignores it
            }
            result = RequestResult(language, user, sent_at=time.perf_counter())
            try:
                await stream_completion(session, f"{base_url}/v1/completions", payload, result)
            except Exception as error:  # record it and keep going; one failure shouldn't end the run
                result.ok, result.error = False, str(error)[:200]
            results.append(result)

    scraper = MetricsScraper(f"{base_url}/metrics")
    timeout = aiohttp.ClientTimeout(total=None, sock_read=600)
    connector = aiohttp.TCPConnector(limit=args.conc + 4)
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        scraping = asyncio.create_task(scraper.run(session))
        await asyncio.gather(*(simulated_user(user, session) for user in range(args.conc)))
        scraper.stop()
        await scraping

    write_csv(run_dir / "requests.csv", [r.as_row() for r in results])
    write_csv(run_dir / "metrics.csv", scraper.samples)
    meta = {"run_id": run_id, "time": datetime.now().isoformat(),
            "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            **environment_info()}
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    window_samples = [s for s in scraper.samples if window[0] <= s["t"] <= window[1]]
    preemptions = preemptions_during(scraper.samples)
    summary_path = args.results / "summary.csv"
    is_new_file = not summary_path.exists()
    with open(summary_path, "a", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=SUMMARY_FIELDS)
        if is_new_file:
            writer.writeheader()
        for language in languages:
            row = summarize_language(language, results, window, args.duration, token_ratios[language], window_samples)
            row.update(run_id=run_id, approach=args.approach, tag=args.tag, model=args.model,
                       server_flags=args.server_flags, mix=args.mix, conc=args.conc, preemptions=preemptions)
            writer.writerow(row)
            print(f"{run_id} | {language}: ok={row['n_ok']} err={row['n_err']} "
                  f"content tok/s={row['content_tok_s']} TTFT p95={row['ttft_p95']} "
                  f"TPOT p95={row['tpot_p95']} KV max={row['kv_usage_max']} preempt={preemptions}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--mix", default="eng_Latn:1", help="language:weight,language:weight")
    parser.add_argument("--conc", type=int, default=8, help="simulated users")
    parser.add_argument("--duration", type=float, default=60, help="measured seconds")
    parser.add_argument("--warmup", type=float, default=15, help="seconds before measuring starts")
    parser.add_argument("--k", type=int, default=8, help="FLORES sentences per prompt")
    parser.add_argument("--base-out", type=int, default=128, help="English output tokens; scaled by token ratio")
    parser.add_argument("--shared-prefix", type=int, default=0, help="prepend N English sentences to every prompt")
    parser.add_argument("--approach", default="A0")
    parser.add_argument("--tag", default="")
    parser.add_argument("--server-flags", default="", help="recorded in the summary only")
    parser.add_argument("--sticky", action="store_true", help="each user keeps one language, split by the mix")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    return parser.parse_args()


if __name__ == "__main__":
    asyncio.run(run_benchmark(parse_args()))
