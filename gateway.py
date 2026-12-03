"""Language-aware fair-scheduling gateway in front of a vLLM server.

Clients talk to the gateway exactly as they would to vLLM (OpenAI-style streaming
/v1/completions). The gateway lets at most --cap requests into vLLM at once and
queues the rest; the scheduling policy (see tokentax/scheduler.py) decides who
goes next. A request's client is its "user" field; the benchmark sets that to
the language, so fairness here is per language.

Endpoints:
    POST /v1/completions      proxied to vLLM through the scheduler
    GET  /metrics, /health    passed through to vLLM
    GET  /gateway/stats       live per-language numbers as JSON
    GET  /gateway/dashboard   live dashboard page
    POST /gateway/policy      {"policy": "content-vtc", "key": "..."} switches policy live

With --public-port, a second server exposes only the stats, dashboard and policy
switch, never the completions endpoint. Point a public tunnel at that port only.

Usage:
    python gateway.py --policy content-vtc --cap 16 --port 9100 --upstream http://localhost:8000
    python gateway.py --policy fcfs --public-port 9200 --admin-key <secret>    # live demo
"""
import argparse
import asyncio
import time
from dataclasses import dataclass
from pathlib import Path

from aiohttp import ClientSession, ClientTimeout, web

from tokentax.languages import LanguageProfile, load_tokenizer_table
from tokentax.live_metrics import LiveMetrics
from tokentax.scheduler import FairScheduler, Policy
from tokentax.sse import SseDecoder
from tokentax.stats import jain_index

DASHBOARD_PATH = Path(__file__).with_name("dashboard.html")
DEFAULT_CHARS_PER_TOKEN = 4.0  # for clients that aren't in the tokenizer table


@dataclass(frozen=True)
class GatewayConfig:
    upstream: str
    admin_key: str = ""


def estimate_prompt_tokens(prompt: str, profile: LanguageProfile | None) -> float:
    """Cheap estimate from length; tokenizing every prompt here would cost more than it saves."""
    chars_per_token = profile.chars_per_token if profile else DEFAULT_CHARS_PER_TOKEN
    return len(prompt) / chars_per_token


class Gateway:
    def __init__(self, scheduler: FairScheduler, metrics: LiveMetrics,
                 profiles: dict[str, LanguageProfile], config: GatewayConfig):
        self.scheduler = scheduler
        self.metrics = metrics
        self.profiles = profiles
        self.config = config
        self._upstream: ClientSession | None = None

    # ------------------------------------------------------------ apps

    def internal_app(self) -> web.Application:
        app = self._new_app()
        app.add_routes([
            web.post("/v1/completions", self.proxy_completion),
            web.get("/metrics", self.pass_through),
            web.get("/health", self.pass_through),
        ])
        return app

    def public_app(self) -> web.Application:
        """Read-only: safe to expose through a tunnel."""
        return self._new_app()

    def _new_app(self) -> web.Application:
        app = web.Application()
        app.on_startup.append(self._open_upstream)
        app.on_cleanup.append(self._close_upstream)
        app.add_routes([
            web.get("/gateway/stats", self.stats),
            web.post("/gateway/policy", self.switch_policy),
            web.get("/gateway/dashboard", self.dashboard),
            web.get("/", self.redirect_to_dashboard),
        ])
        return app

    async def _open_upstream(self, _app: web.Application) -> None:
        if self._upstream is None:
            self._upstream = ClientSession(timeout=ClientTimeout(total=None, sock_read=900))

    async def _close_upstream(self, _app: web.Application) -> None:
        if self._upstream is not None:
            await self._upstream.close()
            self._upstream = None

    # ------------------------------------------------------------ handlers

    async def proxy_completion(self, request: web.Request) -> web.StreamResponse:
        body = await request.json()
        client = body.get("user", "default")
        prompt_tokens = estimate_prompt_tokens(body.get("prompt", ""), self.profiles.get(client))
        # With ignore_eos (as the benchmark sends), max_tokens is the exact output length.
        output_tokens = body.get("max_tokens", 16)

        arrived_at = time.time()
        first_byte_at = None
        completion_tokens = 0
        async with self.scheduler.slot(client, prompt_tokens, output_tokens):
            try:
                response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
                await response.prepare(request)
                decoder = SseDecoder()
                async with self._upstream.post(f"{self.config.upstream}/v1/completions", json=body) as upstream:
                    async for chunk in upstream.content.iter_any():
                        first_byte_at = first_byte_at or time.time()
                        await response.write(chunk)
                        for event in decoder.feed(chunk):
                            usage = event.get("usage") or {}
                            completion_tokens = usage.get("completion_tokens", completion_tokens)
                await response.write_eof()
                return response
            finally:
                # Measured from arrival, so time spent queueing in the gateway counts.
                ttft = first_byte_at - arrived_at if first_byte_at else None
                self.metrics.record(client, completion_tokens, ttft)

    async def pass_through(self, request: web.Request) -> web.Response:
        async with self._upstream.get(f"{self.config.upstream}{request.path}") as upstream:
            return web.Response(text=await upstream.text(), status=upstream.status)

    async def stats(self, _request: web.Request) -> web.Response:
        return web.json_response(self.stats_payload())

    def stats_payload(self) -> dict:
        languages = self.metrics.snapshot()
        for client in self.scheduler.clients() | set(languages):
            row = languages.setdefault(client, self._empty_row(client))
            row["queued"] = self.scheduler.queue_length(client)
            row["inflight"] = self.scheduler.inflight_by_client.get(client, 0)
            row["counter"] = round(self.scheduler.service_received.get(client, 0.0), 1)

        served = [row["content_tok_s"] for row in languages.values() if row["completed"]]
        fairness = jain_index(served)
        return {
            "policy": self.scheduler.policy.value,
            "cap": self.scheduler.max_inflight,
            "inflight": self.scheduler.inflight,
            "window_s": self.metrics.window_s,
            "jain": round(fairness, 3) if fairness is not None else None,
            "total_content_tok_s": round(sum(served), 1),
            "languages": languages,
            "protected": bool(self.config.admin_key),
        }

    def _empty_row(self, client: str) -> dict:
        profile = self.profiles.get(client)
        return {"ratio": profile.token_ratio if profile else 1.0, "req_s": 0, "tok_s": 0,
                "content_tok_s": 0, "ttft_p95": None, "completed": 0}

    async def switch_policy(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except ValueError:
            body = {}
        if self.config.admin_key and body.get("key") != self.config.admin_key:
            return web.json_response({"error": "wrong or missing key"}, status=403)
        try:
            policy = Policy(body.get("policy"))
        except ValueError:
            allowed = ", ".join(p.value for p in Policy)
            return web.json_response({"error": f"policy must be one of: {allowed}"}, status=400)
        await self.scheduler.set_policy(policy)
        return web.json_response({"policy": policy.value})

    async def dashboard(self, _request: web.Request) -> web.Response:
        return web.Response(text=DASHBOARD_PATH.read_text(encoding="utf-8"), content_type="text/html")

    async def redirect_to_dashboard(self, _request: web.Request) -> web.Response:
        raise web.HTTPFound("/gateway/dashboard")


async def serve(gateway: Gateway, port: int, public_port: int | None) -> None:
    sites = [(gateway.internal_app(), port, "")]
    if public_port:
        sites.append((gateway.public_app(), public_port, " (public, read-only)"))

    runners = []
    for app, site_port, label in sites:
        runner = web.AppRunner(app)
        await runner.setup()
        await web.TCPSite(runner, "0.0.0.0", site_port).start()
        runners.append(runner)
        print(f"Listening on port {site_port}{label}", flush=True)
    try:
        await asyncio.Event().wait()  # run until interrupted
    finally:
        for runner in runners:
            await runner.cleanup()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", choices=[p.value for p in Policy], default=Policy.FCFS.value)
    parser.add_argument("--cap", type=int, default=16, help="most requests inside vLLM at once")
    parser.add_argument("--port", type=int, default=9100, help="Colab reserves 9000 for itself")
    parser.add_argument("--public-port", type=int, default=0, help="read-only dashboard port for a tunnel")
    parser.add_argument("--admin-key", default="", help="needed to switch policy from the dashboard")
    parser.add_argument("--upstream", default="http://localhost:8000")
    parser.add_argument("--wp", type=float, default=1.0, help="weight of a prompt token")
    parser.add_argument("--wq", type=float, default=2.0, help="weight of an output token")
    parser.add_argument("--window", type=float, default=20.0, help="seconds covered by live metrics")
    parser.add_argument("--tokenizer-table", type=Path, default=Path("results/tokenizer_tax.csv"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    profiles = load_tokenizer_table(args.tokenizer_table)
    token_ratios = {language: profile.token_ratio for language, profile in profiles.items()}
    gateway = Gateway(
        scheduler=FairScheduler(args.policy, args.cap, token_ratios, args.wp, args.wq),
        metrics=LiveMetrics(token_ratios, args.window),
        profiles=profiles,
        config=GatewayConfig(upstream=args.upstream.rstrip("/"), admin_key=args.admin_key),
    )
    asyncio.run(serve(gateway, args.port, args.public_port or None))


if __name__ == "__main__":
    main()
