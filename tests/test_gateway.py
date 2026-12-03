"""End-to-end: a fake vLLM server behind the real gateway."""
import asyncio
import json

from aiohttp import ClientSession, web
from aiohttp.test_utils import TestServer

from gateway import Gateway, GatewayConfig, estimate_prompt_tokens
from tokentax.languages import LanguageProfile
from tokentax.live_metrics import LiveMetrics
from tokentax.scheduler import FairScheduler

PROFILES = {"eng_Latn": LanguageProfile(1.0, 4.0), "mal_Mlym": LanguageProfile(7.0, 0.8)}
RATIOS = {language: profile.token_ratio for language, profile in PROFILES.items()}


def fake_vllm() -> web.Application:
    async def completions(request: web.Request) -> web.StreamResponse:
        body = await request.json()
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        await response.write(b'data: {"choices": [{"text": "hello"}]}\n\n')
        usage = {"usage": {"prompt_tokens": 5, "completion_tokens": body["max_tokens"]}, "choices": []}
        await response.write(f"data: {json.dumps(usage)}\n\ndata: [DONE]\n\n".encode())
        await response.write_eof()
        return response

    async def health(_request: web.Request) -> web.Response:
        return web.Response(text="ok")

    app = web.Application()
    app.add_routes([web.post("/v1/completions", completions), web.get("/health", health)])
    return app


def make_gateway(upstream: str, admin_key: str = "") -> Gateway:
    return Gateway(
        scheduler=FairScheduler("content-vtc", 2, RATIOS),
        metrics=LiveMetrics(RATIOS, window_s=20),
        profiles=PROFILES,
        config=GatewayConfig(upstream=upstream, admin_key=admin_key),
    )


async def with_servers(test, admin_key: str = ""):
    async with TestServer(fake_vllm()) as upstream:
        gateway = make_gateway(str(upstream.make_url("")).rstrip("/"), admin_key)
        async with TestServer(gateway.internal_app()) as internal, TestServer(gateway.public_app()) as public:
            async with ClientSession() as session:
                return await test(session, internal, public)


def test_completions_are_proxied_and_measured():
    async def test(session, internal, _public):
        payload = {"prompt": "x" * 80, "max_tokens": 70, "stream": True, "user": "mal_Mlym"}
        async with session.post(internal.make_url("/v1/completions"), json=payload) as response:
            body = await response.read()
        async with session.get(internal.make_url("/gateway/stats")) as response:
            stats = await response.json()
        return body, stats

    body, stats = asyncio.run(with_servers(test))
    assert b"hello" in body
    malayalam = stats["languages"]["mal_Mlym"]
    assert malayalam["completed"] == 1
    assert malayalam["tok_s"] == 3.5          # 70 tokens over a 20 s window
    assert malayalam["content_tok_s"] == 0.5  # divided by the 7x token ratio
    assert stats["inflight"] == 0


def test_public_app_never_exposes_completions():
    async def test(session, _internal, public):
        async with session.post(public.make_url("/v1/completions"), json={}) as response:
            return response.status

    assert asyncio.run(with_servers(test)) == 404


def test_policy_switch_needs_the_admin_key():
    async def test(session, _internal, public):
        url = public.make_url("/gateway/policy")
        async with session.post(url, json={"policy": "fcfs", "key": "wrong"}) as response:
            rejected = response.status
        async with session.post(url, json={"policy": "fcfs", "key": "secret"}) as response:
            accepted = (response.status, await response.json())
        async with session.post(url, json={"policy": "lottery", "key": "secret"}) as response:
            invalid = response.status
        return rejected, accepted, invalid

    rejected, accepted, invalid = asyncio.run(with_servers(test, admin_key="secret"))
    assert rejected == 403
    assert accepted == (200, {"policy": "fcfs"})
    assert invalid == 400


def test_prompt_token_estimate_uses_the_language_profile():
    assert estimate_prompt_tokens("x" * 80, PROFILES["mal_Mlym"]) == 100
    assert estimate_prompt_tokens("x" * 80, None) == 20
