"""Web server: one page, and a streaming /api/ask that answers through the cache and the chosen routes."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .cache import AnswerCache, Entry, dense_to_vector
from .pipeline import LANGUAGES, RUNNERS, Route, merge
from .prices import add_costs
from .providers import ClaudeClient, MockClient, OpenAIClient

HERE = Path(__file__).resolve().parent
MOCK = os.getenv("MOCK_MODELS", "") == "1"

MODELS = {
    "claude": {"answer": os.getenv("CLAUDE_ANSWER_MODEL", "claude-sonnet-5-5"),
               "translate": os.getenv("CLAUDE_TRANSLATE_MODEL", "claude-haiku-5-5")},
    "openai": {"answer": os.getenv("OPENAI_ANSWER_MODEL", "gpt-6-sol"),
               "translate": os.getenv("OPENAI_TRANSLATE_MODEL", "gpt-6-luna")},
}
KEYS = {"claude": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")


def available_providers() -> list[str]:
    return list(MODELS) if MOCK else [p for p, key in KEYS.items() if os.getenv(key)]


def make_route(provider: str, name: str) -> Route:
    models = MODELS[provider]
    if MOCK:
        return Route(name, MockClient(models["answer"], per_word_s=0.03),
                     MockClient(models["translate"], first_token_s=0.3, per_word_s=0.01))
    client = ClaudeClient if provider == "claude" else OpenAIClient
    return Route(name, client(models["answer"]), client(models["translate"]))


def make_embedder():
    if MOCK or not os.getenv("OPENAI_API_KEY"):
        return None
    from openai import AsyncOpenAI
    client = AsyncOpenAI()

    async def embed(text: str):
        response = await client.embeddings.create(model=EMBED_MODEL, input=text)
        cache.stats["embedding_tokens"] += response.usage.total_tokens
        return dense_to_vector(response.data[0].embedding)
    return embed


cache = AnswerCache(Path(os.getenv("CACHE_PATH", HERE / "data" / "cache.json")), make_embedder(),
                    threshold=float(os.getenv("CACHE_THRESHOLD", "0.9")))
app = FastAPI(title="Indic fair assistant")


def require_passcode(x_passcode: str = Header(default="")):
    expected = os.getenv("APP_PASSCODE")
    if expected and x_passcode != expected:
        raise HTTPException(status_code=401, detail="Wrong passcode")


class Ask(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    language: Literal["ta", "ml"]
    provider: Literal["claude", "openai"]
    routes: list[Literal["direct", "pivot_serial", "pivot_pipelined"]] = Field(min_length=1, max_length=3)
    use_cache: bool = True


def sse(item: dict) -> str:
    return f"data: {json.dumps(item, ensure_ascii=False)}\n\n"


@app.post("/api/ask", dependencies=[Depends(require_passcode)])
async def ask(body: Ask):
    if body.provider not in available_providers():
        raise HTTPException(status_code=400, detail=f"No API key set for {body.provider}")
    language = LANGUAGES[body.language]
    question = body.question.strip()

    async def events():
        vector = None
        if body.use_cache:
            hit, vector = await cache.lookup(question, body.language)
            if hit:
                e = hit.entry
                yield sse({"type": "cache", "level": hit.level, "similarity": round(hit.similarity, 3),
                           "lookup_ms": round(hit.lookup_ms, 2), "matched_question": e.question,
                           "answer": e.answer, "tokens_saved": e.tokens, "original_route": e.route,
                           "original_provider": e.provider})
                return
            yield sse({"type": "cache", "level": "miss"})

        primary = body.routes[0]
        runs = {r: RUNNERS[r](make_route(body.provider, r), question, language) for r in dict.fromkeys(body.routes)}
        async for item in merge(runs):
            if item["type"] == "done":
                item = add_costs(item)
            if item["type"] == "done" and item["route"] == primary and item["answer"]:
                cache.store(Entry(question=question, language=body.language, answer=item["answer"],
                                  tokens=item["tokens"], provider=body.provider, route=primary,
                                  vector=vector or await cache.vector(question)))
            yield sse(item)
        yield sse({"type": "stats", **cache.summary()})

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/suggest", dependencies=[Depends(require_passcode)])
def suggest(q: str, lang: Literal["ta", "ml"]):
    return cache.suggest(q, lang)


@app.get("/api/config", dependencies=[Depends(require_passcode)])
def config():
    return {"providers": available_providers(), "models": MODELS, "mock": MOCK,
            "cache": cache.summary(), "languages": LANGUAGES}


@app.get("/healthz")
def health():
    return {"ok": True}


@app.get("/")
def index():
    return FileResponse(HERE / "static" / "index.html")


app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
