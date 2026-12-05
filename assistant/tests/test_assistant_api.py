import asyncio
import importlib
import json

import pytest
from fastapi.testclient import TestClient

from assistant.cache import AnswerCache, Entry, normalise, trigram_vector

QUESTION = "மழைக்காலத்தில் வீட்டில் ஈரப்பதத்தை எப்படி குறைப்பது?"


def entry(question, tokens=900):
    return Entry(question=question, language="ta", answer="பதில்", tokens=tokens, provider="claude",
                 route="pivot_pipelined", vector=trigram_vector(question))


def test_normalise_ignores_case_spacing_punctuation_and_joiners():
    assert normalise("  Hello‌  World?! ") == normalise("hello world")


def test_exact_then_near_then_miss(tmp_path):
    cache = AnswerCache(tmp_path / "c.json", threshold=0.8)
    cache.store(entry(QUESTION))
    hit, _ = asyncio.run(cache.lookup(QUESTION + "  ", "ta"))
    assert hit.level == "exact" and hit.entry.tokens == 900
    hit, _ = asyncio.run(cache.lookup("மழைக்காலத்தில் வீட்டில் ஈரப்பதத்தை எப்படிக் குறைப்பது", "ta"))
    assert hit.level == "near" and hit.similarity >= 0.8
    hit, _ = asyncio.run(cache.lookup("இந்தியாவின் தலைநகரம் எது?", "ta"))
    assert hit is None
    assert cache.summary()["tokens_saved"] == 1800


def test_cache_survives_restart_and_never_matches_another_language(tmp_path):
    AnswerCache(tmp_path / "c.json").store(entry(QUESTION))
    reloaded = AnswerCache(tmp_path / "c.json")
    assert asyncio.run(reloaded.lookup(QUESTION, "ta"))[0] is not None
    assert asyncio.run(reloaded.lookup(QUESTION, "ml"))[0] is None


def test_suggest_ranks_past_questions_that_start_with_what_is_typed(tmp_path):
    cache = AnswerCache(None)
    cache.store(entry(QUESTION))
    cache.store(entry("இந்தியாவின் தலைநகரம் எது?"))
    assert cache.suggest("மழைக்கால", "ta")[0]["question"] == QUESTION


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("MOCK_MODELS", "1")
    monkeypatch.setenv("APP_PASSCODE", "class")
    monkeypatch.setenv("CACHE_PATH", str(tmp_path / "cache.json"))
    import assistant.main
    return TestClient(importlib.reload(assistant.main).app)


def events(response):
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]


def test_passcode_is_required(client):
    assert client.get("/api/config").status_code == 401
    assert client.get("/api/config", headers={"x-passcode": "class"}).json()["mock"] is True


def test_second_ask_is_served_by_the_cache_with_zero_tokens(client):
    body = {"question": QUESTION, "language": "ta", "provider": "claude", "routes": ["pivot_pipelined"]}
    first = events(client.post("/api/ask", json=body, headers={"x-passcode": "class"}))
    assert first[0] == {"type": "cache", "level": "miss"}
    done = next(e for e in first if e["type"] == "done")
    assert done["tokens"] > 0

    second = events(client.post("/api/ask", json=body, headers={"x-passcode": "class"}))
    assert len(second) == 1 and second[0]["level"] == "exact"
    assert second[0]["tokens_saved"] == done["tokens"] and second[0]["answer"] == done["answer"]


def test_compare_runs_all_three_routes(client):
    body = {"question": QUESTION, "language": "ta", "provider": "openai",
            "routes": ["direct", "pivot_serial", "pivot_pipelined"], "use_cache": False}
    done = {e["route"] for e in events(client.post("/api/ask", json=body, headers={"x-passcode": "class"}))
            if e["type"] == "done"}
    assert done == {"direct", "pivot_serial", "pivot_pipelined"}


def test_done_events_carry_dollar_cost_and_token_split(client):
    body = {"question": QUESTION, "language": "ta", "provider": "openai", "routes": ["direct", "pivot_pipelined"],
            "use_cache": False}
    done = {e["route"]: e for e in events(client.post("/api/ask", json=body, headers={"x-passcode": "class"}))
            if e["type"] == "done"}
    for event in done.values():
        assert event["cost_usd"] > 0
        assert sum(event["tokens_by_role"].values()) == event["tokens"]
    assert done["direct"]["tokens_by_role"]["translator"] == 0
    # The point of the route: far fewer tokens on the expensive model.
    assert done["pivot_pipelined"]["tokens_by_role"]["answer_model"] < done["direct"]["tokens_by_role"]["answer_model"]
