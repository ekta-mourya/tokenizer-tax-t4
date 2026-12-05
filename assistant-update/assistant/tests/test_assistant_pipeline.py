import asyncio

from assistant.pipeline import Route, SentenceSplitter, merge, run_pivot_pipelined, run_pivot_serial
from assistant.providers import MockClient

QUESTION = "മഴക്കാലത്ത് വീട്ടിലെ ഈർപ്പം എങ്ങനെ കുറയ്ക്കാം?"


def route(name):
    # The answer model writes slowly and the translator has a fixed start-up cost, like a real API call.
    return Route(name, MockClient("answer", per_word_s=0.02, sentences=4),
                 MockClient("translator", first_token_s=0.15, per_word_s=0.005))


async def collect(stream):
    return [event async for event in stream]


def test_splitter_releases_whole_sentences_only():
    splitter = SentenceSplitter()
    assert splitter.feed("The monsoon brings damp air. Open the windows") == ["The monsoon brings damp air."]
    assert splitter.feed(" in the afternoon. Use") == ["Open the windows in the afternoon."]
    assert splitter.flush() == ["Use"]


def test_splitter_holds_back_fragments_too_short_to_translate_alone():
    splitter = SentenceSplitter()
    assert splitter.feed("Yes. ") == []
    assert splitter.feed("Dry clothes indoors only with a fan. ") == ["Yes. Dry clothes indoors only with a fan."]


def test_pipelined_shows_first_words_sooner_and_finishes_sooner_than_serial():
    serial = asyncio.run(collect(run_pivot_serial(route("pivot_serial"), QUESTION, "Malayalam")))[-1]
    pipelined = asyncio.run(collect(run_pivot_pipelined(route("pivot_pipelined"), QUESTION, "Malayalam")))[-1]
    assert pipelined["first_native_ms"] < 0.7 * serial["first_native_ms"]
    assert pipelined["t"] < serial["t"]


def test_pipelined_keeps_sentence_order_and_counts_every_call():
    done = asyncio.run(collect(run_pivot_pipelined(route("pivot_pipelined"), QUESTION, "Malayalam")))[-1]
    points = [int(word) for word in done["answer"].replace(".", " ").split() if word.isdigit()]
    assert points == [1, 2, 3, 4]
    stages = [u["stage"] for u in done["usage"]]
    assert stages[0] == "translate in" and "answer" in stages
    assert sum(s.startswith("translate ") and s != "translate in" for s in stages) == 4
    assert done["tokens"] == sum(u["input"] + u["output"] for u in done["usage"])


def test_merge_runs_routes_side_by_side_and_reports_failures():
    async def broken():
        raise RuntimeError("model unavailable")
        yield  # pragma: no cover

    streams = {"pivot_serial": run_pivot_serial(route("pivot_serial"), QUESTION, "Malayalam"), "direct": broken()}
    events = asyncio.run(collect(merge(streams)))
    assert any(e["type"] == "done" and e["route"] == "pivot_serial" for e in events)
    assert {"type": "error", "route": "direct", "message": "model unavailable"} in events
