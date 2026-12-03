from tokentax.sse import SseDecoder, has_text


def test_events_split_across_chunks_are_reassembled():
    decoder = SseDecoder()
    assert decoder.feed(b'data: {"choices": [{"te') == []
    events = decoder.feed(b'xt": "hi"}]}\n\ndata: {"usage": {"completion_tokens": 3}}\n\n')
    assert has_text(events[0])
    assert events[1]["usage"]["completion_tokens"] == 3


def test_done_marker_finishes_the_stream():
    decoder = SseDecoder()
    assert decoder.feed(b"data: [DONE]\n\n") == []
    assert decoder.finished


def test_malformed_events_are_skipped():
    assert SseDecoder().feed(b"data: {not json}\n\ndata: {\"ok\": 1}\n\n") == [{"ok": 1}]


def test_empty_text_is_not_a_token():
    assert not has_text({"choices": [{"text": ""}]})
    assert not has_text({"usage": {}})
