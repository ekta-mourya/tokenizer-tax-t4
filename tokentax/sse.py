"""Decoding of OpenAI-style server-sent events (streaming /v1/completions)."""
import json


class SseDecoder:
    """Turns raw stream bytes into parsed JSON events.

    Network chunks don't line up with event boundaries, so partial events are
    buffered until their terminating blank line arrives.
    """

    def __init__(self):
        self._buffer = b""
        self.finished = False

    def feed(self, chunk: bytes) -> list[dict]:
        self._buffer += chunk
        events = []
        while b"\n\n" in self._buffer:
            raw_event, self._buffer = self._buffer.split(b"\n\n", 1)
            for line in raw_event.splitlines():
                if not line.startswith(b"data:"):
                    continue
                data = line[len(b"data:"):].strip()
                if data == b"[DONE]":
                    self.finished = True
                    continue
                try:
                    events.append(json.loads(data))
                except ValueError:
                    pass  # a malformed event shouldn't break the stream
        return events


def has_text(event: dict) -> bool:
    choices = event.get("choices") or []
    return bool(choices and choices[0].get("text"))
