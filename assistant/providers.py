"""Thin streaming clients for Claude and ChatGPT, plus a mock for offline demos and tests.

Every client exposes the same two calls:

    stream(system, prompt, max_tokens) -> async iterator of text pieces, then .usage
    complete(system, prompt, max_tokens) -> (text, Usage)

so the pipeline never needs to know which provider it is talking to.
"""
from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass
from typing import AsyncIterator, Protocol


@dataclass
class Usage:
    model: str
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens


class TextStream(Protocol):
    usage: Usage

    def __aiter__(self) -> AsyncIterator[str]: ...


class ModelClient(Protocol):
    model: str

    def stream(self, system: str, prompt: str, max_tokens: int) -> TextStream: ...

    async def complete(self, system: str, prompt: str, max_tokens: int) -> tuple[str, Usage]: ...


# --- Claude -----------------------------------------------------------------------------

class _ClaudeStream:
    def __init__(self, client, model: str, system: str, prompt: str, max_tokens: int):
        self._args = dict(model=model, system=system, max_tokens=max_tokens,
                          messages=[{"role": "user", "content": prompt}])
        self._client = client
        self.usage = Usage(model)

    async def __aiter__(self):
        async with self._client.messages.stream(**self._args) as stream:
            async for piece in stream.text_stream:
                yield piece
            final = await stream.get_final_message()
        self.usage.input_tokens = final.usage.input_tokens
        self.usage.output_tokens = final.usage.output_tokens


class ClaudeClient:
    def __init__(self, model: str, api_key: str | None = None):
        from anthropic import AsyncAnthropic
        self.model = model
        self._client = AsyncAnthropic(api_key=api_key or os.environ["ANTHROPIC_API_KEY"])

    def stream(self, system, prompt, max_tokens):
        return _ClaudeStream(self._client, self.model, system, prompt, max_tokens)

    async def complete(self, system, prompt, max_tokens):
        stream = self.stream(system, prompt, max_tokens)
        text = "".join([piece async for piece in stream])
        return text, stream.usage


# --- ChatGPT (OpenAI Responses API) ----------------------------------------------------

class _OpenAIStream:
    def __init__(self, client, model: str, system: str, prompt: str, max_tokens: int):
        self._args = dict(model=model, instructions=system, input=prompt, max_output_tokens=max_tokens)
        self._client = client
        self.usage = Usage(model)

    async def __aiter__(self):
        async with self._client.responses.stream(**self._args) as stream:
            async for event in stream:
                if event.type == "response.output_text.delta":
                    yield event.delta
            final = await stream.get_final_response()
        if final.usage:
            self.usage.input_tokens = final.usage.input_tokens
            self.usage.output_tokens = final.usage.output_tokens


class OpenAIClient:
    def __init__(self, model: str, api_key: str | None = None):
        from openai import AsyncOpenAI
        self.model = model
        self._client = AsyncOpenAI(api_key=api_key or os.environ["OPENAI_API_KEY"])

    def stream(self, system, prompt, max_tokens):
        return _OpenAIStream(self._client, self.model, system, prompt, max_tokens)

    async def complete(self, system, prompt, max_tokens):
        stream = self.stream(system, prompt, max_tokens)
        text = "".join([piece async for piece in stream])
        return text, stream.usage


# --- Mock: deterministic timing, for tests and for demoing without spending tokens ------

class _MockStream:
    def __init__(self, owner: "MockClient", system: str, prompt: str):
        self._owner, self._prompt = owner, prompt
        self._translate = "Translate" in system
        self._native_output = ("script" in system) or (self._translate and "to English" not in system)
        self.usage = Usage(owner.model)

    async def __aiter__(self):
        o = self._owner
        source = self._prompt.split("\n\n", 1)[-1]
        if self._translate:
            text = f"[{o.model}] {source}"
        else:
            text = " ".join(f"Point {i + 1} about the question." for i in range(o.sentences))
        # A token here is a word; non-Latin text is charged its tax, like a real tokenizer.
        words = text.split()
        in_tax = o.tax if any(ord(ch) > 0x0900 for ch in source) else 1.0
        # Writing in an Indic script costs ~tax tokens per English-equivalent word, in tokens and in time.
        out_tax = o.tax if self._native_output else 1.0
        await asyncio.sleep(o.first_token_s)
        for word in words:
            await asyncio.sleep(o.per_word_s * out_tax)
            yield word + " "
        self.usage.input_tokens = int(len(self._prompt.split()) * in_tax)
        self.usage.output_tokens = int(len(words) * out_tax)


class MockClient:
    """Answers in English; 'translates' by echoing. Latencies are fixed so pipeline gains are measurable."""

    def __init__(self, model: str, first_token_s: float = 0.05, per_word_s: float = 0.01,
                 sentences: int = 4, tax: float = 7.0):
        self.model = model
        self.first_token_s, self.per_word_s = first_token_s, per_word_s
        self.sentences, self.tax = sentences, tax

    def stream(self, system, prompt, max_tokens):
        return _MockStream(self, system, prompt)

    async def complete(self, system, prompt, max_tokens):
        stream = self.stream(system, prompt, max_tokens)
        text = "".join([piece async for piece in stream])
        return text.strip(), stream.usage
