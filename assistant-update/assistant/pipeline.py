"""Three ways to answer a Tamil or Malayalam question, each reported as a stream of timed events.

direct           the answer model reads and writes the user's language (pays the tax on every token)
pivot_serial     translate in -> answer in English -> translate the whole answer back, one after another
pivot_pipelined  same three stages, overlapped: each English sentence is translated as soon as it is
                 finished, up to MAX_PARALLEL translations at once, and shown in order
"""
from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass, field
from typing import AsyncIterator

from .providers import ModelClient, Usage

LANGUAGES = {"ta": "Tamil", "ml": "Malayalam"}
MAX_SENTENCES = 6
MAX_PARALLEL = 4
SENTENCE_END = re.compile(r"(?<=[.!?।])\s+")
MIN_SENTENCE_CHARS = 20


def answer_system(language: str) -> str:
    return (f"Answer the user's question accurately and helpfully in {language}, written in {language} script, "
            f"in at most {MAX_SENTENCES} sentences. Plain text, no markdown or lists.")


ANSWER_SYSTEM_EN = (f"Answer the user's question accurately and helpfully in English, in at most {MAX_SENTENCES} "
                    "sentences. Plain text, no markdown or lists.")


def translate_system(source: str, target: str) -> str:
    return (f"Translate the user's text from {source} to {target}. Keep names, numbers and meaning exact. "
            "Output only the translation, nothing else.")


@dataclass
class Route:
    """One way of answering, with the two models it may use."""
    name: str
    answer: ModelClient
    translator: ModelClient


@dataclass
class Run:
    route: str
    started: float = field(default_factory=time.perf_counter)
    first_native_at: float | None = None
    usages: list[tuple[str, Usage]] = field(default_factory=list)
    native_text: list[str] = field(default_factory=list)

    def ms(self) -> int:
        return round((time.perf_counter() - self.started) * 1000)

    def event(self, kind: str, **data) -> dict:
        return {"type": kind, "route": self.route, "t": self.ms(), **data}

    def emit_native(self, text: str) -> dict:
        if self.first_native_at is None:
            self.first_native_at = time.perf_counter()
        self.native_text.append(text)
        return self.event("native", text=text)

    def summary(self) -> dict:
        first = self.first_native_at
        return self.event(
            "done",
            first_native_ms=None if first is None else round((first - self.started) * 1000),
            answer="".join(self.native_text).strip(),
            usage=[{"stage": stage, "model": u.model, "input": u.input_tokens, "output": u.output_tokens}
                   for stage, u in self.usages],
            tokens=sum(u.total for _, u in self.usages),
        )


class SentenceSplitter:
    """Collects streamed text and releases whole sentences."""

    def __init__(self):
        self._buffer = ""

    def feed(self, piece: str) -> list[str]:
        self._buffer += piece
        parts = SENTENCE_END.split(self._buffer)
        complete, self._buffer = parts[:-1], parts[-1]
        return self._merge_short(complete)

    def flush(self) -> list[str]:
        rest, self._buffer = self._buffer.strip(), ""
        return [rest] if rest else []

    def _merge_short(self, sentences: list[str]) -> list[str]:
        merged: list[str] = []
        for sentence in sentences:
            if merged and len(merged[-1]) < MIN_SENTENCE_CHARS:
                merged[-1] += " " + sentence
            else:
                merged.append(sentence)
        if merged and len(merged[-1]) < MIN_SENTENCE_CHARS:   # too short to send alone: keep buffering
            self._buffer = merged.pop() + " " + self._buffer
        return merged


async def run_direct(route: Route, question: str, language: str) -> AsyncIterator[dict]:
    run = Run(route.name)
    yield run.event("stage", stage="answer", state="start", model=route.answer.model)
    stream = route.answer.stream(answer_system(language), question, max_tokens=4000)
    async for piece in stream:
        yield run.emit_native(piece)
    run.usages.append(("answer", stream.usage))
    yield run.event("stage", stage="answer", state="end")
    yield run.summary()


async def _translate_in(run: Run, route: Route, question: str, language: str):
    english, usage = await route.translator.complete(translate_system(language, "English"), question, 1000)
    run.usages.append(("translate in", usage))
    return english.strip()


async def run_pivot_serial(route: Route, question: str, language: str) -> AsyncIterator[dict]:
    run = Run(route.name)
    yield run.event("stage", stage="translate in", state="start", model=route.translator.model)
    english_q = await _translate_in(run, route, question, language)
    yield run.event("stage", stage="translate in", state="end", english=english_q)

    yield run.event("stage", stage="answer", state="start", model=route.answer.model)
    stream = route.answer.stream(ANSWER_SYSTEM_EN, english_q, max_tokens=1200)
    english_answer = "".join([piece async for piece in stream])
    run.usages.append(("answer", stream.usage))
    yield run.event("stage", stage="answer", state="end", english=english_answer)

    yield run.event("stage", stage="translate out", state="start", model=route.translator.model)
    native, usage = await route.translator.complete(translate_system("English", language), english_answer, 4000)
    run.usages.append(("translate out", usage))
    yield run.emit_native(native)
    yield run.event("stage", stage="translate out", state="end")
    yield run.summary()


async def run_pivot_pipelined(route: Route, question: str, language: str) -> AsyncIterator[dict]:
    run = Run(route.name)
    yield run.event("stage", stage="translate in", state="start", model=route.translator.model)
    english_q = await _translate_in(run, route, question, language)
    yield run.event("stage", stage="translate in", state="end", english=english_q)

    # Stage 2 produces sentences; stage 3 translates them concurrently; results are shown in order.
    pending: asyncio.Queue[asyncio.Task | None] = asyncio.Queue()
    slots = asyncio.Semaphore(MAX_PARALLEL)
    events: asyncio.Queue[dict] = asyncio.Queue()

    async def translate_sentence(index: int, sentence: str) -> str:
        async with slots:
            await events.put(run.event("stage", stage=f"translate {index + 1}", state="start"))
            native, usage = await route.translator.complete(translate_system("English", language), sentence, 800)
            run.usages.append((f"translate {index + 1}", usage))
            await events.put(run.event("stage", stage=f"translate {index + 1}", state="end"))
            return native.strip()

    async def produce():
        await events.put(run.event("stage", stage="answer", state="start", model=route.answer.model))
        splitter, count, english = SentenceSplitter(), 0, []
        stream = route.answer.stream(ANSWER_SYSTEM_EN, english_q, max_tokens=1200)
        async for piece in stream:
            english.append(piece)
            for sentence in splitter.feed(piece):
                await pending.put(asyncio.create_task(translate_sentence(count, sentence)))
                count += 1
        for sentence in splitter.flush():
            await pending.put(asyncio.create_task(translate_sentence(count, sentence)))
            count += 1
        run.usages.append(("answer", stream.usage))
        await events.put(run.event("stage", stage="answer", state="end", english="".join(english)))
        await pending.put(None)

    async def consume():
        while (task := await pending.get()) is not None:
            native = await task
            await events.put(run.emit_native(native + " "))
        await events.put(None)

    workers = [asyncio.create_task(produce()), asyncio.create_task(consume())]
    try:
        while (item := await events.get()) is not None:
            yield item
        await asyncio.gather(*workers)
    finally:
        for worker in workers:
            worker.cancel()
    yield run.summary()


RUNNERS = {"direct": run_direct, "pivot_serial": run_pivot_serial, "pivot_pipelined": run_pivot_pipelined}


async def merge(streams: dict[str, AsyncIterator[dict]]) -> AsyncIterator[dict]:
    """Run several routes at once and interleave their events as they happen."""
    queue: asyncio.Queue = asyncio.Queue()
    done_marker = object()

    async def drain(route, stream):
        try:
            async for item in stream:
                await queue.put(item)
        except Exception as error:   # report a failed route without stopping the others
            await queue.put({"type": "error", "route": route, "message": str(error)[:300]})
        finally:
            await queue.put(done_marker)

    tasks = [asyncio.create_task(drain(route, s)) for route, s in streams.items()]
    remaining = len(tasks)
    try:
        while remaining:
            item = await queue.get()
            if item is done_marker:
                remaining -= 1
            else:
                yield item
    finally:
        for task in tasks:
            task.cancel()
