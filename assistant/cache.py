"""Server-side answer cache: the second level of the memory hierarchy (the browser keeps the first).

lookup() tries an exact match on the normalised question, then a near match by vector similarity.
Vectors come from OpenAI embeddings when a key is set, otherwise from character trigrams (free and
local, good for re-dictated or re-typed questions, not for paraphrases).
"""
from __future__ import annotations

import json
import math
import re
import threading
import time
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Awaitable

Vector = dict[str, float]


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFC", text).casefold()
    text = re.sub(r"[\s‌‍]+", " ", text)          # whitespace and zero-width joiners
    return re.sub(r"[?.!,;:।\"'“”‘’()]", "", text).strip()


def trigram_vector(text: str) -> Vector:
    padded = f"  {normalise(text)}  "
    counts = Counter(padded[i:i + 3] for i in range(len(padded) - 2))
    norm = math.sqrt(sum(c * c for c in counts.values())) or 1.0
    return {gram: c / norm for gram, c in counts.items()}


def dense_to_vector(values: list[float]) -> Vector:
    norm = math.sqrt(sum(v * v for v in values)) or 1.0
    return {str(i): v / norm for i, v in enumerate(values)}


def cosine(a: Vector, b: Vector) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(value * b.get(key, 0.0) for key, value in a.items())


@dataclass
class Entry:
    question: str
    language: str
    answer: str
    tokens: int            # tokens the original model call spent: what a hit saves
    provider: str
    route: str
    vector: Vector = field(repr=False)
    created: float = field(default_factory=time.time)
    hits: int = 0


@dataclass
class Hit:
    entry: Entry
    level: str             # "exact" or "near"
    similarity: float
    lookup_ms: float


class AnswerCache:
    def __init__(self, path: Path | None, embed: Callable[[str], Awaitable[Vector]] | None = None,
                 threshold: float = 0.9):
        self.path = path
        self.threshold = threshold
        self._embed = embed
        self._entries: list[Entry] = []
        self._by_key: dict[tuple[str, str], Entry] = {}
        self._lock = threading.Lock()
        self.stats = Counter()
        self._load()

    @property
    def method(self) -> str:
        return "embeddings" if self._embed else "trigrams"

    async def vector(self, text: str) -> Vector:
        return await self._embed(text) if self._embed else trigram_vector(text)

    async def lookup(self, question: str, language: str) -> tuple[Hit | None, Vector | None]:
        start = time.perf_counter()
        key = (language, normalise(question))
        if entry := self._by_key.get(key):
            return self._hit(entry, "exact", 1.0, start), None
        vec = await self.vector(question)
        best, best_score = None, 0.0
        for entry in self._entries:
            if entry.language == language and (score := cosine(vec, entry.vector)) > best_score:
                best, best_score = entry, score
        if best and best_score >= self.threshold:
            return self._hit(best, "near", best_score, start), vec
        self.stats["miss"] += 1
        return None, vec

    def _hit(self, entry: Entry, level: str, similarity: float, start: float) -> Hit:
        entry.hits += 1
        self.stats[level] += 1
        self.stats["tokens_saved"] += entry.tokens
        return Hit(entry, level, similarity, (time.perf_counter() - start) * 1000)

    def store(self, entry: Entry) -> None:
        with self._lock:
            key = (entry.language, normalise(entry.question))
            if key in self._by_key:
                return
            self._entries.append(entry)
            self._by_key[key] = entry
            self._save()

    def suggest(self, prefix: str, language: str, limit: int = 5) -> list[dict]:
        """Past questions that look like what is being typed: free, no model call."""
        if len(normalise(prefix)) < 2:
            return []
        typed = trigram_vector(prefix)
        norm_prefix = normalise(prefix)
        scored = []
        for entry in self._entries:
            if entry.language != language:
                continue
            score = cosine(typed, trigram_vector(entry.question))
            if normalise(entry.question).startswith(norm_prefix):
                score += 1.0
            scored.append((score, entry))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [{"question": e.question, "score": round(s, 2)} for s, e in scored[:limit] if s > 0.2]

    def summary(self) -> dict:
        return {"entries": len(self._entries), "method": self.method, "threshold": self.threshold,
                **{k: self.stats[k] for k in ("exact", "near", "miss", "tokens_saved")}}

    def _load(self) -> None:
        if self.path and self.path.exists():
            for raw in json.loads(self.path.read_text("utf-8")):
                entry = Entry(**raw)
                self._entries.append(entry)
                self._by_key[(entry.language, normalise(entry.question))] = entry

    def _save(self) -> None:
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps([asdict(e) for e in self._entries], ensure_ascii=False), "utf-8")
