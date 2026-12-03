"""Rolling per-language metrics for the gateway's live dashboard."""
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

from tokentax.stats import percentile


@dataclass(frozen=True)
class CompletedRequest:
    finished_at: float
    output_tokens: int
    time_to_first_token: float | None


class LiveMetrics:
    """Throughput and latency per language over the last `window_s` seconds.

    `clock` is injectable so tests can control time.
    """

    def __init__(self, token_ratios: dict[str, float], window_s: float = 20.0,
                 clock: Callable[[], float] = time.time):
        self.window_s = window_s
        self._token_ratios = token_ratios
        self._clock = clock
        self._recent: dict[str, deque[CompletedRequest]] = {}
        self._completed_total: dict[str, int] = {}

    def record(self, language: str, output_tokens: int, time_to_first_token: float | None) -> None:
        self._recent.setdefault(language, deque()).append(
            CompletedRequest(self._clock(), output_tokens, time_to_first_token)
        )
        self._completed_total[language] = self._completed_total.get(language, 0) + 1

    def snapshot(self) -> dict[str, dict]:
        now = self._clock()
        summary = {}
        for language, recent in self._recent.items():
            while recent and recent[0].finished_at < now - self.window_s:
                recent.popleft()
            ratio = self._token_ratios.get(language, 1.0)
            tokens = sum(r.output_tokens for r in recent)
            ttft_p95 = percentile(
                (r.time_to_first_token for r in recent if r.time_to_first_token is not None), 0.95
            )
            summary[language] = {
                "ratio": ratio,
                "req_s": round(len(recent) / self.window_s, 3),
                "tok_s": round(tokens / self.window_s, 1),
                "content_tok_s": round(tokens / ratio / self.window_s, 1),
                "ttft_p95": round(ttft_p95, 3) if ttft_p95 is not None else None,
                "completed": self._completed_total[language],
            }
        return summary
