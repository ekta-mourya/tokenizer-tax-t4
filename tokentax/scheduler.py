"""Admission control and fair queueing in front of an LLM server.

At most `max_inflight` requests run on the GPU at once; the rest wait. When a slot
frees up, the policy decides which waiting request goes next:

    fcfs         first come, first served (what vLLM does on its own)
    token-vtc    Virtual Token Counter (Sheng et al., OSDI 2024): serve the client
                 that has received the least weighted service so far
    content-vtc  the same, but a client's charge is divided by its language's token
                 ratio, so clients are charged per unit of content, not per token

A "client" is whatever the caller groups requests by; in this project it is the
language, so fairness is per language rather than per user.
"""
import asyncio
from collections import deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from enum import Enum


class Policy(str, Enum):
    FCFS = "fcfs"
    TOKEN_VTC = "token-vtc"
    CONTENT_VTC = "content-vtc"

    @property
    def keeps_counters(self) -> bool:
        return self is not Policy.FCFS


class FairScheduler:
    def __init__(
        self,
        policy: Policy | str,
        max_inflight: int,
        token_ratios: dict[str, float],
        prompt_weight: float = 1.0,
        output_weight: float = 2.0,
    ):
        self.policy = Policy(policy)
        self.max_inflight = max_inflight
        self.inflight = 0
        self.inflight_by_client: dict[str, int] = {}
        self.service_received: dict[str, float] = {}  # the VTC counters
        self._token_ratios = token_ratios
        self._prompt_weight = prompt_weight
        self._output_weight = output_weight
        self._waiting: dict[str, deque[object]] = {}
        self._arrival_order: deque[object] = deque()
        self._state_changed = asyncio.Condition()

    def charge(self, client: str, prompt_tokens: float, output_tokens: float) -> float:
        """Service a request costs its client under the current policy."""
        cost = self._prompt_weight * prompt_tokens + self._output_weight * output_tokens
        if self.policy is Policy.CONTENT_VTC:
            cost /= self._token_ratios.get(client, 1.0)
        return cost

    def queue_length(self, client: str) -> int:
        return len(self._waiting.get(client, ()))

    def clients(self) -> set[str]:
        return set(self._waiting) | set(self.service_received)

    @asynccontextmanager
    async def slot(self, client: str, prompt_tokens: float, output_tokens: float) -> AsyncIterator[None]:
        """Wait for a GPU slot, hold it for the body of the `async with`, then free it."""
        await self.acquire(client, prompt_tokens, output_tokens)
        try:
            yield
        finally:
            await self.release(client)

    async def acquire(self, client: str, prompt_tokens: float, output_tokens: float) -> None:
        ticket = object()
        async with self._state_changed:
            queue = self._waiting.setdefault(client, deque())
            if not queue and self.policy.keeps_counters:
                self._lift_counter(client)
            queue.append(ticket)
            self._arrival_order.append(ticket)

            try:
                await self._state_changed.wait_for(
                    lambda: self.inflight < self.max_inflight and self._next_ticket() is ticket
                )
            finally:
                # Leave the queue whether we got the slot or the client hung up while
                # waiting; a stale ticket at the head would block everyone behind it.
                queue.remove(ticket)
                self._arrival_order.remove(ticket)
                self._state_changed.notify_all()

            self.inflight += 1
            self.inflight_by_client[client] = self.inflight_by_client.get(client, 0) + 1
            # Charged at dispatch rather than arrival, so a live policy switch applies at once.
            self.service_received[client] = (
                self.service_received.get(client, 0.0) + self.charge(client, prompt_tokens, output_tokens)
            )

    async def release(self, client: str) -> None:
        async with self._state_changed:
            self.inflight -= 1
            self.inflight_by_client[client] -= 1
            self._state_changed.notify_all()

    async def set_policy(self, policy: Policy | str) -> None:
        async with self._state_changed:
            self.policy = Policy(policy)
            if self.policy.keeps_counters:
                # Level the field so the effect of a switch shows within seconds.
                self.service_received = {client: 0.0 for client in self.service_received}
            self._state_changed.notify_all()

    def _next_ticket(self) -> object | None:
        if self.policy is Policy.FCFS:
            return self._arrival_order[0] if self._arrival_order else None
        backlogged = [client for client, queue in self._waiting.items() if queue]
        if not backlogged:
            return None
        least_served = min(backlogged, key=lambda client: self.service_received.get(client, 0.0))
        return self._waiting[least_served][0]

    def _lift_counter(self, client: str) -> None:
        """VTC counter lift: a client returning from idle can't spend credit it banked
        while away, so it starts no lower than the least-served active client."""
        active = [
            self.service_received[other]
            for other, queue in self._waiting.items()
            if queue and other in self.service_received
        ]
        floor = min(active) if active else 0.0
        self.service_received[client] = max(self.service_received.get(client, 0.0), floor)
