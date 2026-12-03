import asyncio
from collections import Counter

import pytest

from tokentax.scheduler import FairScheduler, Policy

# English is cheap, Malayalam takes 7x the tokens for the same content.
RATIOS = {"eng": 1.0, "mal": 7.0}
CONTENT_PER_REQUEST = 100  # English-equivalent output tokens


async def dispatch_order(policy: Policy, requests_per_language: int = 40) -> list[str]:
    """Flood a one-slot scheduler with both languages and record who gets served."""
    scheduler = FairScheduler(policy, max_inflight=1, token_ratios=RATIOS, prompt_weight=0, output_weight=1)
    served = []

    async def one_request(language: str) -> None:
        async with scheduler.slot(language, 0, CONTENT_PER_REQUEST * RATIOS[language]):
            served.append(language)
            await asyncio.sleep(0)

    await asyncio.gather(*(one_request(language)
                           for _ in range(requests_per_language)
                           for language in RATIOS))
    return served


def first_half(order: list[str]) -> Counter:
    return Counter(order[: len(order) // 2])


def test_fcfs_serves_in_arrival_order():
    order = asyncio.run(dispatch_order(Policy.FCFS))
    assert order[:4] == ["eng", "mal", "eng", "mal"]


def test_token_vtc_favours_the_language_with_cheap_tokens():
    served = first_half(asyncio.run(dispatch_order(Policy.TOKEN_VTC)))
    assert served["eng"] > 4 * served["mal"]


def test_content_vtc_serves_languages_equally():
    served = first_half(asyncio.run(dispatch_order(Policy.CONTENT_VTC)))
    assert abs(served["eng"] - served["mal"]) <= 1


def test_never_more_than_max_inflight_on_the_gpu():
    async def scenario():
        scheduler = FairScheduler(Policy.CONTENT_VTC, max_inflight=3, token_ratios=RATIOS)
        peak = 0

        async def one_request(language):
            nonlocal peak
            async with scheduler.slot(language, 10, 10):
                peak = max(peak, scheduler.inflight)
                await asyncio.sleep(0.001)

        await asyncio.gather(*(one_request(language) for language in ["eng", "mal"] * 10))
        return peak, scheduler.inflight

    peak, after = asyncio.run(scenario())
    assert peak == 3
    assert after == 0


def test_content_vtc_charges_per_unit_of_content():
    scheduler = FairScheduler(Policy.CONTENT_VTC, 1, RATIOS, prompt_weight=1, output_weight=2)
    english = scheduler.charge("eng", prompt_tokens=10, output_tokens=100)
    malayalam = scheduler.charge("mal", prompt_tokens=70, output_tokens=700)
    assert english == pytest.approx(malayalam)


def test_returning_client_cannot_spend_credit_banked_while_idle():
    async def scenario():
        scheduler = FairScheduler(Policy.TOKEN_VTC, max_inflight=1, token_ratios=RATIOS)
        await scheduler.acquire("other", 0, 0)  # occupy the only slot so everyone else queues
        scheduler.service_received.update({"eng": 0.0, "mal": 500.0})
        waiting = [asyncio.create_task(scheduler.acquire("mal", 0, 0))]
        await asyncio.sleep(0)
        waiting.append(asyncio.create_task(scheduler.acquire("eng", 0, 0)))  # eng returns from idle
        await asyncio.sleep(0)
        lifted = scheduler.service_received["eng"]
        for task in waiting:
            task.cancel()
        return lifted

    # eng starts level with the least-served active client instead of far behind it.
    assert asyncio.run(scenario()) == 500.0


def test_switching_policy_resets_counters():
    async def scenario():
        scheduler = FairScheduler(Policy.TOKEN_VTC, 1, RATIOS)
        scheduler.service_received = {"eng": 900.0, "mal": 10.0}
        await scheduler.set_policy("content-vtc")
        return scheduler

    scheduler = asyncio.run(scenario())
    assert scheduler.policy is Policy.CONTENT_VTC
    assert scheduler.service_received == {"eng": 0.0, "mal": 0.0}


def test_unknown_policy_is_rejected():
    with pytest.raises(ValueError):
        FairScheduler("round-robin", 1, RATIOS)


def test_a_client_that_hangs_up_while_queued_does_not_block_the_queue():
    async def scenario():
        scheduler = FairScheduler(Policy.FCFS, max_inflight=1, token_ratios=RATIOS)
        await scheduler.acquire("eng", 0, 0)
        gave_up = asyncio.create_task(scheduler.acquire("mal", 0, 0))
        await asyncio.sleep(0)
        patient = asyncio.create_task(scheduler.acquire("eng", 0, 0))
        await asyncio.sleep(0)
        gave_up.cancel()
        await asyncio.sleep(0)
        await scheduler.release("eng")
        await asyncio.wait_for(patient, timeout=1)
        return scheduler.queue_length("mal")

    assert asyncio.run(scenario()) == 0
