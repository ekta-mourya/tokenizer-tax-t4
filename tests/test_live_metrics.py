from tokentax.live_metrics import LiveMetrics


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_content_throughput_divides_by_token_ratio():
    clock = FakeClock()
    metrics = LiveMetrics({"mal_Mlym": 4.0}, window_s=10, clock=clock)
    metrics.record("mal_Mlym", output_tokens=400, time_to_first_token=0.5)
    snapshot = metrics.snapshot()["mal_Mlym"]
    assert snapshot["tok_s"] == 40.0
    assert snapshot["content_tok_s"] == 10.0
    assert snapshot["ttft_p95"] == 0.5


def test_old_requests_leave_the_window_but_still_count_as_completed():
    clock = FakeClock()
    metrics = LiveMetrics({}, window_s=10, clock=clock)
    metrics.record("eng_Latn", output_tokens=100, time_to_first_token=None)
    clock.now += 11
    snapshot = metrics.snapshot()["eng_Latn"]
    assert snapshot["tok_s"] == 0
    assert snapshot["ttft_p95"] is None
    assert snapshot["completed"] == 1
