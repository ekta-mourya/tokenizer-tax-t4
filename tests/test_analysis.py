import numpy as np
import pandas as pd
import pytest

from analyze import (capacity_table, percent_change, recompute_throughput, recount_run, superlinearity_slopes,
                     tokens_inside_window)
from analyze_gateway import h3_report, policy_summary


def test_tokens_are_spread_over_generation_and_clipped_to_the_window():
    # Generates 100 tokens between t=11 (first token) and t=21; window is 10..16.
    requests = pd.DataFrame({"t_send": [10.0], "ttft": [1.0], "e2e": [11.0], "output_tokens": [100]})
    assert tokens_inside_window(requests, 10.0, 16.0).iloc[0] == pytest.approx(50.0)


def test_recount_uses_window_tokens_and_content_ratio():
    requests = pd.DataFrame({
        "lang": ["mal"] * 6, "ok": [1] * 6, "t_send": [0.0, 1, 2, 3, 4, 5],
        "ttft": [0.5] * 6, "tpot": [0.05] * 6, "e2e": [1.0] * 6, "output_tokens": [70] * 6,
    })
    summary = pd.DataFrame({"run_id": ["r"], "lang": ["mal"], "ratio": [7.0]})
    row = recount_run(summary, requests, warmup_s=0.0, duration_s=10.0).iloc[0]
    assert row["out_tok_s"] == pytest.approx(42.0)
    assert row["content_tok_s"] == pytest.approx(6.0)
    assert row["ttft_p95"] == pytest.approx(0.5)


def baseline(cost_exponent: float) -> pd.DataFrame:
    """Synthetic A0 runs where cost grows as token_ratio ** cost_exponent."""
    ratios = {"eng_Latn": 1.0, "hin_Deva": 4.4, "ben_Beng": 5.0, "tam_Taml": 6.1, "mal_Mlym": 7.2}
    return pd.DataFrame([
        {"lang": lang, "ratio": ratio, "conc": 64, "content_tok_s": 1000 / ratio ** cost_exponent,
         "ttft_p95": 1.0, "tpot_p95": 0.05}
        for lang, ratio in ratios.items()
    ])


@pytest.mark.parametrize("exponent", [1.0, 1.5])
def test_h1_slope_recovers_the_cost_exponent(exponent):
    (users, slope, low, high), = superlinearity_slopes(baseline(exponent))
    assert users == 64
    assert slope == pytest.approx(exponent)


def test_capacity_cost_multiplier_is_relative_to_english():
    table = capacity_table(baseline(1.0), slo_ttft=2.0, slo_tpot=0.1).set_index("lang")
    assert table.loc["mal_Mlym", "cost_multiplier"] == pytest.approx(7.2, abs=0.01)
    assert table.loc["mal_Mlym", "max_conc_within_slo"] == 64


def test_percent_change():
    assert percent_change(150, 100) == 50.0
    assert percent_change(1, 0) is None
    assert percent_change(1, np.nan) is None


def gateway_runs(fcfs, token_vtc, content_vtc) -> pd.DataFrame:
    rows = []
    for approach, served in [("A5-fcfs", fcfs), ("A5-token-vtc", token_vtc), ("A5-content-vtc", content_vtc)]:
        rows += [{"approach": approach, "lang": f"l{i}", "content_tok_s": v} for i, v in enumerate(served)]
    return pd.DataFrame(rows)


def test_h3_supported_when_content_vtc_is_fairest_within_the_bar():
    runs = gateway_runs(fcfs=[50, 10, 10], token_vtc=[60, 5, 5], content_vtc=[22, 22, 22])
    assert "H3 supported" in h3_report(policy_summary(runs), max_loss_pct=10)


def test_h3_rejected_when_throughput_loss_is_too_large():
    runs = gateway_runs(fcfs=[150, 10, 10], token_vtc=[60, 5, 5], content_vtc=[12, 12, 12])
    report = h3_report(policy_summary(runs), max_loss_pct=10)
    assert "H3 not supported" in report


def test_runs_without_raw_data_reuse_their_saved_recount(tmp_path):
    summary = pd.DataFrame({"run_id": ["r1"], "lang": ["mal"], "ratio": [7.0], "content_tok_s": [99.0]})
    saved = summary.assign(content_tok_s=6.0)  # what an earlier run of analyze.py recounted
    saved.to_csv(tmp_path / "summary_windowed.csv", index=False)
    assert recompute_throughput(tmp_path, summary)["content_tok_s"].tolist() == [6.0]


def test_runs_with_no_data_at_all_keep_their_send_time_numbers(tmp_path):
    summary = pd.DataFrame({"run_id": ["r1"], "lang": ["mal"], "ratio": [7.0], "content_tok_s": [99.0]})
    assert recompute_throughput(tmp_path, summary)["content_tok_s"].tolist() == [99.0]
