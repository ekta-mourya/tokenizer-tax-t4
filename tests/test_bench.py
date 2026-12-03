from collections import Counter

from bench import (PromptBuilder, RequestResult, assign_languages_to_users, parse_metrics, parse_mix,
                   preemptions_during, summarize_language)


def test_parse_mix():
    assert parse_mix("eng_Latn:6, mal_Mlym:1") == [("eng_Latn", 6.0), ("mal_Mlym", 1.0)]


def test_users_are_split_by_mix_weights():
    mix = parse_mix("eng_Latn:6,hin_Deva:1,ben_Beng:1,tam_Taml:1,mal_Mlym:1")
    users = Counter(assign_languages_to_users(mix, 50))
    assert users == {"eng_Latn": 30, "hin_Deva": 5, "ben_Beng": 5, "tam_Taml": 5, "mal_Mlym": 5}


def test_every_user_gets_a_language_even_when_rounding_falls_short():
    assert len(assign_languages_to_users(parse_mix("a:1,b:1,c:1"), 8)) == 8


def test_prompts_are_content_matched_across_languages():
    sentences = {"eng": [f"e{i}" for i in range(20)], "mal": [f"m{i}" for i in range(20)]}
    builder = PromptBuilder(sentences, {"eng": 1.0, "mal": 7.0}, sentences_per_prompt=2,
                            english_output_tokens=100, shared_prefix="", seed=0)
    english_prompt, english_tokens = builder.build(3, "eng")
    malayalam_prompt, malayalam_tokens = builder.build(3, "mal")
    assert english_prompt.split()[-1][1:] == malayalam_prompt.split()[-1][1:]  # same sentence IDs
    assert (english_tokens, malayalam_tokens) == (100, 700)


def test_parse_metrics_sums_label_sets():
    text = ('vllm:num_requests_running{model="a"} 2\n'
            'vllm:num_requests_running{model="b"} 3\n'
            'vllm:something_else 9\n')
    assert parse_metrics(text)["vllm:num_requests_running"] == 5


def test_preemptions_are_the_counter_increase():
    samples = [{"t": 0, "vllm:num_preemptions_total": 4.0}, {"t": 1, "vllm:num_preemptions_total": 9.0}]
    assert preemptions_during(samples) == 5.0
    assert preemptions_during([{"t": 0}]) is None


def test_summary_counts_only_requests_sent_inside_the_window():
    results = [
        RequestResult("mal", 0, sent_at=5.0, ttft=1.0, tpot=0.1, e2e=2.0, output_tokens=700),   # warm-up
        RequestResult("mal", 0, sent_at=15.0, ttft=1.0, tpot=0.1, e2e=2.0, output_tokens=700),
        RequestResult("mal", 1, sent_at=16.0, ok=False, error="boom"),
    ]
    row = summarize_language("mal", results, window=(10.0, 20.0), duration_s=10.0, token_ratio=7.0,
                             window_samples=[])
    assert (row["n_ok"], row["n_err"]) == (1, 1)
    assert row["out_tok_s"] == 70.0
    assert row["content_tok_s"] == 10.0
