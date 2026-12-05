"""Turn results/summary.csv into the report's tables and figures.

Writes to results/:
    summary_windowed.csv   summary with throughput recounted inside the measured window; commit it,
                           since it lets the analysis run without the raw data in results/runs/
    capacity.csv           most users within the SLO and peak content throughput, per language
    h1.txt                 H1: slope of log(cost multiplier) on log(token ratio), per load level
    h2.txt                 H2: English latency alone vs sharing the GPU with Malayalam
    master_table.csv       every approach against the A0 baseline at the same setting

and to figures/: fig1 token ratio, fig2 latency, fig3 throughput, fig4 H1 slope, fig5 roofline.

Usage:
    python analyze.py [--slo-ttft 2.0] [--slo-tpot 0.1] [--params 1.54e9]
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display on Colab or CI
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tokentax.languages import ENGLISH, LANGUAGES, PLOT_COLORS, display_name

# NVIDIA T4 datasheet figures, used for the roofline.
T4_PEAK_FP16_FLOPS = 65e12
T4_MEMORY_BANDWIDTH = 320e9  # bytes/s

RUN_SETTING = ["approach", "tag", "model", "server_flags", "mix", "conc", "lang", "ratio"]
NUMERIC_COLUMNS = [
    "req_s", "out_tok_s", "content_tok_s", "ttft_p50", "ttft_p95", "tpot_p50", "tpot_p95",
    "e2e_p95", "prompt_tok_mean", "out_tok_mean", "kv_usage_mean", "kv_usage_max",
    "running_mean", "waiting_mean", "preemptions", "n_ok", "n_err",
]
LATENCY_COLUMNS = [("ttft_p50", "ttft", 50), ("ttft_p95", "ttft", 95), ("tpot_p50", "tpot", 50),
                   ("tpot_p95", "tpot", 95), ("e2e_p95", "e2e", 95)]
MIN_REQUESTS_FOR_LATENCY = 5
WINDOWED_SUMMARY = "summary_windowed.csv"


# ---------------------------------------------------------------- windowed throughput

def tokens_inside_window(requests: pd.DataFrame, window_start: float, window_end: float) -> pd.Series:
    """Output tokens each request generated inside the window.

    A request's tokens are spread evenly between its first and last token. Counting
    by send time instead gives step artefacts when one request lasts about as long
    as the window, which is exactly what happens for Malayalam at high load.
    """
    first_token_at = requests["t_send"] + requests["ttft"]
    finished_at = requests["t_send"] + requests["e2e"]
    generation_time = (finished_at - first_token_at).clip(lower=1e-9)
    overlap = (np.minimum(finished_at, window_end) - np.maximum(first_token_at, window_start)).clip(lower=0)
    return requests["output_tokens"] * overlap / generation_time


def recount_run(summary_rows: pd.DataFrame, requests: pd.DataFrame, warmup_s: float,
                duration_s: float) -> pd.DataFrame:
    """Recompute throughput and latency for one run's summary rows from its raw requests."""
    requests = requests[requests["ok"] == 1].copy()
    if requests.empty:
        return summary_rows
    window_start = requests["t_send"].min() + warmup_s
    window_end = window_start + duration_s
    requests["tokens_in_window"] = tokens_inside_window(requests, window_start, window_end)
    finished_at = requests["t_send"] + requests["e2e"]

    rows = summary_rows.copy()
    for index, row in rows.iterrows():
        mine = requests[requests["lang"] == row["lang"]]
        tokens = mine["tokens_in_window"].sum()
        finished_in_window = ((finished_at[mine.index] >= window_start) & (finished_at[mine.index] <= window_end)).sum()
        rows.at[index, "out_tok_s"] = round(tokens / duration_s, 1)
        rows.at[index, "content_tok_s"] = round(tokens / row["ratio"] / duration_s, 1)
        rows.at[index, "req_s"] = round(finished_in_window / duration_s, 3)

        # Latency from requests sent inside the window. When requests are so long
        # that fewer than a handful start in it, fall back to every request in the run.
        sample = mine[mine["t_send"] >= window_start]
        if len(sample) < MIN_REQUESTS_FOR_LATENCY:
            sample = mine
        rows.at[index, "n_ok"] = len(sample)
        for column, source, pct in LATENCY_COLUMNS:
            rows.at[index, column] = round(float(np.percentile(sample[source], pct)), 4) if len(sample) else np.nan
    return rows


def load_raw_run(results_dir: Path, run_id: str) -> tuple[pd.DataFrame, dict] | None:
    """A run's per-request data and benchmark arguments, or None if they aren't on disk."""
    run_dir = Path(results_dir) / "runs" / run_id
    try:
        requests = pd.read_csv(run_dir / "requests.csv")
        run_args = json.loads((run_dir / "meta.json").read_text())["args"]
    except (FileNotFoundError, KeyError, ValueError):
        return None
    return requests, run_args


def recompute_throughput(results_dir: Path, summary: pd.DataFrame) -> pd.DataFrame:
    """Recount every run inside its measured window.

    The raw per-request data (results/runs/) is too large for the repository, so
    every recount is also saved to summary_windowed.csv. A run without raw data
    takes its rows from that file, which is how a fresh clone reproduces the
    committed tables exactly.
    """
    saved_path = Path(results_dir) / WINDOWED_SUMMARY
    saved = pd.read_csv(saved_path) if saved_path.exists() else pd.DataFrame(columns=["run_id"])
    recounted, not_recounted = [], []
    for run_id, rows in summary.groupby("run_id"):
        raw = load_raw_run(results_dir, run_id)
        if raw is not None:
            requests, run_args = raw
            recounted.append(recount_run(rows, requests, float(run_args["warmup"]), float(run_args["duration"])))
        elif run_id in set(saved["run_id"]):
            recounted.append(saved[saved["run_id"] == run_id])
        else:
            recounted.append(rows)  # send-time numbers; less accurate for long requests
            not_recounted.append(run_id)
    if not_recounted:
        print(f"warning: {len(not_recounted)} run(s) have neither raw data nor a saved recount; "
              f"using their send-time numbers: {', '.join(not_recounted[:3])}{' ...' if len(not_recounted) > 3 else ''}")
    return pd.concat(recounted, ignore_index=True)


def average_repeats(summary: pd.DataFrame) -> pd.DataFrame:
    summary = summary.copy()
    summary[["tag", "server_flags"]] = summary[["tag", "server_flags"]].fillna("")
    return summary.groupby(RUN_SETTING, as_index=False)[NUMERIC_COLUMNS].mean()


def baseline_runs(summary: pd.DataFrame) -> pd.DataFrame:
    """A0, one language at a time, no special workload."""
    single_language = ~summary["mix"].str.contains(",")
    return summary[(summary["approach"] == "A0") & (summary["tag"] == "") & single_language]


# ---------------------------------------------------------------- tables and tests

def capacity_table(baseline: pd.DataFrame, slo_ttft: float, slo_tpot: float) -> pd.DataFrame:
    english_peak = baseline[baseline["lang"] == ENGLISH]["content_tok_s"].max()
    rows = []
    for language, runs in baseline.groupby("lang"):
        within_slo = runs[(runs["ttft_p95"] <= slo_ttft) & (runs["tpot_p95"] <= slo_tpot)]
        peak = runs["content_tok_s"].max()
        ratio = float(runs["ratio"].iloc[0])
        rows.append({
            "lang": language,
            "ratio": ratio,
            "max_conc_within_slo": int(within_slo["conc"].max()) if len(within_slo) else 0,
            "peak_content_tok_s": round(peak, 1),
            "cost_multiplier": round(english_peak / peak, 3),
            "naive_linear_prediction": round(ratio, 3),
        })
    return pd.DataFrame(rows)


def bootstrap_slope_interval(x: np.ndarray, y: np.ndarray, samples: int = 1000,
                             seed: int = 0) -> tuple[float, float]:
    """95% interval for the regression slope, resampling languages with replacement."""
    rng = np.random.default_rng(seed)
    slopes = []
    for _ in range(samples):
        picked = rng.integers(0, len(x), len(x))
        if len(set(x[picked])) > 1:  # a slope needs at least two distinct points
            slopes.append(np.polyfit(x[picked], y[picked], 1)[0])
    if not slopes:
        return float("nan"), float("nan")
    low, high = np.percentile(slopes, [2.5, 97.5])
    return float(low), float(high)


def superlinearity_slopes(baseline: pd.DataFrame) -> list[tuple[int, float, float, float]]:
    """H1: per load level, slope of log(cost multiplier) on log(token ratio).

    Slope 1 means cost grows in line with token count; above 1 means faster.
    """
    english = baseline[baseline["lang"] == ENGLISH].set_index("conc")["content_tok_s"]
    slopes = []
    for users, runs in baseline.groupby("conc"):
        if users not in english.index or len(runs) < 3:
            continue
        log_ratio = np.log(runs["ratio"].to_numpy())
        log_cost = np.log(english[users] / runs["content_tok_s"].to_numpy())
        slope = np.polyfit(log_ratio, log_cost, 1)[0]
        low, high = bootstrap_slope_interval(log_ratio, log_cost)
        slopes.append((int(users), float(slope), low, high))
    return slopes


def h1_report(slopes: list[tuple[int, float, float, float]], languages: int) -> str:
    lines = [f"conc={users}: slope={slope:.3f} (95% bootstrap CI {low:.3f} to {high:.3f}, n={languages} languages)"
             for users, slope, low, high in slopes]
    supported = bool(slopes) and slopes[-1][2] > 1
    verdict = ("H1 supported at high load" if supported else
               "H1 not supported at the highest load tested (CI includes or is below 1)")
    return ("Cost multiplier = English content throughput / language content throughput (A0).\n"
            "Slope 1 = cost grows linearly with token ratio; >1 = superlinear.\n"
            + "\n".join(lines) + f"\nVerdict: {verdict}\nCaveat: one model, one GPU, 5 languages.\n")


def h2_report(summary: pd.DataFrame) -> str | None:
    english_spill = summary[(summary["tag"] == "spill") & (summary["lang"] == ENGLISH) & (summary["approach"] == "A0")]
    is_mixed = english_spill["mix"].str.contains(",")
    if not is_mixed.any() or is_mixed.all():
        return None
    alone, mixed = english_spill[~is_mixed].iloc[0], english_spill[is_mixed].iloc[0]
    return (
        f"English alone (conc {int(alone.conc)}): TTFT p95 {alone.ttft_p95:.3f}s, "
        f"TPOT p95 {alone.tpot_p95 * 1000:.1f} ms\n"
        f"English mixed with Malayalam (total conc {int(mixed.conc)}): TTFT p95 {mixed.ttft_p95:.3f}s, "
        f"TPOT p95 {mixed.tpot_p95 * 1000:.1f} ms\n"
        f"Change: TTFT {100 * (mixed.ttft_p95 / alone.ttft_p95 - 1):+.1f}%, "
        f"TPOT {100 * (mixed.tpot_p95 / alone.tpot_p95 - 1):+.1f}%\n"
        "Caveat: single run per condition; no confidence interval.\n"
    )


def percent_change(value: float, reference: float) -> float | None:
    if pd.isna(reference) or reference == 0:
        return None
    return round(100 * (value / reference - 1), 1)


def master_table(summary: pd.DataFrame) -> pd.DataFrame:
    """Every run next to the A0 run at the same language, load, tag and mix."""
    setting = ["lang", "conc", "tag", "mix"]
    baseline = summary[summary["approach"] == "A0"].set_index(setting)
    rows = []
    for _, run in summary.iterrows():
        key = tuple(run[setting])
        reference = baseline.loc[key] if run["approach"] != "A0" and key in baseline.index else None

        def change(column: str) -> float | None:
            return None if reference is None else percent_change(run[column], reference[column])

        rows.append({
            "approach": run["approach"], "tag": run["tag"], "flags": run["server_flags"], "mix": run["mix"],
            "lang": run["lang"], "conc": int(run["conc"]),
            "content_tok_s": run["content_tok_s"], "d_content_pct": change("content_tok_s"),
            "ttft_p95": run["ttft_p95"], "d_ttft_pct": change("ttft_p95"),
            "tpot_p95": run["tpot_p95"], "d_tpot_pct": change("tpot_p95"),
            "kv_usage_max": run["kv_usage_max"], "preemptions": run["preemptions"],
        })
    return pd.DataFrame(rows).sort_values(["approach", "tag", "lang", "conc"])


# ---------------------------------------------------------------- figures

def save_figure(figure: plt.Figure, path: Path) -> None:
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)
    print("wrote", path.name)


def plot_token_ratio(tokenizer_table: pd.DataFrame, path: Path) -> None:
    figure, axes = plt.subplots(figsize=(6, 3.5))
    languages = tokenizer_table["lang"]
    axes.bar([display_name(l) for l in languages], tokenizer_table["ratio_total"],
             color=[PLOT_COLORS[l] for l in languages])
    for position, ratio in enumerate(tokenizer_table["ratio_total"]):
        axes.text(position, ratio, f"{ratio:.2f}x", ha="center", va="bottom")
    axes.set_ylabel("Tokens vs English (same content)")
    axes.set_title("Qwen2.5 tokenizer tax on FLORES+ devtest")
    save_figure(figure, path)


def plot_by_language(axes: plt.Axes, baseline: pd.DataFrame, column: str, scale: float = 1.0) -> None:
    for language, runs in baseline.groupby("lang"):
        runs = runs.sort_values("conc")
        axes.plot(runs["conc"], runs[column] * scale, "o-", color=PLOT_COLORS[language], label=display_name(language))


def plot_latency(baseline: pd.DataFrame, slo_ttft: float, slo_tpot: float, path: Path) -> None:
    figure, (ttft_axes, tpot_axes) = plt.subplots(1, 2, figsize=(10, 3.8))
    plot_by_language(ttft_axes, baseline, "ttft_p95")
    plot_by_language(tpot_axes, baseline, "tpot_p95", scale=1000)
    ttft_axes.axhline(slo_ttft, ls="--", c="grey")
    tpot_axes.axhline(slo_tpot * 1000, ls="--", c="grey")
    ttft_axes.set(xscale="log", xlabel="Concurrent users", ylabel="p95 TTFT (s)", title="Time to first token")
    tpot_axes.set(xscale="log", xlabel="Concurrent users", ylabel="p95 TPOT (ms)", title="Time per output token")
    ttft_axes.legend(fontsize=8)
    save_figure(figure, path)


def plot_content_throughput(baseline: pd.DataFrame, path: Path) -> None:
    figure, axes = plt.subplots(figsize=(6, 3.8))
    plot_by_language(axes, baseline, "content_tok_s")
    axes.set(xscale="log", xlabel="Concurrent users", ylabel="English-equivalent tokens/s",
             title="Useful content served per second (A0)")
    axes.legend(fontsize=8)
    save_figure(figure, path)


def plot_slopes(slopes: list[tuple[int, float, float, float]], path: Path) -> None:
    users, slope, low, high = map(np.array, zip(*slopes))
    figure, axes = plt.subplots(figsize=(6, 3.5))
    axes.errorbar(users, slope, yerr=[slope - low, high - slope], fmt="o-", capsize=4)
    axes.axhline(1, ls="--", c="grey")
    axes.set(xscale="log", xlabel="Concurrent users", ylabel="Slope (1 = linear)",
             title="H1: does cost grow faster than token count?")
    save_figure(figure, path)


def plot_roofline(baseline: pd.DataFrame, parameters: float, kv_bytes_per_token: float, path: Path) -> None:
    """Decode steps (circles) and single-user prefills (triangles) against the T4 roofline.

    Decode at batch B does about 2*P*B FLOPs while reading the weights (2*P bytes in
    FP16) plus every sequence's KV cache. Prefill does about 2*P FLOPs per prompt token
    for one read of the weights.
    """
    figure, axes = plt.subplots(figsize=(6.5, 4.2))
    intensity = np.logspace(-1, 4, 200)
    axes.plot(intensity, np.minimum(T4_PEAK_FP16_FLOPS, intensity * T4_MEMORY_BANDWIDTH) / 1e12, "k-", lw=1)
    axes.axvline(T4_PEAK_FP16_FLOPS / T4_MEMORY_BANDWIDTH, ls=":", c="grey")
    axes.text(0.15, T4_MEMORY_BANDWIDTH * 0.15 / 1e12 * 1.3, "memory-bound", fontsize=8, rotation=35)

    weight_bytes = 2 * parameters
    for _, run in baseline.iterrows():
        color = PLOT_COLORS[run["lang"]]
        batch = run["running_mean"] if pd.notna(run["running_mean"]) and run["running_mean"] > 0 else run["conc"]
        if pd.notna(run["tpot_p50"]) and run["tpot_p50"] > 0:
            context = run["prompt_tok_mean"] + run["out_tok_mean"] / 2  # average length while decoding
            flops = 2 * parameters * batch
            bytes_moved = weight_bytes + batch * context * kv_bytes_per_token
            axes.scatter(flops / bytes_moved, flops / run["tpot_p50"] / 1e12, color=color, marker="o", s=18)
        if run["conc"] == 1 and pd.notna(run["ttft_p50"]) and run["ttft_p50"] > 0:
            flops = 2 * parameters * run["prompt_tok_mean"]
            axes.scatter(flops / weight_bytes, flops / run["ttft_p50"] / 1e12, color=color, marker="^", s=30)

    for language in LANGUAGES:
        axes.scatter([], [], color=PLOT_COLORS[language], label=display_name(language))
    axes.set(xscale="log", yscale="log", xlabel="Arithmetic intensity (FLOP/byte)",
             ylabel="Achieved TFLOP/s", title="T4 roofline: decode (o) and prefill (^), A0")
    axes.legend(fontsize=7, loc="lower right")
    save_figure(figure, path)


# ---------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--figures", type=Path, default=Path("figures"))
    parser.add_argument("--slo-ttft", type=float, default=2.0, help="p95 TTFT limit, seconds")
    parser.add_argument("--slo-tpot", type=float, default=0.1, help="p95 TPOT limit, seconds")
    parser.add_argument("--params", type=float, default=1.54e9, help="model parameters")
    args = parser.parse_args()
    args.figures.mkdir(parents=True, exist_ok=True)

    tokenizer_table = pd.read_csv(args.results / "tokenizer_tax.csv")
    kv_bytes_per_token = json.loads((args.results / "kv.json").read_text())["kv_bytes_per_token"]

    summary = recompute_throughput(args.results, pd.read_csv(args.results / "summary.csv"))
    summary.to_csv(args.results / WINDOWED_SUMMARY, index=False)
    summary = average_repeats(summary)
    baseline = baseline_runs(summary)

    plot_token_ratio(tokenizer_table, args.figures / "fig1_token_ratio.png")
    plot_latency(baseline, args.slo_ttft, args.slo_tpot, args.figures / "fig2_latency_vs_concurrency.png")
    plot_content_throughput(baseline, args.figures / "fig3_content_throughput.png")

    capacity = capacity_table(baseline, args.slo_ttft, args.slo_tpot)
    capacity.to_csv(args.results / "capacity.csv", index=False)
    print(capacity.to_string(index=False))

    slopes = superlinearity_slopes(baseline)
    h1_text = h1_report(slopes, languages=baseline["lang"].nunique())
    (args.results / "h1.txt").write_text(h1_text)
    print(h1_text)
    if slopes:
        plot_slopes(slopes, args.figures / "fig4_h1_slope.png")

    h2_text = h2_report(summary)
    if h2_text:
        (args.results / "h2.txt").write_text(h2_text)
        print(h2_text)

    table = master_table(summary)
    table.to_csv(args.results / "master_table.csv", index=False)
    print(table.to_string(index=False))

    plot_roofline(baseline, args.params, kv_bytes_per_token, args.figures / "fig5_roofline.png")


if __name__ == "__main__":
    main()
