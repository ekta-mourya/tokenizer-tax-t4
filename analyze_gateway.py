"""Compare the gateway's scheduling policies on one workload (H3).

Reads the results/summary.csv rows for approaches A5-fcfs, A5-token-vtc and
A5-content-vtc with the given tag, recounts throughput inside the measured window
(the same method as analyze.py) and writes:

    results/gateway_table[_<tag>].csv        per policy and language: content tok/s, share, p95 latency
    results/h3[_<tag>].txt                   fairness, total throughput and the H3 verdict
    figures/fig6_gateway_fairness[_<tag>].png

H3 holds if content-VTC has the highest Jain index while losing no more than
--max-loss percent of total content throughput against FCFS.

Usage:
    python analyze_gateway.py --tag gw         # 10 users per language
    python analyze_gateway.py --tag gw-skew    # 30 English users, 5 per Indian language
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze import recompute_throughput
from tokentax.languages import LANGUAGES, PLOT_COLORS, display_name
from tokentax.stats import jain_index

# Approach names as bench.py records them, in display order.
FCFS = "A5-fcfs"
TOKEN_VTC = "A5-token-vtc"
CONTENT_VTC = "A5-content-vtc"
POLICY_LABELS = {FCFS: "FCFS", TOKEN_VTC: "Token-VTC", CONTENT_VTC: "Content-VTC"}


def output_suffix(tag: str) -> str:
    """The equal-demand run keeps the plain file names; other tags get a suffix."""
    return "" if tag == "gw" else "_" + tag.replace("-", "_")


def load_policy_runs(results_dir: Path, tag: str) -> pd.DataFrame:
    summary = pd.read_csv(results_dir / "summary.csv")
    summary["tag"] = summary["tag"].fillna("")
    runs = summary[summary["approach"].isin(POLICY_LABELS) & (summary["tag"] == tag)]
    if runs.empty:
        raise SystemExit(f"No gateway runs found for tag '{tag}' (approaches {', '.join(POLICY_LABELS)}).")
    runs = recompute_throughput(results_dir, runs)
    columns = ["content_tok_s", "ttft_p95", "tpot_p95", "ratio"]
    return runs.groupby(["approach", "lang"], as_index=False)[columns].mean()  # averages any repeats


def policies_present(runs: pd.DataFrame) -> list[str]:
    return [policy for policy in POLICY_LABELS if policy in set(runs["approach"])]


def per_language_table(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for policy in policies_present(runs):
        policy_runs = runs[runs["approach"] == policy].sort_values("lang")
        total = policy_runs["content_tok_s"].sum()
        for _, run in policy_runs.iterrows():
            rows.append({
                "policy": POLICY_LABELS[policy],
                "lang": run["lang"],
                "content_tok_s": round(run["content_tok_s"], 1),
                "share_pct": round(100 * run["content_tok_s"] / total, 1) if total else None,
                "ttft_p95": round(run["ttft_p95"], 3),
                "tpot_p95": round(run["tpot_p95"], 4),
            })
    return pd.DataFrame(rows)


def policy_summary(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for policy in policies_present(runs):
        served = runs[runs["approach"] == policy]["content_tok_s"]
        fairness = jain_index(served.tolist())
        rows.append({
            "policy": POLICY_LABELS[policy],
            "key": policy,
            "jain": round(fairness, 3) if fairness is not None else np.nan,
            "total_content_tok_s": round(served.sum(), 1),
            "worst_lang_content_tok_s": round(served.min(), 1),
        })
    return pd.DataFrame(rows).set_index("key")


def h3_report(summary: pd.DataFrame, max_loss_pct: float) -> str:
    lines = [f"{row.policy}: Jain index {row.jain}, total content {row.total_content_tok_s} tok/s, "
             f"worst language {row.worst_lang_content_tok_s} tok/s" for row in summary.itertuples()]

    if not {FCFS, CONTENT_VTC} <= set(summary.index):
        lines.append("Verdict: H3 not testable (missing policies)")
    else:
        ours, fcfs = summary.loc[CONTENT_VTC], summary.loc[FCFS]
        loss_pct = 100 * (1 - ours["total_content_tok_s"] / fcfs["total_content_tok_s"])
        fairest = summary["jain"].idxmax()
        lines.append(f"Content-VTC total-throughput change vs FCFS: {-loss_pct:+.1f}% (bar: loss <= {max_loss_pct}%)")
        if TOKEN_VTC in summary.index:
            token = summary.loc[TOKEN_VTC]
            lines.append(f"Content-VTC vs token-VTC: Jain {ours['jain']} vs {token['jain']}; worst language "
                         f"{ours['worst_lang_content_tok_s']} vs {token['worst_lang_content_tok_s']} tok/s")
        if fairest == CONTENT_VTC and loss_pct <= max_loss_pct:
            lines.append("Verdict: H3 supported: content-VTC is fairest within the throughput bar")
        else:
            lines.append(f"Verdict: H3 not supported: fairest policy is {POLICY_LABELS[fairest]}, "
                         f"content-VTC loss {loss_pct:.1f}%")

    lines.append("Jain index: 1 = every language gets the same content throughput; 1/n = one language gets all.")
    return "\n".join(lines) + "\n"


def plot_fairness(runs: pd.DataFrame, summary: pd.DataFrame, tag: str, path: Path) -> None:
    policies = policies_present(runs)
    languages = [language for language in LANGUAGES if language in set(runs["lang"])]
    bar_width = 0.8 / len(languages)

    figure, axes = plt.subplots(figsize=(8, 4))
    for offset, language in enumerate(languages):
        served = [runs[(runs["approach"] == p) & (runs["lang"] == language)]["content_tok_s"].mean() for p in policies]
        positions = np.arange(len(policies)) + offset * bar_width - 0.4 + bar_width / 2
        axes.bar(positions, served, bar_width, color=PLOT_COLORS[language], label=display_name(language))
    axes.set_xticks(range(len(policies)), [f"{POLICY_LABELS[p]}\nJain {summary.loc[p, 'jain']:.2f}" for p in policies])
    axes.set_ylabel("Content tokens/s (English-equivalent)")
    axes.set_title(f"Who gets the GPU ({tag}): content served per language under each policy")
    axes.legend(fontsize=8, ncol=len(languages), loc="upper center", bbox_to_anchor=(0.5, -0.22))
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)
    print("wrote", path.name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--figures", type=Path, default=Path("figures"))
    parser.add_argument("--tag", default="gw", help="gw = equal users per language; gw-skew = 60%% English")
    parser.add_argument("--max-loss", type=float, default=10.0,
                        help="largest acceptable %% loss of total throughput vs FCFS")
    args = parser.parse_args()
    args.figures.mkdir(parents=True, exist_ok=True)
    suffix = output_suffix(args.tag)

    runs = load_policy_runs(args.results, args.tag)
    table = per_language_table(runs)
    table.to_csv(args.results / f"gateway_table{suffix}.csv", index=False)
    summary = policy_summary(runs)
    print(table.to_string(index=False))
    print(summary.to_string())

    report = h3_report(summary, args.max_loss)
    (args.results / f"h3{suffix}.txt").write_text(report)
    print(report)

    plot_fairness(runs, summary, args.tag, args.figures / f"fig6_gateway_fairness{suffix}.png")


if __name__ == "__main__":
    main()
