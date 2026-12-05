# First run, 3 December 2026

An earlier, independent run of every experiment on a fresh Colab T4, with the same code and
settings as the reported run (5 December 2026, in `results/`). Kept to show run-to-run variation.

Differences from the reported run:

- The gateway (A5) was run twice per policy, 90 s each, and the two runs averaged. On 5 December it
  was run once per policy.
- The raw per-request logs (`results/runs/`) of this run were not kept, so these tables cannot be
  regenerated from scratch. `tests/test_reproducible.py` checks the reported run only.

Main numbers next to the reported run:

| | 3 Dec | 5 Dec |
| --- | --- | --- |
| Malayalam cost vs English, 64 users | 18.9× | 18.8× |
| H1 slope, 1 → 64 users | 1.07 → 1.49 | 1.10 → 1.49 |
| English p95 TTFT, alone → mixed with Malayalam | 0.52 s → 5.34 s | 0.60 s → 5.15 s |
| Content-VTC Jain, equal demand / 60% English | 0.999 / 0.984 | 0.991 / 0.988 |
| Content-VTC throughput vs FCFS, equal / 60% English | +11.3% / −56.8% | −0.4% / −53.6% |

The conclusions are the same in both runs.
