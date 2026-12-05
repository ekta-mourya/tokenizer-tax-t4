# The tokenizer tax on a T4

Serving Indian languages with an open LLM costs more than their token count suggests. On one NVIDIA T4, Malayalam costs **18.8×** English per unit of content at 64 concurrent users, while needing only **7.2×** the tokens.

Capstone project for HPC for AI and Machine Learning, IIT Bombay. **Live demo:** [ekta-mourya.github.io/tokenizer-tax-t4](https://ekta-mourya.github.io/tokenizer-tax-t4/)

## Key results

| | English | Hindi | Bengali | Tamil | Malayalam |
| --- | --- | --- | --- | --- | --- |
| Tokens vs English (Qwen2.5, FLORES+ devtest) | 1.0× | 4.4× | 5.0× | 6.1× | 7.2× |
| Content tokens/s at 64 users | 1,402 | 158 | 112 | 100 | 75 |
| Cost vs English at 64 users | 1.0× | 8.9× | 12.5× | 14.0× | 18.8× |

- **Superlinear cost (H1):** the slope of log(cost multiplier) vs log(token ratio) rises from 1.10 at 1 user (95% CI includes 1, so not superlinear there) to 1.25 at 8, 1.40 at 32 and 1.49 at 64 users.
- **Spillover (H2):** mixing Malayalam requests in raised English p95 time to first token from 0.60 s to 5.15 s (+765%), and p95 time per output token from 25.5 ms to 97.6 ms.
- **Bottleneck:** prefill compute on long prompts, not KV-cache memory (peak use 40%, no preemptions).
- **Best fix:** `--max-num-batched-tokens 2048` cut that delay by 77–78% for both languages (512 cut English's by 82%, Malayalam's by 62%), with no loss of Malayalam throughput and +30% for English in the mixed batch.
- **Fair scheduling (H3):** a token-fair scheduler (VTC) gives English 59% of the GPU (Jain index 0.51 across languages). Our content-fair version, which divides each charge by the language's token ratio, keeps every language near a 20% share (16–24%, Jain 0.99). With equal demand this costs nothing (−0.4% total throughput vs FCFS). With 60% English demand it costs 53.6% of total throughput, so H3 holds only for balanced demand. (One 90 s run per policy.)

![Token ratio](figures/fig1_token_ratio.png)

## Replication

Every experiment was run twice, on 3 and 5 December 2026, each time on a fresh Colab T4. The report uses the 5 December run (`results/`, `figures/`), whose executed notebook, with all outputs, is in `notebooks/`. The 3 December tables and figures are in `results/run-2026-12-03/`, with a side-by-side comparison; the conclusions are the same. In that notebook, Cells 9 and 13 analysed both days' runs together; the tables in `results/` come from the 5 December runs alone, so use them rather than the numbers printed in those two cells.

## Live demo

**[ekta-mourya.github.io/tokenizer-tax-t4](https://ekta-mourya.github.io/tokenizer-tax-t4/)** shows the measurements and lets you run the scheduler yourself: pick a policy and a demand mix, and watch how a simulated T4 shares its 16 slots between languages, next to the fairness measured on the real GPU. The simulator (`demo/sim.js`) is a JavaScript port of `tokentax/scheduler.py` on a small continuous-batching model fitted to the T4 baseline; it reproduces the measured fairness pattern, not every number.

The site is built from `results/` and `figures/` on every push to `main` (`.github/workflows/pages.yml`). To turn it on: **Settings → Pages → Build and deployment → Source: GitHub Actions**. To preview locally:

```bash
python demo/build.py
python -m http.server -d _site 8000    # open http://localhost:8000
```

## Hardware and software

- NVIDIA Tesla T4 (15 GiB, compute capability 7.5), Google Colab, 2 vCPUs, 12 GiB RAM
- vLLM 0.32.0, Qwen/Qwen2.5-1.5B-Instruct in FP16 (`--dtype half`), TRITON_ATTN backend

## Repository layout

| Path | What it is |
| --- | --- |
| `tokentax/` | Shared, tested building blocks: the fair scheduler, live metrics, stream decoding, statistics, language table |
| `tokenizer_tax.py` | Downloads FLORES+ devtest, computes token ratios and KV bytes per token |
| `serve.py` | Starts and stops a vLLM server on port 8000 |
| `bench.py` | Closed-loop streaming benchmark; writes per-request data and `results/summary.csv` |
| `analyze.py` | Builds figures, the capacity table, H1/H2 tests and the master table |
| `gateway.py` | Language-aware fair-scheduling gateway (FCFS, token-VTC, content-VTC) with live metrics |
| `dashboard.html` | Live dashboard page served by the gateway |
| `analyze_gateway.py` | Compares the three policies (H3): Jain index, content per language, throughput |
| `demo/` | The GitHub Pages demo: page, charts and the scheduler simulator; `demo/build.py` assembles it with the results |
| `tests/` | Unit and end-to-end tests (a fake vLLM server behind the real gateway), a check that the committed results reproduce, and demo checks; no GPU needed |
| `Dockerfile` | Runs the gateway in a container |
| `run_capstone.ipynb` | Runs every experiment in order on a Colab T4 |
| `notebooks/` | The executed notebook of the reported 5 December run, with every output |
| `results/` | Per-run summary (`summary.csv`), the same recounted inside each measured window (`summary_windowed.csv`, which lets the analysis run without the raw per-request data), and the tables built from them (`master_table.csv`, `capacity.csv`, `tokenizer_tax.csv`, `h1.txt`, `h2.txt`, `h3.txt`, `h3_gw_skew.txt`, `gateway_table*.csv`) |
| `figures/` | Figures used in the report |

## Reproduce

1. Get a Hugging Face account, accept the terms of [FLORES+](https://huggingface.co/datasets/openlanguagedata/flores_plus) and create a Read token.
2. Put this whole folder in Google Drive, including `tokentax/`, and open `run_capstone.ipynb` in Colab. Set **Runtime → Change runtime type → T4 GPU**.
3. In Colab's Secrets panel (key icon), add `HF_TOKEN` with your token and turn on notebook access.
4. Run the cells in order. Cell 3 (baseline) takes about 45 minutes; cells 4–8 (approaches) about 40 minutes.
5. Cell 9 writes the figures and tables; Cell 10 displays them.

Without a GPU, `python analyze.py` and `python analyze_gateway.py --tag gw` (and `--tag gw-skew`) rebuild every table and figure from the committed `results/summary.csv` and `results/summary_windowed.csv`. The raw per-request data (`results/runs/`) is not in the repository; `analyze.py` uses it when present and `summary_windowed.csv` otherwise, so both give the same numbers.

## Run the tests

No GPU or vLLM needed:

```bash
pip install -r requirements-dev.txt
pytest
```

The tests cover the scheduling policies (including a client hanging up while queued), the windowed throughput count, the H1 and H3 analyses, the gateway end to end against a fake vLLM server, that every committed table matches a fresh analysis of the committed data, and that the demo builds and its simulator shows the measured fairness pattern (needs Node.js). They also run on every push through GitHub Actions.

## How the code is organised

Each top-level script is a small command-line wrapper; the logic it relies on lives in `tokentax/` so it can be imported and tested on its own.

- `tokentax/scheduler.py`: `FairScheduler`. Admission control (at most N requests on the GPU) plus a pluggable choice of who goes next. Adding a policy means adding a `Policy` value and its rule in `charge()` or `_next_ticket()`.
- `tokentax/live_metrics.py`: rolling per-language throughput and latency, with an injectable clock for tests.
- `tokentax/sse.py`: decodes the streamed responses, shared by the benchmark and the gateway.
- `tokentax/stats.py`: percentile and Jain fairness index, with no dependencies.
- `tokentax/languages.py`: the languages, their display names and the tokenizer table loader.

## Use the scheduler

`gateway.py` is a drop-in layer for any vLLM (or other OpenAI-compatible) server. It caps how many requests reach the GPU at once and decides who goes next:

| Policy | Who goes next |
| --- | --- |
| `fcfs` | Whoever arrived first (vLLM's own behaviour) |
| `token-vtc` | The language/client that has received the fewest tokens (VTC, Sheng et al., OSDI 2024) |
| `content-vtc` | The language/client that has received the least **content**: tokens divided by that language's token ratio |

```bash
pip install aiohttp
python gateway.py --policy content-vtc --cap 16 --port 9100 --upstream http://localhost:8000
```

Send requests to `http://localhost:9100/v1/completions` exactly as you would to vLLM, with `"user": "<language code>"` (e.g. `"hin_Deva"`) in the body. Token ratios come from `results/tokenizer_tax.csv`; run `tokenizer_tax.py` to compute them for another tokenizer.

Docker: `docker build -t tax-gateway . && docker run -p 9100:9100 -p 9200:9200 tax-gateway`. On Linux, add `--add-host=host.docker.internal:host-gateway` so the container can reach vLLM on the host.

## Live dashboard

The gateway serves a live page at `/gateway/dashboard`: content served per language, p95 time to first token, queue and GPU slots, and the Jain fairness index, refreshed every second. Policies can be switched from the page.

For a public demo, start the gateway with `--public-port 9200 --admin-key <secret>` and point a tunnel at port 9200 only. That port serves the dashboard, stats and the key-protected policy switch, never the completions endpoint. In Colab, notebook Cells 14–16 do all of this and print a temporary `trycloudflare.com` link.

## Approaches compared against the baseline (A0 = vLLM 0.32.0 defaults)

| ID | Change | Result |
| --- | --- | --- |
| A1 | AWQ 4-bit weights | English +23 to +71% content throughput; Malayalam +2 to +34% |
| A2 | `--max-num-batched-tokens` 2048 / 512 | Mixed-batch p95 first-token time: English −78% / −82%, Malayalam −77% / −62% |
| A3 | Prefix caching off | English −39% content; Malayalam −4% |
| A4a | `--gpu-memory-utilization 0.95` | No benefit: English −17%, Malayalam −26% (KV cache never the limit) |
| A4b | `--kv-cache-dtype fp8` | Not supported on T4 (engine failed to start) |
| A5 | Fair-scheduling gateway: FCFS vs token-VTC vs content-VTC | Content-VTC Jain index 0.991 (equal demand, −0.4% throughput) and 0.988 (60% English, −53.6% throughput); token-VTC 0.51 in both |

## Next: a fair access layer over frontier models

The gateway generalises beyond one GPU. Between users and several model APIs it can bill per unit of content (content-VTC applied to cost), route each language to the model with the lowest cost per unit of content, optionally translate Indian-language prompts to English with a small open model and back, and compress or cache context. Content-fair scheduling and admission control are tested here; the other three are designed. See Section 7.1 of the report.

## Practical tool: the Indic fair assistant

[`assistant/`](assistant/) is a small web app that applies these results to Claude and ChatGPT for Tamil and Malayalam users. It answers through English on the expensive model and translates with a cheap one, overlaps the translation with the answer (pipeline parallelism), and serves repeated questions from a two-level cache (memory hierarchy). Every answer shows its tokens per model, dollar cost and timeline. It deploys to Render from `render.yaml`; see [assistant/README.md](assistant/README.md). It has its own 13 tests (`pytest assistant/tests`) and is not part of the capstone measurements above.

## Licence

MIT, see `LICENSE`.
