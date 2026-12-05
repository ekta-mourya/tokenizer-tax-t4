# Indic fair assistant

Ask Claude or ChatGPT in Tamil or Malayalam and see, for every answer, what the tokenizer tax cost and how much of it was avoided.

It is the practical follow-up to the capstone in this repository, which measured that serving Malayalam on a GPU costs 18.8× English for the same content. Frontier models' tokenizers can't be changed from outside, so this layer changes what reaches them. It is a first piece of the fair access layer described in the main README.

## What it does

| Feature | How it cuts the tax | HPC idea |
| --- | --- | --- |
| **Translate via English** | A cheap model translates the question to English; the expensive model reasons and writes in English; the cheap model translates the answer back. The expensive model's tokens drop sharply. | Moving work to a cheaper resource |
| **Pipelined translation** | The English answer streams out sentence by sentence; each sentence is translated as soon as it is finished, up to 4 at once, and shown in order. Translating via English stops costing extra wait time. | Pipeline parallelism, bounded concurrency |
| **Two-level answer cache** | L1 in the browser (exact match, no network), L2 on the server (exact match, then a near match by similarity). A hit costs zero tokens. | Memory hierarchy |
| **Suggestions while typing or dictating** | Past questions appear as you type; picking one is a guaranteed cache hit. Personal text snippets insert common phrases. Dictation uses the browser's speech recognition (Chrome or Edge, ta-IN or ml-IN). | Reuse |
| **Compare routes** | Runs direct, via English one step at a time, and via English pipelined side by side, with a timeline, tokens per model and dollar cost. | Measurement |

Every number on the page comes from the providers' own usage reports and the server's clock.

## Run locally (from the repository root)

```bash
pip install -r assistant/requirements-dev.txt
MOCK_MODELS=1 uvicorn assistant.main:app --reload     # no API keys, no cost: fixed-latency mock models
ANTHROPIC_API_KEY=... OPENAI_API_KEY=... APP_PASSCODE=class uvicorn assistant.main:app
pytest assistant/tests                                # 13 tests, no API calls
```

Open http://localhost:8000.

## Deploy on Render (free)

1. On render.com: **New → Blueprint**, pick this repository. Render reads `render.yaml` at the repository root.
2. Enter `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` and `APP_PASSCODE` when asked. Keys stay on the server and never reach the browser.
3. Open the URL Render gives you and enter the passcode.

Free instances sleep after 15 minutes without traffic and take about a minute to wake, and their disk is wiped on every restart, so the server cache starts empty after a sleep. The browser cache (L1) survives.

## Settings

| Variable | Default | Meaning |
| --- | --- | --- |
| `CLAUDE_ANSWER_MODEL` / `CLAUDE_TRANSLATE_MODEL` | `claude-sonnet-5-5` / `claude-haiku-5-5` | Claude models for answering and translating |
| `OPENAI_ANSWER_MODEL` / `OPENAI_TRANSLATE_MODEL` | `gpt-6-sol` / `gpt-6-luna` | OpenAI models for answering and translating |
| `EMBED_MODEL` | `text-embedding-3-small` | Used for near matches when an OpenAI key is set; otherwise character trigrams |
| `CACHE_THRESHOLD` | `0.9` | Similarity needed for a near match |
| `PRICES_JSON` | built-in list | Override prices, e.g. `{"gpt-6-sol": [2, 10]}` (US dollars per million input, output tokens) |
| `APP_PASSCODE` | none | Required header for every API call when set |
| `MOCK_MODELS` | off | `1` uses mock models: no keys, no cost |

## Limits

- Translation can lose nuance; compare mode shows both answers so you can judge quality.
- A near match can return an answer to a slightly different question; the page shows the matched question and its similarity.
- Prices are list prices as of December 2026 and do not include provider-side prompt caching discounts.
