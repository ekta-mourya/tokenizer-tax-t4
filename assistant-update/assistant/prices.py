"""List prices in US dollars per million tokens (input, output), from the providers' pricing pages
as of December 2026. Override with PRICES_JSON='{"model": [input, output]}' if they change."""
import json
import os

PRICES = {
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (1.00, 5.00),
    "gpt-6-sol": (2.00, 10.00),
    "gpt-6-luna": (0.10, 0.50),
}
PRICES.update({k: tuple(v) for k, v in json.loads(os.getenv("PRICES_JSON", "{}")).items()})


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float | None:
    if model not in PRICES:
        return None
    price_in, price_out = PRICES[model]
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000


def add_costs(done: dict) -> dict:
    """Adds the dollar cost and splits tokens between the answer model and the translator."""
    total, known = 0.0, True
    split = {"answer_model": 0, "translator": 0}
    for row in done["usage"]:
        cost = cost_usd(row["model"], row["input"], row["output"])
        row["cost_usd"] = cost
        known = known and cost is not None
        total += cost or 0.0
        split["answer_model" if row["stage"] == "answer" else "translator"] += row["input"] + row["output"]
    return {**done, "cost_usd": total if known else None, "tokens_by_role": split}
