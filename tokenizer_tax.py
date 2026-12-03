"""Measure the tokenizer tax on FLORES+ devtest, and KV-cache memory per token.

Downloads the parallel FLORES+ devtest sentences for each language, counts model
tokens per sentence, and writes each language's token ratio against English.
Also computes how many bytes of KV cache one token occupies, from the model config.

Usage:
    python tokenizer_tax.py [--model Qwen/Qwen2.5-1.5B-Instruct]

Needs an HF_TOKEN environment variable with access to FLORES+ accepted on Hugging Face.

Writes:
    data/<lang>.txt              one sentence per line, the same sentence IDs in every language
    results/tokenizer_tax.csv    token ratios and tokens per word/character per language
    results/kv.json              KV-cache bytes per token
"""
import argparse
import csv
import json
import statistics
from pathlib import Path

from datasets import load_dataset
from transformers import AutoConfig, AutoTokenizer

from tokentax.languages import ENGLISH, LANGUAGES
from tokentax.stats import percentile

FLORES_DATASET = "openlanguagedata/flores_plus"
FP16_BYTES = 2


def download_flores(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    english_ids = None
    for language in LANGUAGES:
        sentences = load_dataset(FLORES_DATASET, language, split="devtest").sort("id")
        if english_ids is None:
            english_ids = list(sentences["id"])
        elif list(sentences["id"]) != english_ids:
            raise SystemExit(f"Sentence IDs for {language} do not match English")
        lines = (text.replace("\n", " ").strip() for text in sentences["text"])
        (data_dir / f"{language}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"{language}: {len(sentences)} sentences")


def read_sentences(data_dir: Path, language: str) -> list[str]:
    return (data_dir / f"{language}.txt").read_text(encoding="utf-8").splitlines()


def tokenizer_tax_row(language: str, sentences: list[str], token_counts: list[int],
                      english_counts: list[int]) -> dict:
    per_sentence_ratios = [ours / theirs for ours, theirs in zip(token_counts, english_counts) if theirs]
    total_tokens = sum(token_counts)
    return {
        "lang": language,
        "tokens_total": total_tokens,
        "ratio_total": round(total_tokens / sum(english_counts), 3),
        "ratio_mean": round(statistics.mean(per_sentence_ratios), 3),
        "ratio_median": round(statistics.median(per_sentence_ratios), 3),
        "ratio_p90": round(percentile(per_sentence_ratios, 0.9), 3),
        "tokens_per_word": round(total_tokens / sum(len(s.split()) for s in sentences), 3),
        "chars_per_token": round(sum(len(s) for s in sentences) / total_tokens, 3),
    }


def kv_cache_bytes_per_token(model: str, bytes_per_value: int = FP16_BYTES) -> dict:
    """Keys and values (x2) for every layer and KV head, in the given precision."""
    config = AutoConfig.from_pretrained(model)
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    bytes_per_token = 2 * config.num_hidden_layers * config.num_key_value_heads * head_dim * bytes_per_value
    return {
        "model": model,
        "kv_bytes_per_token": bytes_per_token,
        "layers": config.num_hidden_layers,
        "kv_heads": config.num_key_value_heads,
        "head_dim": head_dim,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    if not all((args.data_dir / f"{language}.txt").exists() for language in LANGUAGES):
        download_flores(args.data_dir)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    sentences = {language: read_sentences(args.data_dir, language) for language in LANGUAGES}
    token_counts = {
        language: [len(tokenizer(s, add_special_tokens=False).input_ids) for s in lines]
        for language, lines in sentences.items()
    }

    rows = [
        tokenizer_tax_row(language, sentences[language], token_counts[language], token_counts[ENGLISH])
        for language in LANGUAGES
    ]
    table_path = args.out / "tokenizer_tax.csv"
    with open(table_path, "w", newline="", encoding="utf-8") as table:
        writer = csv.DictWriter(table, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(table_path.read_text())

    kv = kv_cache_bytes_per_token(args.model)
    (args.out / "kv.json").write_text(json.dumps(kv, indent=2))
    print(f"KV cache: {kv['kv_bytes_per_token']} bytes/token "
          f"({kv['kv_bytes_per_token'] / 1024:.1f} KiB) for {args.model} in FP16")


if __name__ == "__main__":
    main()
