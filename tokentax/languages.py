"""The languages we study and the per-language tokenizer table every script shares."""
import csv
from dataclasses import dataclass
from pathlib import Path

ENGLISH = "eng_Latn"

# FLORES+ language codes, in the order used for every table and figure.
LANGUAGES = (ENGLISH, "hin_Deva", "ben_Beng", "tam_Taml", "mal_Mlym")

DISPLAY_NAMES = {
    "eng_Latn": "English",
    "hin_Deva": "Hindi",
    "ben_Beng": "Bengali",
    "tam_Taml": "Tamil",
    "mal_Mlym": "Malayalam",
}

PLOT_COLORS = {
    "eng_Latn": "#1f77b4",
    "hin_Deva": "#ff7f0e",
    "ben_Beng": "#2ca02c",
    "tam_Taml": "#d62728",
    "mal_Mlym": "#9467bd",
}


@dataclass(frozen=True)
class LanguageProfile:
    """How expensive a language is for the tokenizer, relative to English."""

    token_ratio: float  # tokens needed for the same sentences, English = 1.0
    chars_per_token: float


def load_tokenizer_table(path: str | Path) -> dict[str, LanguageProfile]:
    """Read results/tokenizer_tax.csv (written by tokenizer_tax.py)."""
    with open(path, newline="", encoding="utf-8") as table:
        return {
            row["lang"]: LanguageProfile(
                token_ratio=float(row["ratio_total"]),
                chars_per_token=float(row["chars_per_token"]),
            )
            for row in csv.DictReader(table)
        }


def display_name(language: str) -> str:
    return DISPLAY_NAMES.get(language, language)
