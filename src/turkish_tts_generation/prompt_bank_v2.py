"""Validation for the Turkish arena v2 prompt bank.

The constants below mirror ``prompts/arena_v2/spec.yaml``; a test keeps them in sync.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from turkish_tts_generation.prompt_bank import PromptBankError, PromptBankSummary

VERSION = "v2"
ID_PREFIX = "tr-arena-v2-"
REVIEW_STATUSES = frozenset({"llm_reviewed", "native_reviewed"})
BUCKET_ORDER = ("micro", "short", "medium", "long", "xlong")
LENGTH_RANGES = {"micro": (1, 3), "short": (4, 10), "medium": (11, 25), "long": (26, 60), "xlong": (61, 150)}
CATEGORY_QUOTAS: dict[str, dict[str, int]] = {
    "codeswitch": {"micro": 0, "short": 7, "medium": 8, "long": 3, "xlong": 0},
    "phonology": {"micro": 1, "short": 9, "medium": 7, "long": 1, "xlong": 0},
    "conversational": {"micro": 2, "short": 5, "medium": 6, "long": 3, "xlong": 0},
    "questions": {"micro": 1, "short": 9, "medium": 4, "long": 2, "xlong": 0},
    "numbers": {"micro": 0, "short": 6, "medium": 7, "long": 3, "xlong": 0},
    "expressive": {"micro": 3, "short": 5, "medium": 4, "long": 2, "xlong": 0},
    "datetime_money_units": {"micro": 0, "short": 5, "medium": 6, "long": 3, "xlong": 0},
    "abbreviations": {"micro": 0, "short": 5, "medium": 6, "long": 3, "xlong": 0},
    "longform": {"micro": 0, "short": 0, "medium": 0, "long": 4, "xlong": 10},
    "news": {"micro": 0, "short": 0, "medium": 4, "long": 5, "xlong": 5},
    "dialogue": {"micro": 0, "short": 0, "medium": 4, "long": 5, "xlong": 3},
    "names_places": {"micro": 0, "short": 3, "medium": 7, "long": 2, "xlong": 0},
    "punctuation": {"micro": 0, "short": 2, "medium": 5, "long": 3, "xlong": 2},
    "assistant_announce": {"micro": 3, "short": 4, "medium": 2, "long": 1, "xlong": 0},
}
STYLES = frozenset({"neutral", "conversational", "excited", "angry", "sad", "sarcastic", "whisper", "formal"})
PHENOMENA = frozenset(
    [
        "discourse_particle",
        "colloquial_spelling",
        "informal_register",
        "hesitation",
        "quoted_speech",
        "speaker_turns",
        "reporting_verb",
        "yes_no_mI",
        "mI_focus",
        "wh_question",
        "tag_question",
        "alternative_question",
        "rhetorical_question",
        "echo_question",
        "exclamation",
        "interjection",
        "emotion_joy",
        "emotion_anger",
        "emotion_sadness",
        "sarcasm",
        "urgency",
        "multi_sentence_paragraph",
        "narrative_past",
        "procedural",
        "news_register",
        "institution_name",
        "attribution",
        "cardinal",
        "ordinal",
        "roman_numeral",
        "fraction",
        "decimal",
        "range",
        "negative_number",
        "large_number",
        "phone_number",
        "score",
        "numeral_suffix_harmony",
        "date",
        "year",
        "clock_time",
        "duration",
        "currency_try",
        "currency_foreign",
        "unit",
        "compound_unit",
        "percent",
        "acronym_letters",
        "acronym_word",
        "acronym_suffix_harmony",
        "title_abbreviation",
        "address_abbreviation",
        "symbol",
        "url",
        "email",
        "hashtag",
        "english_term",
        "brand_name",
        "foreign_name_suffix",
        "loan_suffix_harmony",
        "tech_jargon",
        "social_media_jargon",
        "turkish_personal_name",
        "surname",
        "place_name_suffix",
        "place_stress",
        "historical_name",
        "dotted_dotless_i",
        "soft_g",
        "circumflex_pair",
        "stress_homograph",
        "gemination",
        "long_loan_vowel",
        "tongue_twister",
        "long_agglutinative_word",
        "minimal_pair",
        "meaning_changing_comma",
        "parenthetical",
        "dash_aside",
        "ellipsis",
        "colon_list",
        "enumeration",
        "navigation",
        "ui_message",
        "transit_announcement",
        "safety_announcement",
    ]
)
REQUIRED_FIELDS = frozenset(
    {
        "id",
        "text",
        "category",
        "length_bucket",
        "phenomena",
        "expected_readings",
        "style",
        "hard",
        "pair_id",
        "written_form",
        "version",
        "review_status",
    }
)
TURKISH_ALPHABET = set("abcçdefgğhıijklmnoöprsştuüvyz")
NEEDS_READING = re.compile(
    r"[0-9%€₺$£°²³@#/&+=×]"
    r"|[A-ZÇĞİÖŞÜ]{2,}"
    r"|\b[IVXLCDM]+\.(?=\s)"
    r"|(?<!\w)(?:Dr|Prof|Doç|Av|Sn|Cad|Mah|Sok|No|Apt|Blk|vb|vs|örn|bkz|St|Mr|Mrs|sa|dk|sn|ml|mg|kg|km|cm|mm)\.?(?=[\s:,;]|$)"
)
SPACE_PATTERN = re.compile(r"\s+")
MAX_SHARED_NGRAM_ROWS = 2
NGRAM_SIZE = 6
NEAR_DUPLICATE_RATIO = 0.9


def word_count(text: str) -> int:
    """Count whitespace tokens that contain at least one letter or digit."""
    return sum(1 for token in text.split() if any(character.isalnum() for character in token))


def needs_reading(text: str) -> bool:
    """Return whether the text still contains digits, symbols, abbreviations or acronyms to normalize."""
    return bool(NEEDS_READING.search(text))


def _normalized_text(value: str) -> str:
    return SPACE_PATTERN.sub(" ", value.casefold()).strip(" .,!?:;\"'“”‘’…—-")


def _words(text: str) -> list[str]:
    return [token for token in re.findall(r"\w+", text.casefold()) if token]


def _validate_row(row: Any, *, line_number: int) -> None:
    where = f"line {line_number}"
    if not isinstance(row, dict):
        raise PromptBankError(f"{where}: expected a JSON object")
    missing = sorted(REQUIRED_FIELDS - row.keys())
    if missing:
        raise PromptBankError(f"{where}: missing fields: {', '.join(missing)}")
    for name in ("id", "text", "category", "length_bucket", "style", "version", "review_status"):
        if not isinstance(row[name], str) or not row[name].strip():
            raise PromptBankError(f"{where}: {name} must be a non-empty string")
    text = row["text"]
    if row["version"] != VERSION:
        raise PromptBankError(f"{where}: version must be {VERSION}")
    if row["review_status"] not in REVIEW_STATUSES:
        raise PromptBankError(f"{where}: review_status must be one of {sorted(REVIEW_STATUSES)}")
    if row["category"] not in CATEGORY_QUOTAS:
        raise PromptBankError(f"{where}: unknown category {row['category']!r}")
    if row["length_bucket"] not in LENGTH_RANGES:
        raise PromptBankError(f"{where}: unknown length bucket {row['length_bucket']!r}")
    if row["style"] not in STYLES:
        raise PromptBankError(f"{where}: unknown style {row['style']!r}")
    if text != text.strip() or text != unicodedata.normalize("NFC", text):
        raise PromptBankError(f"{where}: text must be NFC with no surrounding whitespace")
    if any(unicodedata.category(character) == "Mn" for character in text):
        raise PromptBankError(f"{where}: text contains a combining mark")
    if any(character in text for character in "\n\r\t"):
        raise PromptBankError(f"{where}: text contains control whitespace")
    minimum, maximum = LENGTH_RANGES[row["length_bucket"]]
    words = word_count(text)
    if not minimum <= words <= maximum:
        raise PromptBankError(f"{where}: {words} words does not match {row['length_bucket']} ({minimum}-{maximum})")
    phenomena = row["phenomena"]
    if not isinstance(phenomena, list) or not 1 <= len(phenomena) <= 4 or len(set(phenomena)) != len(phenomena):
        raise PromptBankError(f"{where}: phenomena must be 1-4 unique tags")
    unknown = sorted(set(phenomena) - PHENOMENA)
    if unknown:
        raise PromptBankError(f"{where}: unknown phenomena: {', '.join(unknown)}")
    if needs_reading(text):
        found = NEEDS_READING.findall(text)
        raise PromptBankError(f"{where}: text must be fully normalized, found {found}")
    readings = row["expected_readings"]
    if readings is None:
        pass
    elif (
        not isinstance(readings, list)
        or not readings
        or any(not isinstance(reading, str) or not reading.strip() for reading in readings)
    ):
        raise PromptBankError(f"{where}: expected_readings must be null or a non-empty string list")
    elif any(re.search(r"[0-9]", reading) for reading in readings):
        raise PromptBankError(f"{where}: expected_readings must spell out every digit")
    written_form = row["written_form"]
    if written_form is not None and (not isinstance(written_form, str) or not written_form.strip()):
        raise PromptBankError(f"{where}: written_form must be null or a non-empty string")
    if not isinstance(row["hard"], bool):
        raise PromptBankError(f"{where}: hard must be a boolean")
    if row["pair_id"] is not None and (not isinstance(row["pair_id"], str) or not row["pair_id"].strip()):
        raise PromptBankError(f"{where}: pair_id must be null or a non-empty string")


def load_and_validate_prompt_bank_v2(path: Path) -> PromptBankSummary:
    """Validate the v2 schema, quotas, IDs, pairs, originality checks, and alphabet coverage."""
    raw = path.read_bytes()
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(raw.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise PromptBankError(f"line {line_number}: invalid JSON") from error
        _validate_row(row, line_number=line_number)
        rows.append(row)

    expected_count = sum(sum(buckets.values()) for buckets in CATEGORY_QUOTAS.values())
    if len(rows) != expected_count:
        raise PromptBankError(f"expected {expected_count} prompts, found {len(rows)}")
    ids = [row["id"] for row in rows]
    if ids != [f"{ID_PREFIX}{index:04d}" for index in range(1, expected_count + 1)]:
        raise PromptBankError(f"prompt IDs must be unique, ordered, and contiguous from {ID_PREFIX}0001")

    cells = Counter((row["category"], row["length_bucket"]) for row in rows)
    for category, buckets in CATEGORY_QUOTAS.items():
        for bucket, quota in buckets.items():
            if cells[(category, bucket)] != quota:
                raise PromptBankError(
                    f"quota mismatch for {category}/{bucket}: expected {quota}, found {cells[(category, bucket)]}"
                )

    pairs: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["pair_id"] is not None:
            pairs[row["pair_id"]].append(row)
    for pair_id, members in pairs.items():
        if len(members) != 2 or members[0]["category"] != members[1]["category"]:
            raise PromptBankError(f"pair {pair_id!r} must have exactly two rows in the same category")

    normalized = [_normalized_text(row["text"]) for row in rows]
    if len(normalized) != len(set(normalized)):
        raise PromptBankError("prompt texts must be unique after normalization")
    for left_index, left in enumerate(normalized):
        for right_index in range(left_index + 1, len(normalized)):
            right = normalized[right_index]
            if rows[left_index]["pair_id"] is not None and rows[left_index]["pair_id"] == rows[right_index]["pair_id"]:
                continue
            if min(len(left), len(right)) >= 24 and SequenceMatcher(None, left, right).ratio() >= NEAR_DUPLICATE_RATIO:
                raise PromptBankError(f"near-duplicate prompts: {ids[left_index]} and {ids[right_index]}")

    ngram_rows: defaultdict[tuple[str, ...], set[str]] = defaultdict(set)
    for row in rows:
        words = _words(row["text"])
        for start in range(len(words) - NGRAM_SIZE + 1):
            ngram_rows[tuple(words[start : start + NGRAM_SIZE])].add(row["id"])
    for ngram, owners in ngram_rows.items():
        if len(owners) > MAX_SHARED_NGRAM_ROWS:
            owner_list = ", ".join(sorted(owners))
            raise PromptBankError(f"clause reused in {len(owners)} rows ({owner_list}): {' '.join(ngram)}")

    letters = {character for row in rows for character in row["text"].casefold() if character.isalpha()}
    missing_letters = sorted(TURKISH_ALPHABET - letters)
    if missing_letters:
        raise PromptBankError(f"missing Turkish letters: {', '.join(missing_letters)}")

    return PromptBankSummary(
        count=len(rows),
        sha256=hashlib.sha256(raw).hexdigest(),
        categories=dict(Counter(str(row["category"]) for row in rows)),
        lengths=dict(Counter(str(row["length_bucket"]) for row in rows)),
    )
