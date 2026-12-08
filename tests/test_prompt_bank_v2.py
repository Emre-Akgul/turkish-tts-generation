"""Arena v2 prompt-bank validation tests."""

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from turkish_tts_generation.prompt_bank import PromptBankError, main
from turkish_tts_generation.prompt_bank_v2 import (
    CATEGORY_QUOTAS,
    LENGTH_RANGES,
    PHENOMENA,
    STYLES,
    load_and_validate_prompt_bank_v2,
    needs_reading,
    word_count,
)

ROOT = Path(__file__).parents[1]
PROMPT_BANK = ROOT / "data" / "turkish_arena_v2.jsonl"
SPEC = ROOT / "prompts" / "arena_v2" / "spec.yaml"


def _rows() -> list[dict[str, Any]]:
    return [json.loads(line) for line in PROMPT_BANK.read_text(encoding="utf-8").splitlines()]


def _write(tmp_path: Path, rows: list[dict[str, Any]]) -> Path:
    path = tmp_path / "bank.jsonl"
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return path


def test_v2_prompt_bank_contract() -> None:
    summary = load_and_validate_prompt_bank_v2(PROMPT_BANK)

    assert summary.count == 138
    assert summary.lengths == {"micro": 10, "short": 44, "medium": 49, "long": 25, "xlong": 10}
    assert len(summary.sha256) == 64


def test_spec_matches_validator_constants() -> None:
    spec = yaml.safe_load(SPEC.read_text(encoding="utf-8"))

    assert spec["categories"] == CATEGORY_QUOTAS
    assert {name: tuple(bounds) for name, bounds in spec["length_buckets"].items()} == LENGTH_RANGES
    assert set(spec["phenomena"]) == PHENOMENA
    assert len(spec["phenomena"]) == len(PHENOMENA)
    assert set(spec["styles"]) == STYLES
    assert spec["total"] == sum(sum(buckets.values()) for buckets in CATEGORY_QUOTAS.values())


def test_every_category_has_a_brief() -> None:
    briefs = {path.stem for path in (SPEC.parent / "categories").glob("*.md")}

    assert briefs == set(CATEGORY_QUOTAS)


def test_cli_dispatches_on_version(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([str(PROMPT_BANK)]) == 0
    assert capsys.readouterr().out.startswith("prompts=138 ")


def test_word_count_ignores_punctuation_tokens() -> None:
    assert word_count("— Biletin var mı? — Yok.") == 4
    assert word_count("Saat 08.30 oldu.") == 3


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Saat 08.30 oldu.", True),
        ("TBMM'de toplandılar.", True),
        ("%15 indirim", True),
        ("Prof. Dr. Ayşe Kaya", True),
        ("XIX. yüzyıl", True),
        ("Nato'nun karargâhı", False),
        ("Netflix'te izledim", False),
        ("Hadi canım!", False),
    ],
)
def test_needs_reading(text: str, expected: bool) -> None:
    assert needs_reading(text) is expected


def test_rejects_combining_dot(tmp_path: Path) -> None:
    rows = _rows()
    rows[0]["text"] = rows[0]["text"].replace("i", "i̇", 1)

    with pytest.raises(PromptBankError, match="NFC|combining"):
        load_and_validate_prompt_bank_v2(_write(tmp_path, rows))


@pytest.mark.parametrize(
    "written", ["Saat 08.30'da geldi.", "Dr. Ayşe geldi.", "TBMM'de toplandılar.", "III. Selim geldi."]
)
def test_rejects_unnormalized_text(tmp_path: Path, written: str) -> None:
    rows = _rows()
    row = next(row for row in rows if row["length_bucket"] == "xlong" and word_count(row["text"]) < 140)
    row["text"] = written + " " + row["text"]

    with pytest.raises(PromptBankError, match="fully normalized"):
        load_and_validate_prompt_bank_v2(_write(tmp_path, rows))


def test_every_text_is_normalized() -> None:
    assert not [row["id"] for row in _rows() if needs_reading(row["text"])]


def test_rejects_reused_filler_clause(tmp_path: Path) -> None:
    rows = _rows()
    tail = "bu küçük ayrıntı hepimizin çok hoşuna gitti"
    padded = [row for row in rows if row["length_bucket"] == "medium" and word_count(row["text"]) <= 15][:3]
    for row in padded:
        row["text"] = row["text"].rstrip(".!?") + ", " + tail + "."

    with pytest.raises(PromptBankError, match="clause reused"):
        load_and_validate_prompt_bank_v2(_write(tmp_path, rows))


def test_rejects_broken_pair(tmp_path: Path) -> None:
    rows = _rows()
    paired = next(row for row in rows if row["pair_id"])
    paired["pair_id"] = "orphan"

    with pytest.raises(PromptBankError, match="pair"):
        load_and_validate_prompt_bank_v2(_write(tmp_path, rows))


def test_rejects_wrong_bucket(tmp_path: Path) -> None:
    rows = _rows()
    row = next(row for row in rows if row["length_bucket"] == "short")
    row["length_bucket"] = "long"

    with pytest.raises(PromptBankError, match="does not match"):
        load_and_validate_prompt_bank_v2(_write(tmp_path, rows))


def test_ids_may_skip_retired_rows_but_must_increase(tmp_path: Path) -> None:
    rows = _rows()
    rows[0], rows[1] = rows[1], rows[0]

    with pytest.raises(PromptBankError, match="strictly increasing"):
        load_and_validate_prompt_bank_v2(_write(tmp_path, rows))
