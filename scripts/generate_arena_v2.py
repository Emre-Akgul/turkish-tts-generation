# /// script
# requires-python = ">=3.10"
# dependencies = ["anthropic>=1.0", "pyyaml>=6.0"]
# ///
"""Generate the Turkish TTS Arena v2 prompt bank with Claude agents.

Pipeline, per category (categories run in parallel):

1. A generator agent (``prompts/arena_v2/generator_system.md`` + the category brief) writes rows for every
   length bucket that still has open quota.
2. Local checks reject rows with the wrong length, unknown tags, unnormalized text, or duplicates; a row that
   fits another open bucket is moved there.
3. A reviewer agent (``prompts/arena_v2/reviewer_system.md``) returns keep / fix / reject for each row.
4. Open quota is refilled and reviewed again, up to ``--max-rounds`` times.

Finally all categories are merged in spec order, IDs are assigned, and the bank is validated with the same
checks as ``make validate-prompts-v2``. Reviewer notes go to a sidecar ``*.notes.jsonl`` for human review.

Usage::

    ant auth login   # or set ANTHROPIC_API_KEY
    uv run scripts/generate_arena_v2.py --out data/turkish_arena_v2.jsonl
    uv run scripts/generate_arena_v2.py --categories numbers phonology --resume   # redo two categories
"""

from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import anthropic
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from turkish_tts_generation.prompt_bank import PromptBankError  # noqa: E402
from turkish_tts_generation.prompt_bank_v2 import (  # noqa: E402
    BUCKET_ORDER,
    load_and_validate_prompt_bank_v2,
    needs_reading,
    word_count,
)

PROMPT_DIR = REPO / "prompts" / "arena_v2"
MODEL = "claude-opus-5-5"
ROW_FIELDS = ("text", "length_bucket", "phenomena", "expected_readings", "style", "hard", "pair_id", "note")


def _row_schema(spec: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "text": {"type": "string"},
            "length_bucket": {"type": "string", "enum": list(spec["length_buckets"])},
            "phenomena": {"type": "array", "items": {"type": "string", "enum": spec["phenomena"]}},
            "expected_readings": {"anyOf": [{"type": "array", "items": {"type": "string"}}, {"type": "null"}]},
            "style": {"type": "string", "enum": spec["styles"]},
            "hard": {"type": "boolean"},
            "pair_id": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            "note": {"type": "string"},
        },
        "required": list(ROW_FIELDS),
        "additionalProperties": False,
    }


def _generator_schema(spec: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {"rows": {"type": "array", "items": _row_schema(spec)}},
        "required": ["rows"],
        "additionalProperties": False,
    }


def _reviewer_schema(spec: dict[str, Any]) -> dict[str, Any]:
    verdict = {
        "type": "object",
        "properties": {
            "index": {"type": "integer"},
            "verdict": {"type": "string", "enum": ["keep", "fix", "reject"]},
            "reason": {"type": "string"},
            "fixed_row": {"anyOf": [_row_schema(spec), {"type": "null"}]},
        },
        "required": ["index", "verdict", "reason", "fixed_row"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {"verdicts": {"type": "array", "items": verdict}},
        "required": ["verdicts"],
        "additionalProperties": False,
    }


@dataclass
class CategoryState:
    """Accepted rows and review history for one category."""

    name: str
    quota: dict[str, int]
    rows: list[dict[str, Any]] = field(default_factory=list)
    log: list[dict[str, Any]] = field(default_factory=list)

    def open_quota(self) -> dict[str, int]:
        have = Counter(row["length_bucket"] for row in self.rows)
        return {bucket: need - have[bucket] for bucket, need in self.quota.items() if need - have[bucket] > 0}


class Agents:
    """Thin wrapper around the two Claude agents."""

    def __init__(self, client: anthropic.Anthropic, spec: dict[str, Any], effort: str) -> None:
        self.client = client
        self.spec = spec
        self.effort = effort
        self.generator_system = (PROMPT_DIR / "generator_system.md").read_text(encoding="utf-8")
        self.reviewer_system = (PROMPT_DIR / "reviewer_system.md").read_text(encoding="utf-8")
        self.vocabulary = ", ".join(spec["phenomena"])

    def _call(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        with self.client.beta.messages.stream(
            model=MODEL,
            max_tokens=64000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            thinking={"type": "adaptive"},
            output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": schema}},
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": user}],
        ) as stream:
            message = stream.get_final_message()
        if message.stop_reason == "refusal":
            raise RuntimeError(f"request refused: {message.stop_details}")
        if message.stop_reason == "max_tokens":
            raise RuntimeError("response hit max_tokens; lower the batch size")
        text = next(block.text for block in message.content if block.type == "text")
        return json.loads(text)

    def generate(self, brief: str, need: dict[str, int], existing: list[str], feedback: list[str]) -> list[dict]:
        quota_lines = "\n".join(f"- {bucket}: {count}" for bucket, count in need.items())
        parts = [
            brief,
            f"## Rows to write now\n{quota_lines}\nTotal: {sum(need.values())}.",
            f"## Phenomenon vocabulary\n{self.vocabulary}",
        ]
        if existing:
            parts.append("## Already accepted in this category (do not repeat or paraphrase)\n" + "\n".join(existing))
        if feedback:
            parts.append("## Reviewer feedback on rejected rows (avoid these mistakes)\n" + "\n".join(feedback))
        return self._call(self.generator_system, "\n\n".join(parts), _generator_schema(self.spec))["rows"]

    def review(self, brief: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        listing = "\n".join(json.dumps({"index": i, **row}, ensure_ascii=False) for i, row in enumerate(rows))
        user = f"{brief}\n\n## Phenomenon vocabulary\n{self.vocabulary}\n\n## Candidate rows\n{listing}"
        return self._call(self.reviewer_system, user, _reviewer_schema(self.spec))["verdicts"]


def check_row(row: dict[str, Any], spec: dict[str, Any], open_quota: dict[str, int]) -> str | None:
    """Normalize a candidate row in place; return a rejection reason or None."""
    text = unicodedata.normalize("NFC", " ".join(str(row.get("text", "")).split()))
    row["text"] = text
    if not text:
        return "empty text"
    if any(unicodedata.category(character) == "Mn" for character in text):
        return "combining mark in text"
    words = word_count(text)
    actual = (
        next(name for name, (low, high) in spec["length_buckets"].items() if low <= words <= high)
        if (1 <= words <= 150)
        else None
    )
    if actual is None:
        return f"{words} words is outside every bucket"
    if actual != row.get("length_bucket"):
        if open_quota.get(actual, 0) <= 0:
            return f"{words} words is {actual}, not {row.get('length_bucket')}, and {actual} is full"
        row["length_bucket"] = actual
    if open_quota.get(row["length_bucket"], 0) <= 0:
        return f"bucket {row['length_bucket']} is already full"
    tags = row.get("phenomena") or []
    if not 1 <= len(tags) <= 4 or len(set(tags)) != len(tags) or set(tags) - set(spec["phenomena"]):
        return "phenomena must be 1-4 known unique tags"
    if needs_reading(text):
        return "text is not fully normalized (digits, symbols, abbreviations or acronyms remain)"
    readings = row.get("expected_readings")
    if readings and any(any(c.isdigit() for c in reading) for reading in readings):
        return "expected_readings contain digits"
    return None


def run_category(name: str, state: CategoryState, agents: Agents, max_rounds: int, work: Path) -> CategoryState:
    brief = (PROMPT_DIR / "categories" / f"{name}.md").read_text(encoding="utf-8")
    feedback: list[str] = []
    for round_number in range(1, max_rounds + 1):
        need = state.open_quota()
        if need:
            existing = [row["text"] for row in state.rows]
            candidates = agents.generate(brief, need, existing, feedback[-20:])
            seen = {" ".join(row["text"].casefold().split()) for row in state.rows}
            fresh: list[dict[str, Any]] = []
            for candidate in candidates:
                reason = check_row(candidate, agents.spec, state.open_quota() | {})
                key = " ".join(candidate["text"].casefold().split())
                if reason is None and key in seen:
                    reason = "duplicate text"
                state.log.append({"round": round_number, "stage": "local", "text": candidate["text"], "reason": reason})
                if reason is None:
                    seen.add(key)
                    fresh.append(candidate)
                    state.rows.append(candidate)
            pending = fresh
        else:
            pending = []
        if pending:
            verdicts = {v["index"]: v for v in agents.review(brief, pending)}
            for index, row in enumerate(pending):
                verdict = verdicts.get(index, {"verdict": "keep", "reason": "no verdict returned", "fixed_row": None})
                entry = {"round": round_number, "stage": "review", "text": row["text"], **verdict}
                state.log.append(entry)
                if verdict["verdict"] == "reject":
                    state.rows.remove(row)
                    feedback.append(f"- {row['text']} -> {verdict['reason']}")
                elif verdict["verdict"] == "fix" and verdict.get("fixed_row"):
                    fixed = dict(verdict["fixed_row"])
                    state.rows.remove(row)
                    reason = check_row(fixed, agents.spec, state.open_quota())
                    if reason is None:
                        fixed["note"] = f"{fixed.get('note', '')} [reviewer fix: {verdict['reason']}]".strip()
                        state.rows.append(fixed)
                    else:
                        feedback.append(f"- {row['text']} -> fix failed local check: {reason}")
        (work / f"{name}.json").write_text(
            json.dumps({"rows": state.rows, "log": state.log}, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        if not state.open_quota():
            break
    if state.open_quota():
        print(f"[{name}] still missing {state.open_quota()} after {max_rounds} rounds", file=sys.stderr)
    else:
        print(f"[{name}] done: {len(state.rows)} rows", file=sys.stderr)
    return state


def assemble(spec: dict[str, Any], states: dict[str, CategoryState]) -> tuple[list[dict], list[dict]]:
    rows: list[dict[str, Any]] = []
    notes: list[dict[str, Any]] = []
    for category in spec["categories"]:
        pair_sizes = Counter(row.get("pair_id") for row in states[category].rows if row.get("pair_id"))
        for row in states[category].rows:
            if row.get("pair_id") and pair_sizes[row["pair_id"]] != 2:
                row["pair_id"] = None  # the partner was rejected, so this row stands alone
        ordered = sorted(states[category].rows, key=lambda row: BUCKET_ORDER.index(row["length_bucket"]))
        for row in ordered:
            identifier = f"{spec['id_prefix']}{len(rows) + 1:04d}"
            rows.append(
                {
                    "id": identifier,
                    "text": row["text"],
                    "category": category,
                    "length_bucket": row["length_bucket"],
                    "phenomena": row["phenomena"],
                    "expected_readings": row["expected_readings"] or None,
                    "style": row["style"],
                    "hard": bool(row["hard"]),
                    "pair_id": f"{category}-{row['pair_id']}" if row.get("pair_id") else None,
                    "written_form": None,
                    "version": spec["version"],
                    "review_status": "llm_reviewed",
                }
            )
            notes.append({"id": identifier, "note": row.get("note", "")})
    return rows, notes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=REPO / "data" / "turkish_arena_v2.jsonl")
    parser.add_argument("--categories", nargs="*", help="only (re)generate these categories")
    parser.add_argument("--resume", action="store_true", help="reuse finished categories from the work directory")
    parser.add_argument("--work-dir", type=Path, default=REPO / "outputs" / "arena_v2_work")
    parser.add_argument("--max-rounds", type=int, default=4)
    parser.add_argument("--effort", default="high", choices=["low", "medium", "high", "xhigh", "max"])
    parser.add_argument("--parallel", type=int, default=4)
    options = parser.parse_args(argv)

    spec = yaml.safe_load((PROMPT_DIR / "spec.yaml").read_text(encoding="utf-8"))
    options.work_dir.mkdir(parents=True, exist_ok=True)
    agents = Agents(anthropic.Anthropic(), spec, options.effort)

    states: dict[str, CategoryState] = {}
    todo: list[str] = []
    for name, quota in spec["categories"].items():
        state = CategoryState(name, {bucket: count for bucket, count in quota.items() if count})
        cached = options.work_dir / f"{name}.json"
        redo = options.categories is not None and name in options.categories
        if options.resume and cached.exists() and not redo:
            saved = json.loads(cached.read_text(encoding="utf-8"))
            state.rows, state.log = saved["rows"], saved["log"]
        if redo:
            state.rows, state.log = [], []
        states[name] = state
        if state.open_quota() and (options.categories is None or name in options.categories):
            todo.append(name)

    with ThreadPoolExecutor(max_workers=options.parallel) as pool:
        futures = {
            name: pool.submit(run_category, name, states[name], agents, options.max_rounds, options.work_dir)
            for name in todo
        }
        for name, future in futures.items():
            states[name] = future.result()

    missing = {name: state.open_quota() for name, state in states.items() if state.open_quota()}
    if missing:
        print(f"error: quota not met: {missing}. Re-run with --resume.", file=sys.stderr)
        return 1

    rows, notes = assemble(spec, states)
    options.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    notes_path = options.out.with_suffix(".notes.jsonl")
    notes_path.write_text("".join(json.dumps(n, ensure_ascii=False) + "\n" for n in notes), encoding="utf-8")
    try:
        summary = load_and_validate_prompt_bank_v2(options.out)
    except PromptBankError as error:
        print(f"error: generated bank fails validation: {error}", file=sys.stderr)
        print("Fix the reported rows, or re-run the affected categories with --categories ... --resume.")
        return 1
    print(f"prompts={summary.count} sha256={summary.sha256}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
