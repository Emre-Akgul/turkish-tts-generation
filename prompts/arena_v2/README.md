# Arena v2 prompt generation

This directory holds everything used to generate `data/turkish_arena_v2.jsonl` with Claude agents.

| File | Role |
| --- | --- |
| `spec.yaml` | Single source of truth: the 200-row quota per category and length bucket, the length ranges, styles, and the closed phenomenon vocabulary. |
| `generator_system.md` | System prompt for generator agents: what a good row is, the hard rules (no padding, no meta-text, measured length, TDK spelling, no real personal data), and the row fields. |
| `reviewer_system.md` | System prompt for reviewer agents: 8 checks and keep / fix / reject verdicts. |
| `categories/*.md` | One brief per category: its goal, the minimum coverage each phenomenon must get, tags, seed examples (tone only) and things to avoid. |
| `runs/2026-12-06-review-log.jsonl` | Reviewer verdicts from the run that produced the committed bank: 172 kept, 23 fixed, 5 rejected and replaced. |

## Pipeline

1. **Generate.** For each category, one generator agent gets `generator_system.md`, the category brief, the open quota and the vocabulary, and returns rows as structured JSON.
2. **Check locally.** Rows are rejected for wrong length, unknown tags, unnormalized text (digits, symbols, abbreviations or acronyms), combining marks, or duplicates. A row whose length fits another open bucket is moved there.
3. **Review.** A reviewer agent judges each row and returns keep, fix (with the corrected row) or reject (with a reason). Fixes go through the local checks again. Rejection reasons are fed back to the generator.
4. **Refill.** Open quota is regenerated and reviewed again, up to `--max-rounds` times.
5. **Assemble and validate.** Rows are ordered by spec category, then by bucket. IDs are assigned and the bank is validated by `turkish_tts_generation.prompt_bank_v2`. The validator checks schema, exact quotas, pairs, NFC/combining marks, near-duplicates, clauses reused in 3 or more rows (the v1 filler problem), and that all Turkish letters appear.

## Reproduce

```bash
ant auth login   # or set ANTHROPIC_API_KEY
make generate-prompts-v2                                   # all categories
uv run scripts/generate_arena_v2.py --categories numbers --resume   # redo one category
make validate-prompts-v2
```

The script uses `claude-opus-5-5` with adaptive thinking at `high` effort, structured outputs, and server-side refusal fallbacks. Work files are written to `outputs/arena_v2_work/` so that `--resume` can pick up after an interruption. LLM output is not deterministic, so a fresh run produces a different bank with the same shape.

The committed bank came from the same prompts, run as Claude Code subagents: 14 generators (one per category) and 2 reviewers (7 categories each). The final assembly matches what `scripts/generate_arena_v2.py` produces from those reviewed rows.

## Before publishing

- [ ] Have a native speaker read every row aloud, check it against `notes.jsonl`, and set `review_status` to `native_reviewed`.
- [ ] Pilot-synthesize about 50 rows with 3 models from across the quality range, and confirm that the `hard` rows separate them.
