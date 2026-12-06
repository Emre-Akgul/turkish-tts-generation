# Turkish TTS Arena Prompt Banks

## v2: `turkish_arena_v2.jsonl`

200 original Turkish utterances, in 14 categories, each chosen because it separates strong TTS models from weak ones: code-switching, phonology, conversation, questions, numbers, emotion, dates/money/units, abbreviations, long-form, news, dialogue, names/places, punctuation, and assistant/announcements. The category and length quotas are in [`prompts/arena_v2/spec.yaml`](../prompts/arena_v2/spec.yaml).

Claude generator agents wrote the rows, one agent per category, and Claude reviewer agents checked them (`review_status: llm_reviewed`). Nobody has done a native human review yet. See [`prompts/arena_v2/README.md`](../prompts/arena_v2/README.md) for how the bank is generated.

| Field | Meaning |
| --- | --- |
| `text` | What the models receive. Never altered. |
| `category`, `length_bucket` | Quota cell. Buckets are measured in words: micro 1–3, short 4–10, medium 11–25, long 26–60, xlong 61–150. |
| `phenomena` | 1–4 tags from a closed vocabulary, used for analysis by phenomenon. |
| `expected_readings` | Standard spoken form for colloquial-spelling rows, otherwise `null`. Diagnostic only; never synthesized. |
| `written_form` | The original written form (with digits, symbols or acronyms) for rows whose `text` was normalized, otherwise `null`. Diagnostic only; never synthesized. |
| `style` | The natural delivery (neutral, conversational, excited, angry, sad, sarcastic, whisper, formal). For analysis only. |
| `hard` | Rows that the generator expects many models to get wrong (61 of 200). |
| `pair_id` | Links the two halves of a minimal pair (mI focus, comma meaning, circumflex). |

`turkish_arena_v2.notes.jsonl` has the generator's one-line note and the reviewer's verdict for each ID. Validate the bank with `make validate-prompts-v2`.

## v1: `turkish_arena_v1.jsonl`

240 original Turkish utterances for blind, pairwise TTS evaluation. The texts have automated structural validation but have not yet been reviewed by native human annotators.

The `expected_reading` field is diagnostic metadata. It is never substituted for `text` during synthesis.

## License

To the extent possible under law, the authors dedicate the prompt-bank text and metadata (v1 and v2) to the public domain under CC0 1.0. See `LICENSE-CC0`.
