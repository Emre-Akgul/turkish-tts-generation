# Category: punctuation (Punctuation and prosody)

**Goal:** test whether a model uses punctuation to shape pauses and phrasing, and whether it reads structure correctly.

## Must cover across the batch
- At least 2 meaning-changing-comma minimal pairs as separate rows sharing a `pair_id` ("Bakan, yardımcısı ve danışmanı geldi." / "Bakan yardımcısı ve danışmanı geldi.").
- At least 2 parenthetical rows.
- At least 2 rows with a dash aside (— eğer hava izin verirse —).
- At least 2 rows with an ellipsis showing hesitation or a trailing thought.
- At least 2 rows with a colon followed by a list or an explanation.
- At least 1 row with a numbered enumeration in text (1) ... 2) ...; birincisi..., ikincisi...).
- The xlong rows can be instructions or a notice with heavy punctuation.

## Tags to use
meaning_changing_comma, parenthetical, dash_aside, ellipsis, colon_list, enumeration.

## Avoid
Punctuation a real writer would never use, and overusing semicolons (at most 2 rows with ";").
