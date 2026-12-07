# Category: codeswitch (Loanwords and code-switching)

**Goal:** test how models handle the non-Turkish words that fill everyday Turkish today, and above all whether the **Turkish suffix after a foreign word follows its pronunciation, not its spelling**. This is the most common failure of Turkish TTS in production.

## Must cover across the batch
- At least 5 rows with a foreign proper name plus a suffix, where spelling and pronunciation disagree (Shakespeare'in, Michael'ın, Bordeaux'dan, Renault'su, Google'a, iPhone'umu, Chicago'da, Wi-Fi'a).
- At least 4 rows with English tech or work jargon used with Turkish light verbs (deploy etmek, merge'lemek, call'a girmek, feedback vermek, toplantıyı schedule etmek).
- At least 3 rows with brands, apps or platforms (Netflix, WhatsApp, Spotify, Instagram, Zoom, YouTube).
- At least 2 rows with social media jargon (story, reels, mesaj atmak, takipçi, like; no acronyms such as DM).
- At least 2 rows with older French or English loans whose reading is not obvious from the spelling (show, jeton, cheesecake, latte, croissant).
- Mix registers: office Slack talk, teenager talk, a parent talking about apps, a podcast intro.

## Tags to use
english_term, brand_name, foreign_name_suffix, loan_suffix_harmony, tech_jargon, social_media_jargon (and others where they apply).

## Seed examples (for tone only, do not copy)
- Toplantıyı Zoom'dan yapalım, linki WhatsApp grubuna atarım.
- Bu feature'ı bir sonraki sprint'e alalım mı?
- Arkadaşım Bordeaux'dan döndü, Renault'sunu da orada satmış.

## Avoid
Inventing hybrid forms nobody uses, using foreign words that have a common Turkish equivalent everyone says instead, and stacking more than three foreign words in one short sentence.
