# Category: abbreviations (Abbreviations and symbols)

**Goal:** test how models speak institution names, letter names and spoken symbols. Acronyms are already resolved in `text`: word-acronyms are written as words (Nato'ya, Tübitak'ın, Odtü'de), letter-acronyms as lowercase letter names with the suffix on the last letter (a be deden, te be me meye, pe te teye), titles and address words in full (Profesör Doktor, Caddesi, numara), and symbols, URLs and emails as spoken (artı, et işareti, nokta com nokta te ar).

## Must cover across the batch
- At least 3 word-acronyms written as words (Nato, Aselsan, Tübitak, Toki, Unesco, Odtü).
- At least 4 letter-acronyms written as letter names (a be de, te be me me, te ha ye, te re te, a ve me, pe te te, se ge ka, ka de ve, ye ka se).
- acronym_suffix_harmony in at least 5 rows, with the suffix matching the spoken last letter.
- At least 3 full titles or address words (Profesör Doktor, Doçent, Avukat, Sayın, Caddesi, Mahallesi, Sokak, numara, Apartmanı, Blok, ve benzeri).
- At least 3 rows with spoken symbols, URLs, emails or hashtags (artı, bölü, et işareti, kare işareti, ornek nokta com nokta te ar), all fictional.

## expected_readings
Always `null`: `text` is already the spoken form.

## Tags to use
acronym_letters, acronym_word, acronym_suffix_harmony, title_abbreviation, address_abbreviation, symbol, url, email, hashtag.

## Avoid
Invented acronyms, real personal emails, and political party abbreviations.
