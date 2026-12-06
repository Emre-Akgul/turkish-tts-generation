# Category: numbers (Numbers)

**Goal:** test number normalization. The hardest part of Turkish is the **suffix after a numeral**, which must agree with the spoken number (5'te → beşte, 6'da → altıda, 40'ı → kırkı, 3'üncü → üçüncü, 1000'den → binden).

## Must cover across the batch
- numeral_suffix_harmony in at least 6 rows, with varied suffixes (-de/-da/-te/-ta, -den/-dan, -e/-a, -i/-ı/-u/-ü, -in/-ın, -lik/-lık).
- At least 2 rows with ordinals in both styles (3. kat, 3'üncü kat, 5'inci).
- At least 2 rows with Roman numerals (XIX. yüzyıl, II. Dünya Savaşı, III. Selim, Bölüm IV).
- At least 1 row each with: fractions (½, 3/4, "üçte bir" as digits), decimals with a comma (4,75), ranges (3-5 gün, 10–15 kişi), negative numbers (-12), large numbers (2,5 milyon, 1.250.000), fictional phone numbers (0532 000 12 34), and sports scores (2-1, 98-87).
- Natural contexts: sports, shopping, recipes, school, apartment numbers, statistics in daily talk.

## expected_readings
Required for every row. Give all common variants (3/4 → "dörtte üç"; 0532 → "sıfır beş yüz otuz iki" and "sıfır beş üç iki").

## Tags to use
cardinal, ordinal, roman_numeral, fraction, decimal, range, negative_number, large_number, phone_number, score, numeral_suffix_harmony.

## Avoid
Dates, times, money and units (they belong to datetime_money_units), and more than four numbers in one short row.
