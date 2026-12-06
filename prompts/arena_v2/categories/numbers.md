# Category: numbers (Numbers)

**Goal:** test how models speak number words, not number normalization. Every number is already written out in words in `text` (beşte, altıda, kırkı, üçüncü, binden, iki buçuk milyon). Never write digits or Roman numerals.

## Must cover across the batch
- numeral_suffix_harmony in at least 6 rows, with varied suffixes (-de/-da/-te/-ta, -den/-dan, -e/-a, -i/-ı/-u/-ü, -in/-ın, -lik/-lık).
- At least 2 rows with ordinals (üçüncü kat, beşinci sıra).
- At least 2 rows with historical ordinals written out (on dokuzuncu yüzyıl, İkinci Dünya Savaşı, Üçüncü Selim).
- At least 1 row each with, all in words: fractions (dörtte üç, yarım), decimals (dört virgül yetmiş beş), ranges (üç beş gün, on on beş kişi), negative numbers (eksi on iki), large numbers (iki buçuk milyon, bir milyon iki yüz elli bin), a fictional phone number read in groups (sıfır beş yüz otuz iki, sıfır sıfır sıfır...), and sports scores (iki bir, doksan sekize seksen yedi).
- Natural contexts: sports, shopping, recipes, school, apartment numbers, statistics in daily talk.

## expected_readings
Always `null`: `text` is already the spoken form.

## Tags to use
cardinal, ordinal, roman_numeral, fraction, decimal, range, negative_number, large_number, phone_number, score, numeral_suffix_harmony.

## Avoid
Dates, times, money and units (they belong to datetime_money_units), and more than four numbers in one short row.
