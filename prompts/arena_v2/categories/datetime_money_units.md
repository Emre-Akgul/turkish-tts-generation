# Category: datetime_money_units (Dates, times, money and units)

**Goal:** test how models speak dates, clock times, durations, money and units once they are written out in words. Never write digits, symbols or unit abbreviations; `text` is the spoken form (yirmi dokuz Ekim bin dokuz yüz yirmi üç, sekiz buçukta, on iki lira elli kuruş, saatte doksan kilometre, yüzde on sekiz).

## Must cover across the batch
- Dates with suffixes (bir Mayıs'ta, iki bin otuza kadar, on beş Ocak iki bin yirmi yedi).
- Clock times in both styles (sekiz buçuk, on dört kırk beş, gece yarısına beş kala).
- Durations (iki saat on beş dakika, kırk beş dakikalık, bir buçuk saat).
- Turkish money (on iki lira elli kuruş, bin iki yüz doksan dokuz lira doksan kuruş, üç yüz elli bin lira).
- Foreign money in words (avro, dolar, sterlin).
- Units and compound units in words (saatte kilometre, metrekare, metreküp, santigrat derece, miligram, mililitre, kilovatsaat, gigabayt, megabit).
- Percent in at least 2 rows (yüzde on sekiz, yüzde üç buçukluk).
- Contexts: travel, bills, recipes, medicine dosage, weather, shopping, utilities.

## expected_readings
Always `null`: `text` is already the spoken form.

## Tags to use
date, year, clock_time, duration, currency_try, currency_foreign, unit, compound_unit, percent, numeral_suffix_harmony.

## Avoid
Exchange-rate claims, real prices attributed to real companies, and medical advice beyond generic dosing text.
