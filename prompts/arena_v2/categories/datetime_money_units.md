# Category: datetime_money_units (Dates, times, money and units)

**Goal:** test normalization of dates, clock times, durations, money and units, including the suffixes attached to them.

## Must cover across the batch
- Dates in several formats: 29 Ekim 1923, 15.01.2027, 3/4/2026 (ambiguous; give both readings), and dates with suffixes (1 Mayıs'ta, 2030'a kadar).
- Clock times in both styles (08.30, 14:45, 23.55'te) with all common readings (sekiz buçuk / sekiz otuz).
- Durations (2 sa 15 dk, 45 dakikalık, 1,5 saat).
- Turkish money: 12,50 TL, ₺1.299,90, 75 kuruş, "350 bin TL".
- Foreign money: €, $, £ written as symbols before or after the number.
- Units and compound units: km/sa, m², m³, °C, mg, ml, kWh, GB, Mbps, kg/m².
- Percent in at least 2 rows (%18, %3,5'lik).
- Contexts: travel, bills, recipes, medicine dosage, weather, shopping, utilities.

## expected_readings
Required for every row, with every common variant included.

## Tags to use
date, year, clock_time, duration, currency_try, currency_foreign, unit, compound_unit, percent, numeral_suffix_harmony.

## Avoid
Exchange-rate claims, real prices attributed to real companies, and medical advice beyond generic dosing text.
