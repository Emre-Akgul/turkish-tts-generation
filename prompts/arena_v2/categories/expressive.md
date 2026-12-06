# Category: expressive (Emotion and expressiveness)

**Goal:** test whether a model can carry emotion and expressive prosody, not just read words.

## Must cover across the batch
- Interjections in at least 4 rows: Eyvah!, Vay be!, Of ya!, Aman!, Hadi ya!, Oley!, Tüh!, Hay Allah!, Yuh!
- At least 2 rows each for joy or excitement, anger or frustration, and sadness or regret.
- At least 1 sarcastic row and 1 urgent row ("Çabuk, kapıyı tut!").
- At least 1 whispered or secretive row (style `whisper`, for example "Sessiz ol, bebek yeni uyudu.").
- The micro rows should be standalone exclamations.
- Set `style` carefully. It is the main analysis field for this category.

## Tags to use
exclamation, interjection, emotion_joy, emotion_anger, emotion_sadness, sarcasm, urgency.

## Seed examples (for tone only, do not copy)
- Eyvah! Fırında börek vardı!
- Keşke o gün ona bir şey söyleseydim...

## Avoid
Profanity, threats, melodrama, and emotion that only exists in a stage direction (no "(gülerek)").
