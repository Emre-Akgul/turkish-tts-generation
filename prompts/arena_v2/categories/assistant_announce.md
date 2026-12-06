# Category: assistant_announce (Assistant and public announcements)

**Goal:** a small control set of the clean, short, functional speech TTS is used for every day: voice assistants, navigation, app messages, and transit or safety announcements. Strong models should all do well here, and weak models should still be beatable.

## Must cover across the batch
- 3 micro commands or confirmations (Alarm kuruldu. / Rotayı başlat.).
- At least 2 navigation rows (100 metre sonra sağa dönün; ikinci çıkıştan devam edin).
- At least 2 transit or public announcements, with a platform, time or line number.
- At least 1 safety announcement.
- At least 1 assistant reply that asks a follow-up question.

## Tags to use
navigation, ui_message, transit_announcement, safety_announcement, plus normalization tags where digits appear.

## Avoid
The v1 style stock tails ("ayrıntılı bilgi için görevliye danışabilirsiniz") and over-polite filler.
