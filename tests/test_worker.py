"""Dependency-free worker helper tests."""

import random

from turkish_tts_generation.worker import _reference, _seed_everything


def test_reference_audio_is_optional_and_prefers_explicit_values() -> None:
    options = {"_default_reference_audio": "/models/default.wav"}

    assert _reference({}, options) == "/models/default.wav"
    assert _reference({}, {**options, "reference_audio": "/target.wav"}) == "/target.wav"
    assert _reference({"reference_audio": "/sample.wav"}, options) == "/sample.wav"


def test_seed_everything_seeds_standard_random() -> None:
    _seed_everything(17)
    first = random.random()
    _seed_everything(17)

    assert random.random() == first


class _FakeZonos:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def embed_speaker(self, _wav, _rate):
        return "embedding"

    def generate(self, _text, **kwargs):
        self.calls.append(kwargs)
        return type("Out", (), {"waveform": [0.1, 0.2], "sampling_rate": 2})()


def test_zonos3_uses_a_release_voice_instead_of_the_default_reference(tmp_path) -> None:
    from turkish_tts_generation.worker import Zonos3Backend

    backend = object.__new__(Zonos3Backend)
    backend.model = _FakeZonos()
    backend.sf = type("SF", (), {"write": staticmethod(lambda *_args: None)})
    backend._embeddings = {}
    backend.options = {"voice": "Cillian", "_default_reference_audio": "/missing.wav"}

    assert backend.generate({"text": "Merhaba", "output_path": str(tmp_path / "a.wav")}) == (2, 1.0)
    assert backend.model.calls[0]["voice"] == "Cillian"
    assert "speaker_embedding" not in backend.model.calls[0]
