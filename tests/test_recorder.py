"""Human-reference recorder tests."""

import io
import json
import threading
import wave
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from turkish_tts_generation.io import read_manifest
from turkish_tts_generation.pipeline import audio_filename
from turkish_tts_generation.recorder import TakeStore, make_handler


def _wav(seconds: float = 0.5, rate: int = 16000) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(rate)
        file.writeframes(b"\x01\x00" * int(seconds * rate))
    return buffer.getvalue()


@pytest.fixture
def store(tmp_path: Path) -> TakeStore:
    bank = tmp_path / "bank.jsonl"
    rows = [
        {"id": "tr-arena-v2-0001", "text": "Merhaba.", "category": "news", "style": "neutral", "hard": False},
        {"id": "tr-arena-v2-0107", "text": "Nasılsın?", "category": "questions", "style": "conversational"},
    ]
    bank.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return TakeStore(bank, tmp_path / "outputs", "turkish-arena-v2", "human-reference", "emre")


def test_take_uses_pipeline_file_name_and_manifest_format(store: TakeStore) -> None:
    first = store.save("tr-arena-v2-0001", _wav(0.2))
    record = store.save("tr-arena-v2-0107", _wav(0.5))

    # The same name the model clips of tr-arena-v2-0001 have in outputs/turkish-arena-v2/<model>/audio/.
    assert Path(first.output_path).name == "00000000-tr-arena-v2-0001-25091a14.wav"
    assert Path(record.output_path).name == audio_filename("tr-arena-v2-0107", 1, "wav")
    assert Path(record.output_path).is_file()
    assert record.sample_rate == 16000
    assert record.duration_seconds == 0.5

    manifest = read_manifest(store.manifest_path)
    assert [row.sample_id for row in manifest] == ["tr-arena-v2-0001", "tr-arena-v2-0107"]
    assert manifest[0].status.value == "succeeded"
    assert manifest[0].raw_sha256 is not None
    assert manifest[0].target_name == "human-reference"


def test_rerecord_keeps_the_old_take_and_reload_restores_state(store: TakeStore) -> None:
    store.save("tr-arena-v2-0001", _wav(0.3))
    store.save("tr-arena-v2-0001", _wav(0.6))

    assert len(list(store.replaced_dir.iterdir())) == 1
    reloaded = TakeStore(store.prompts_path, store.target_dir.parent.parent, "turkish-arena-v2", "human-reference", "x")
    done = {row["id"]: row["done"] for row in reloaded.summary()}
    assert done == {"tr-arena-v2-0001": True, "tr-arena-v2-0107": False}
    assert reloaded.records["tr-arena-v2-0001"].duration_seconds == 0.6

    reloaded.delete("tr-arena-v2-0001")
    assert read_manifest(store.manifest_path) == []


def test_rejects_non_wav_and_empty_takes(store: TakeStore) -> None:
    with pytest.raises(ValueError):
        store.save("tr-arena-v2-0001", b"not audio")
    with pytest.raises(ValueError):
        store.save("tr-arena-v2-0001", _wav(0))


def test_http_round_trip(store: TakeStore) -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(store))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        connection = HTTPConnection("127.0.0.1", server.server_port)
        connection.request("GET", "/")
        assert b"Prompt recorder" in connection.getresponse().read()

        audio = _wav(0.4)
        connection.request("PUT", "/api/takes/tr-arena-v2-0107", body=audio, headers={"X-Input-Device": "USB%20Mic"})
        response = connection.getresponse()
        assert response.status == 200, response.read()
        response.read()
        assert store.records["tr-arena-v2-0107"].generation_options == {
            "source": "human",
            "speaker": "emre",
            "browser_processing": False,
            "input_device": "USB Mic",
        }

        connection.request("GET", "/api/prompts")
        prompts = json.loads(connection.getresponse().read())["prompts"]
        assert [row["done"] for row in prompts] == [False, True]

        connection.request("GET", "/audio/tr-arena-v2-0107.wav")
        assert connection.getresponse().read() == audio

        connection.request("PUT", "/api/takes/unknown", body=audio)
        response = connection.getresponse()
        response.read()
        assert response.status == 404
    finally:
        server.shutdown()
        server.server_close()
