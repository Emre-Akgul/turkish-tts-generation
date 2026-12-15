"""Local browser UI for recording a human reading of a prompt bank.

Run ``uv run tts-record`` and open the printed URL. Each take is saved as a
16-bit mono WAV under ``outputs/<run>/<target>/audio/`` with the same file name
the generation pipeline gives that prompt, and ``manifest.jsonl`` beside it uses
the generation manifest format. The recordings are therefore one more target
directory next to the model outputs and can be published as another split.
"""

import argparse
import hashlib
import io
import json
import re
import shutil
import threading
import time
import wave
import webbrowser
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from urllib.parse import unquote, urlparse

from turkish_tts_generation.contracts import ManifestRecord, ManifestStatus
from turkish_tts_generation.io import read_manifest, write_manifest
from turkish_tts_generation.pipeline import audio_filename

MAX_TAKE_BYTES = 200 * 1024 * 1024
PROMPT_FIELDS = ("category", "length_bucket", "style", "hard", "phenomena", "expected_readings")


@dataclass(frozen=True, slots=True)
class Prompt:
    sample_id: str
    text: str
    source_index: int
    extra: dict


def load_prompts(path: Path) -> list[Prompt]:
    """Read a JSONL prompt bank; ``source_index`` is the row position, as in the pipeline."""
    prompts: list[Prompt] = []
    seen: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        sample_id, text = str(row["id"]), str(row["text"])
        if sample_id in seen:
            msg = f"duplicate prompt id {sample_id} in {path}"
            raise ValueError(msg)
        seen.add(sample_id)
        extra = {key: row.get(key) for key in PROMPT_FIELDS if key in row}
        prompts.append(Prompt(sample_id=sample_id, text=text, source_index=len(prompts), extra=extra))
    return prompts


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def wav_info(data: bytes) -> tuple[int, float]:
    """Return ``(sample_rate, duration_seconds)``; raise ``ValueError`` for anything but PCM WAV."""
    try:
        with wave.open(io.BytesIO(data), "rb") as file:
            rate, frames = file.getframerate(), file.getnframes()
    except (wave.Error, EOFError) as error:
        msg = f"not a PCM WAV file: {error}"
        raise ValueError(msg) from error
    if rate <= 0 or frames <= 0:
        msg = "empty recording"
        raise ValueError(msg)
    return rate, frames / rate


class TakeStore:
    """Prompt bank plus the target directory that holds one take per prompt."""

    def __init__(
        self,
        prompts_path: Path,
        output_root: Path,
        run_name: str,
        target_name: str,
        speaker: str,
    ) -> None:
        self.prompts_path = prompts_path
        self.prompts = load_prompts(prompts_path)
        self.by_id = {prompt.sample_id: prompt for prompt in self.prompts}
        self.prompt_bank_sha256 = _sha256(prompts_path.read_bytes())
        self.run_name = run_name
        self.target_name = target_name
        self.speaker = speaker
        self.target_dir = output_root / run_name / target_name
        self.audio_dir = self.target_dir / "audio"
        self.replaced_dir = self.target_dir / "replaced"
        self.manifest_path = self.target_dir / "manifest.jsonl"
        self._lock = threading.Lock()
        self.records: dict[str, ManifestRecord] = {
            record.sample_id: record
            for record in read_manifest(self.manifest_path)
            if record.sample_id in self.by_id and Path(record.output_path).is_file()
        }

    def audio_path(self, prompt: Prompt) -> Path:
        return self.audio_dir / audio_filename(prompt.sample_id, prompt.source_index, "wav")

    def summary(self) -> list[dict]:
        rows = []
        for prompt in self.prompts:
            record = self.records.get(prompt.sample_id)
            rows.append(
                {
                    "id": prompt.sample_id,
                    "text": prompt.text,
                    **prompt.extra,
                    "done": record is not None,
                    "duration_seconds": record.duration_seconds if record else None,
                }
            )
        return rows

    def save(self, sample_id: str, data: bytes, input_device: str | None = None) -> ManifestRecord:
        prompt = self.by_id[sample_id]
        sample_rate, duration = wav_info(data)
        path = self.audio_path(prompt)
        with self._lock:
            self.audio_dir.mkdir(parents=True, exist_ok=True)
            if path.is_file():
                # Keep every earlier take so a re-record can never lose a good one.
                self.replaced_dir.mkdir(parents=True, exist_ok=True)
                stamp = time.strftime("%Y%m%dT%H%M%S")
                shutil.move(path, self.replaced_dir / f"{path.stem}.{stamp}{path.suffix}")
            temporary = path.with_suffix(".wav.tmp")
            temporary.write_bytes(data)
            temporary.replace(path)
            options: dict[str, object] = {"source": "human", "speaker": self.speaker, "browser_processing": False}
            if input_device:
                options["input_device"] = input_device
            record = ManifestRecord(
                run_name=self.run_name,
                dataset_id="json",
                dataset_subset=None,
                dataset_revision=None,
                dataset_split="train",
                source_index=prompt.source_index,
                sample_id=prompt.sample_id,
                text=prompt.text,
                target_name=self.target_name,
                engine="human",
                model_id=f"human-{self.speaker}",
                output_path=str(path),
                status=ManifestStatus.SUCCEEDED,
                sample_rate=sample_rate,
                duration_seconds=round(duration, 3),
                prompt_bank_sha256=self.prompt_bank_sha256,
                generation_options=options,
                raw_sha256=_sha256(data),
            )
            self.records[sample_id] = record
            self._write_manifest()
        return record

    def delete(self, sample_id: str) -> None:
        prompt = self.by_id[sample_id]
        path = self.audio_path(prompt)
        with self._lock:
            if path.is_file():
                self.replaced_dir.mkdir(parents=True, exist_ok=True)
                stamp = time.strftime("%Y%m%dT%H%M%S")
                shutil.move(path, self.replaced_dir / f"{path.stem}.{stamp}{path.suffix}")
            self.records.pop(sample_id, None)
            self._write_manifest()

    def _write_manifest(self) -> None:
        ordered = sorted(self.records.values(), key=lambda record: record.source_index)
        write_manifest(self.manifest_path, ordered)


def _page() -> bytes:
    return resources.files("turkish_tts_generation").joinpath("recorder.html").read_bytes()


def make_handler(store: TakeStore) -> type[BaseHTTPRequestHandler]:
    take_route = re.compile(r"^/api/takes/([^/]+)$")
    audio_route = re.compile(r"^/audio/([^/]+)\.wav$")

    class Handler(BaseHTTPRequestHandler):
        server_version = "tts-record"

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - stdlib signature
            return

        def _send(self, status: HTTPStatus, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, payload: object, status: HTTPStatus = HTTPStatus.OK) -> None:
            self._send(status, json.dumps(payload, ensure_ascii=False).encode(), "application/json; charset=utf-8")

        def _prompt_id(self, route: re.Pattern[str]) -> str | None:
            match = route.match(urlparse(self.path).path)
            if not match:
                return None
            sample_id = unquote(match.group(1))
            return sample_id if sample_id in store.by_id else None

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path in {"/", "/index.html"}:
                self._send(HTTPStatus.OK, _page(), "text/html; charset=utf-8")
            elif path == "/api/prompts":
                self._json(
                    {
                        "prompts": store.summary(),
                        "target": store.target_name,
                        "speaker": store.speaker,
                        "output": str(store.target_dir),
                        "prompt_bank": str(store.prompts_path),
                    }
                )
            elif (sample_id := self._prompt_id(audio_route)) is not None:
                audio = store.audio_path(store.by_id[sample_id])
                if audio.is_file():
                    self._send(HTTPStatus.OK, audio.read_bytes(), "audio/wav")
                else:
                    self._json({"error": "no take"}, HTTPStatus.NOT_FOUND)
            else:
                self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)

        def do_PUT(self) -> None:
            sample_id = self._prompt_id(take_route)
            if sample_id is None:
                self._json({"error": "unknown prompt id"}, HTTPStatus.NOT_FOUND)
                return
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 < length <= MAX_TAKE_BYTES:
                self._json({"error": "bad body size"}, HTTPStatus.BAD_REQUEST)
                return
            data = self.rfile.read(length)
            device = unquote(self.headers.get("X-Input-Device") or "") or None
            try:
                record = store.save(sample_id, data, device)
            except ValueError as error:
                self._json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
                return
            self._json({"id": sample_id, "duration_seconds": record.duration_seconds, "path": record.output_path})

        def do_DELETE(self) -> None:
            sample_id = self._prompt_id(take_route)
            if sample_id is None:
                self._json({"error": "unknown prompt id"}, HTTPStatus.NOT_FOUND)
                return
            store.delete(sample_id)
            self._json({"id": sample_id, "deleted": True})

    return Handler


def main(args: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prompts", type=Path, default=Path("data/turkish_arena_v2.jsonl"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--run-name", default="turkish-arena-v2")
    parser.add_argument("--target", default="human-reference", help="Target directory name, later the split name.")
    parser.add_argument("--speaker", default="emre", help="Recorded in model_id and generation_options.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true", help="Do not open a browser tab.")
    options = parser.parse_args(args)

    store = TakeStore(options.prompts, options.output_root, options.run_name, options.target, options.speaker)
    server = ThreadingHTTPServer((options.host, options.port), make_handler(store))
    url = f"http://{'localhost' if options.host in {'127.0.0.1', '0.0.0.0'} else options.host}:{server.server_port}/"
    print(f"{len(store.records)}/{len(store.prompts)} prompts recorded; saving to {store.target_dir}")
    print(f"open {url}  (Ctrl+C to stop)")
    if not options.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
