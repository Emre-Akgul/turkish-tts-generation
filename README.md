# Turkish TTS Generation

Generate comparable Turkish TTS samples from a local JSONL file or Hugging Face dataset. Checkpoints that share an architecture share an engine; dependency-incompatible engines run in isolated, persistent subprocesses.

## Supported models

| Model | Engine | Conditioning |
| --- | --- | --- |
| Trendyol-TTS | `voxcpm` | text |
| Chatterbox Multilingual V3 | `chatterbox` | text, optional reference |
| VoxCPM2 | `voxcpm` | text |
| Orkhon-TTS | `f5-tts` | optional reference |
| MOSS-TTS-Nano-100M | `moss-tts` | optional reference |
| Supertonic 3 | `supertonic` | built-in voice |
| XTTS-v2 | `xtts` | optional reference or speaker ID |
| OmniVoice | `omnivoice` | text, optional reference |
| Freya-TTS | `freya` | deterministic seed voice |
| Fish Audio S2 Pro | `fish-speech` | text, optional reference |
| Piper (tr_TR, dfki) | `piper` | text |
| MMS-TTS (Turkish) | `mms-tts` | text |
| Anka-TTS v0.1 | `anka-tts` | built-in voice or reference (CC-BY-NC-4.0 weights) |
| Kızagan-TTS v1.0 | `voxcpm` | text |
| Pocket TTS (Turkish) | `pocket-tts` | reference audio |
| Kani-TTS 400M (Turkish) | `kani-tts` | text (no speaker selection on this checkpoint) |
| Higgs TTS 3 (4B) | `higgs` | optional reference; needs ~40GB VRAM, self-hosted via SGLang-Omni server |
| FireRedTTS3 | `firered` | reference audio + transcript; needs `flash_attn` build |
| MOSS-TTS-Local-Transformer v1.5 | `moss-tts-v1.5` | text, optional reference |
| Seslen TTS | `seslen` | built-in voice (16 voices × 9 tones); CPU-only ONNX Runtime, CC BY-SA 4.0 weights |
| Ahenk (VoxCPM2 + Turkish LoRA) | `ahenk` | text; one built-in voice, VoxCPM2 base as companion, CC BY 4.0 weights |
| Ahenk Cep (8.6M) | `ahenk-cep` | text; same built-in voice, CPU, CC BY 4.0 weights |
| EMA Lightning (8.6M) | `ema-lightning` | text; one built-in voice, CPU or GPU, Apache 2.0 weights |
| yazgı-tts-1 (81M) | `yazgi` | text; 8 built-in voices (`male-01` used), CPU, Apache 2.0 weights |
| Antalia-2 Mini (7.6M) | `antalia-mini` | text; one built-in voice, package output EQ on, CPU, Apache 2.0 weights |
| Qwen3 TTS Tiny Turkish (199M) | `qwen3-tts` | reference audio only (x-vector); Apache 2.0 weights |
| ZONOS3-Mini (800M MoE, `-hf` packaging) | `zonos3` | reference audio via speaker embedding (no Turkish release voice); Apache 2.0 weights |

Trendyol-TTS, VoxCPM2 and Kızagan-TTS intentionally use the same `voxcpm` engine. Ahenk is a LoRA adapter on the VoxCPM2 base, but has its own `ahenk` engine because, per its model card, text is first converted to spoken form with `trnorm` and the output passes through the `pause_clean.py` breath filter shipped beside the adapter (`text_normalizer: none` / `pause_clean: false` turn these off). Seslen TTS uses the `ayse` voice (the highest UTMOS on its model card) with the package defaults otherwise (automatic per-sentence tone and reading style, self-check off). Model aliases and exact Hugging Face IDs are both accepted. Anka-TTS's weights are CC-BY-NC-4.0 (non-commercial); confirm that's acceptable before publishing samples generated with it. Higgs TTS 3, FireRedTTS3, and MOSS-TTS-Local-Transformer v1.5 are large models (8-19GB checkpoints, multi-GB VRAM) intended for a bigger GPU than this repo's default dev machine — implemented but not smoke-tested locally.

## 1. Install the job runner

```bash
make setup
```

## 2. Download checkpoints

Models are not stored in Git. Put them on a disk with at least 23 GiB free:

```bash
make download-models MODEL_ROOT=/media/$USER/your-disk/turkish-tts-models
export TTS_MODEL_ROOT=/media/$USER/your-disk/turkish-tts-models
```

The downloader is resumable and verifies required files. `HF_TOKEN` is read from the environment for gated repositories.

## 3. Install engine runtimes

Install only the families you plan to execute:

```bash
make setup-runtime ENGINE=voxcpm
make setup-runtime ENGINE=supertonic
```

Each engine has its own environment. Use `ENGINE=all` to install every environment. They are kept under `.runtimes/` because their Torch and Transformers requirements conflict. Set `TTS_RUNTIME_ROOT` to stage them elsewhere, or override one interpreter with, for example, `TTS_VOXCPM_PYTHON=/path/to/python`.

## 4. Configure and run

Edit [`configs/generation.yaml`](configs/generation.yaml). Voice-cloning models obtain conditioning through these optional dataset mappings:

```yaml
dataset:
  text_column: text
  reference_audio_column: reference_audio
  reference_text_column: reference_text
  speaker_id_column: speaker_id
```

All reference fields are optional. When no reference or speaker ID is supplied, Orkhon, MOSS, and XTTS use the Turkish sample bundled with the downloaded XTTS checkpoint as their default voice. A target-wide reference can instead be placed in `options.reference_audio`; it overrides this fallback. Relative paths are interpreted from the command's working directory.

Validate dataset selection, targets, and output paths without loading any model:

```bash
uv run tts-generate --config configs/generation.yaml --dry-run
```

Generate audio:

```bash
uv run tts-generate --config configs/generation.yaml
```

Outputs are written to:

```text
outputs/<run>/<target>/audio/
outputs/<run>/<target>/manifest.jsonl
```

Successful existing artifacts are resumed; failed or missing samples are retried. Pass `--force` to regenerate everything.

Use repeatable `--target NAME` and `--sample-id ID` options to run one model or a smoke subset. Every worker receives a frozen random seed before model loading.

## Turkish TTS Arena v1

The public [`data/turkish_arena_v1.jsonl`](data/turkish_arena_v1.jsonl) bank contains 240 original Turkish prompts under CC0. It has exact category and length quotas and automated structural validation; it is intentionally marked `automated_only`, not human-reviewed.

Validate the prompt contract and plan the full model matrix:

```bash
uv run tts-validate-prompts data/turkish_arena_v1.jsonl
uv run tts-generate --config configs/arena-v1.yaml --dry-run
```

The dry run must report `planned=6480` (27 targets × 240 prompts). Checkpoint commits and top-level runtime requirements are pinned. On first installation of an engine, its complete resolved package set is saved under `runtime-locks/`; later installations reuse that lock.

For limited disk space, stage one model at a time. Replace `/safe/staging` with an explicit directory on a disk that passes the built-in 8 GiB headroom checks:

```bash
export TTS_MODEL_ROOT=/safe/staging/models
export TTS_RUNTIME_ROOT=/safe/staging/runtimes

uv run tts-stage --config configs/arena-v1.yaml --target supertonic-3 \
  --model-root "$TTS_MODEL_ROOT" --runtime-root "$TTS_RUNTIME_ROOT"
```

The stage command installs the pinned runtime, downloads only the selected model and required companions, runs the cross-category smoke set, resumes the full 240 prompts, verifies hashes, discovers previously completed targets, and performs guarded cleanup. Its equivalent individual commands are:

```bash
uv run python scripts/setup_runtime.py supertonic --runtime-root "$TTS_RUNTIME_ROOT"
uv run python scripts/download_models.py --model-root "$TTS_MODEL_ROOT" --model supertonic-3
uv run tts-generate --config configs/arena-v1.yaml --target supertonic-3 \
  --sample-id tr-arena-v1-0001 --sample-id tr-arena-v1-0051 \
  --sample-id tr-arena-v1-0073 --sample-id tr-arena-v1-0105 \
  --sample-id tr-arena-v1-0121 --sample-id tr-arena-v1-0136 \
  --sample-id tr-arena-v1-0157 --sample-id tr-arena-v1-0170 \
  --sample-id tr-arena-v1-0181 --sample-id tr-arena-v1-0200 \
  --sample-id tr-arena-v1-0217 --sample-id tr-arena-v1-0232
uv run tts-generate --config configs/arena-v1.yaml --target supertonic-3
```

After all 240 raw files for completed targets validate, remove recoverable staging assets with:

```bash
uv run tts-cleanup --config configs/arena-v1.yaml \
  --completed-target supertonic-3 \
  --model-root "$TTS_MODEL_ROOT" --runtime-root "$TTS_RUNTIME_ROOT"
```

Cleanup refuses missing or changed outputs, paths outside the explicit staging roots, and assets still required by an incomplete target. Shared XTTS reference audio and VoxCPM2 AudioVAE files are retained until their final consumers complete. Deleted checkpoints and runtimes can be reconstructed from the recorded revisions and lock files.

Generated files are published as-is from the raw `manifest.jsonl`, with no separate loudness-normalization pass.

## Recording a human reference

`tts-record` opens a local page for reading the prompt bank aloud, so a human reading can sit next to the model clips:

```bash
uv run tts-record                      # arena v2 prompts, saved as target "human-reference"
uv run tts-record --speaker emre --target human-emre --port 8765
```

The page shows one prompt at a time with its ID, category and intended delivery style, and lists which prompts are done. Keys: `R` record / stop, `Space` play / pause, `←` / `→` previous / next, `N` next prompt without a take. A take is saved when you stop; recording again replaces it and moves the old take to `replaced/`. Browser echo cancellation, noise suppression and automatic gain are off, and the page warns when a take clips or is very quiet. By default 0.3 s of silence is kept at each end and the rest is trimmed.

Takes are 16-bit mono WAV at the microphone's rate, written to `outputs/turkish-arena-v2/<target>/audio/` under the same file names the model clips use (for example `00000106-tr-arena-v2-0107-aa544a6d.wav`), with a `manifest.jsonl` in the generation manifest format (`engine: human`, `raw_sha256`, `sample_rate`, `duration_seconds`). Stopping and restarting the tool picks up where you left off. Use `--prompts` for another JSONL bank and `--run-name` for its output directory.

## Engine options

Each target accepts an `options` mapping. Common useful options include `model_path`, `reference_audio`, `reference_text`, `language`, `seed`, `steps`, and `speed`. Defaults are Turkish-oriented. The engine worker returns one result for every requested item, so a failure in one sample does not abort later samples or batches.

## Development

```bash
make format
make check
```
