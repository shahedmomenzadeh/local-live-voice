# Project Specification: Local Persian Live Voice AI Pipeline

## 1. Objective
Build a modular, low-latency, local Persian voice assistant using **Pipecat** (`pipecat-ai`) with the following stack:
- **VAD:** Silero VAD (CPU)
- **ASR (STT):** `Reza2kn/Shenava-Rizeh-v1.6-sherpa-onnx` (CPU, offline transducer via `sherpa-onnx`)
- **LLM:** `unsloth/gemma-4-E2B-it-GGUF:UD-IQ3_XXS` served via a local OpenAI-compatible endpoint (Unsloth Studio / `llama.cpp`)
- **TTS:** `xmanii/Ava-82M` (`ava_tts`, 24 kHz Persian Kokoro-82M)

---

## 2. Strict Environment & Local Cache Isolation Rules
**CRITICAL:** Do NOT write packages, model weights, or runtime caches to global/home directories (`~/.cache`, `~/.local`, `/tmp`). Every artifact must stay inside the project working directory (`$PWD`).

1. **Package Management (`uv` only):**
   - Use `uv` exclusively (`uv init`, `uv add`, `uv sync`, `uv run`). Do not use global `pip` or `conda`.
   - Pin **Python 3.12** (`uv python pin 3.12`) because `pipecat-ai` supports Python 3.11–3.14 while `ava_tts` requires Python 3.11–3.13.
2. **Environment Variables:**
   - Create a `.env.example` and a `scripts/env.sh` (and load via `python-dotenv` at the very top of the entrypoint *before* importing `torch`, `transformers`, `huggingface_hub`, or `ava_tts`) that sets all cache paths relative to the project root:
     ```bash
     export PROJECT_ROOT="$(pwd)"
     export UV_CACHE_DIR="$PROJECT_ROOT/.cache/uv"
     export UV_PYTHON_INSTALL_DIR="$PROJECT_ROOT/.cache/uv-python"
     export HF_HOME="$PROJECT_ROOT/.cache/huggingface"
     export HF_HUB_CACHE="$PROJECT_ROOT/.cache/huggingface/hub"
     export TORCH_HOME="$PROJECT_ROOT/.cache/torch"
     export XDG_CACHE_HOME="$PROJECT_ROOT/.cache/xdg"
     export PIP_CACHE_DIR="$PROJECT_ROOT/.cache/pip"
     export TMPDIR="$PROJECT_ROOT/.cache/tmp"
     ```
   - Ensure all `.cache/*` directories are created automatically on startup.
   - Add `.venv/`, `.cache/`, `models/`, and `.env` to `.gitignore`.

---

## 3. Directory Structure & Model Paths
Organize the workspace cleanly:

```text
.
├── .cache/                         # All uv, HF, torch, xdg, tmp caches
├── models/
│   ├── asr/
│   │   └── shenava-rizeh-v1.6/     # encoder.int8.onnx, decoder.int8.onnx, joiner.int8.onnx, tokens.txt
│   └── tts/
│       └── ava-82m/                # Local snapshot or HF_HOME cache for xmanii/Ava-82M
├── scripts/
│   ├── env.sh                      # Exports local cache env vars
│   └── download_models.py          # Downloads ASR & pre-warms TTS into ./models/ and ./.cache/
├── src/
│   └── persian_voice/
│       ├── config.py               # Paths, sample rates, LLM URL, VAD thresholds
│       ├── text_norm.py            # Persian text normalization & Markdown stripping
│       ├── processors/
│       │   └── persian_sanitizer.py # Custom Pipecat FrameProcessor
│       ├── services/
│       │   ├── shenava_stt.py      # Custom Pipecat STTService (sherpa-onnx)
│       │   └── ava_tts_service.py  # Custom Pipecat TTSService (xmanii/Ava-82M)
│       └── pipeline.py             # Main Pipecat pipeline assembly & runner
├── pyproject.toml
└── .env.example

```

---

## 4. Dependency Installation (`uv`)

Run all `uv` commands with `UV_CACHE_DIR="$PWD/.cache/uv"`:

1. Initialize project and pin Python 3.12.
2. Add core dependencies:
* `pipecat-ai[silero,openai,webrtc]` (or `[silero,openai,local]` if using direct local mic/speaker audio)
* `sherpa-onnx`, `numpy`, `soundfile`, `python-dotenv`, `huggingface-hub`
* `ava-tts` directly from the official wheel URL:
`https://huggingface.co/xmanii/Ava-82M/resolve/main/ava_tts-0.2.0-py3-none-any.whl`


3. Write `scripts/download_models.py` using `huggingface_hub.snapshot_download`:
* Download `Reza2kn/Shenava-Rizeh-v1.6-sherpa-onnx` (`encoder.int8.onnx`, `decoder.int8.onnx`, `joiner.int8.onnx`, `tokens.txt`) into `./models/asr/shenava-rizeh-v1.6/`.
* Pre-warm `xmanii/Ava-82M` by instantiating `Ava.from_pretrained("xmanii/Ava-82M")` with `HF_HOME` pointing to `./.cache/huggingface` so both the 82M acoustic weights and the pinned `Homo-GE2PE` Persian frontend download locally.



---

## 5. Component Implementation Details

### A. Custom ASR: `ShenavaSTTService` (`src/persian_voice/services/shenava_stt.py`)

* Subclass Pipecat's `SegmentedSTTService` (or `STTService` paired with Silero VAD utterance segmentation).
* Load `sherpa_onnx.OfflineRecognizer.from_transducer(...)` on **CPU** using the `int8` files in `./models/asr/shenava-rizeh-v1.6/`:
* `decoding_method="modified_beam_search"`, `max_active_paths=4`, `num_threads=2` (configurable).


* Convert incoming 16 kHz PCM int16 audio frames to float32 normalized `[-1.0, 1.0]`, run recognition in a background thread (`asyncio.to_thread`) so it never blocks the event loop, and emit `TranscriptionFrame`.

### B. LLM: Local Gemma 4 (`OpenAILLMService`)

* Connect to the local OpenAI-compatible endpoint configured via `.env`:
* `LLM_BASE_URL=http://127.0.0.1:8080/v1` (adjust to Unsloth Studio port)
* `LLM_MODEL=unsloth/gemma-4-E2B-it-GGUF:UD-IQ3_XXS`
* `LLM_API_KEY=not-needed`


* **Context Trimming:** Cap conversation history to the **last 6–10 turns** (preserving the system prompt) to prevent Persian grammar drift or English code-switching on the 3-bit quantized 2B model.
* **System Prompt (Spoken Persian):** Instruct the model strictly in Persian to:
* Reply in short, natural, light conversational Persian (*محاوره‌ای ملایم*).
* Never output Markdown (`**`, `#`, bullet points), code blocks, emojis, URLs, or unnecessary English words.
* Keep answers to 1–3 concise sentences suitable for live voice playback.



### C. Custom `FrameProcessor`: `PersianSanitizerProcessor` (`src/persian_voice/processors/persian_sanitizer.py`)

Place this processor **between the LLM and the TTS service** to clean streamed `TextFrame` / `LLMTextFrame` tokens before synthesis:

1. **Character Normalization (`src/persian_voice/text_norm.py`):**
* Convert Arabic characters to standard Persian: `ي` (`\u064a`) → `ی` (`\u06cc`), `ك` (`\u0643`) → `ک` (`\u06a9`), `ة` → `ه`.
* **Preserve ZWNJ (`\u200c` / half-space):** Never strip `\u200c`; `Ava-82M`'s `Homo-GE2PE` frontend relies on it for accurate Persian word boundaries and *ezafe* pronunciation. Collapse duplicate consecutive ZWNJs into one.
* Normalize extra whitespace and remove zero-width non-printing junk (`\u200b`, `\ufeff`), while keeping `\u200c`.


2. **Formatting & Artifact Stripping:**
* Strip Markdown syntax (`**`, `*`, `_`, ```, `#`, `- ` list prefixes) and emojis/pictographs.
* Convert Latin punctuation if needed (`?` → `؟`, `,` → `،`, `;` → `؛`).


3. **Persian Sentence / Clause Chunking:**
* Buffer incoming LLM text tokens and flush complete clauses to TTS whenever a Persian or standard delimiter is reached: `.`, `!`, `؟`, `?`, `،`, `؛`, `\n`.
* Enforce a minimum character threshold (e.g., ~20–30 chars) before flushing on a comma (`،`) so TTS doesn't synthesize tiny 2-word fragments, while always flushing immediately on sentence-ending punctuation (`.`, `؟`, `!`) or `LLMFullResponseEndFrame`.
* Handle `StartInterruptionFrame` / `CancelFrame` by immediately clearing the internal text buffer so stale text is never spoken after a barge-in.



### D. Custom TTS: `AvaTTSService` (`src/persian_voice/services/ava_tts_service.py`)

* Subclass Pipecat's `TTSService`.
* Load `Ava.from_pretrained("xmanii/Ava-82M")` **once** at startup and reuse the instance across all utterances.
* Generate 24 kHz audio per flushed Persian clause in a worker thread (`asyncio.to_thread`), convert waveform to 16-bit PCM bytes (`sample_rate=24000`, `num_channels=1`), and yield `TTSStartedFrame`, `TTSAudioRawFrame` chunks, and `TTSStoppedFrame`.
* Ensure transport output sample rate is configured for 24 kHz (or resampled cleanly to match the transport).

---

## 6. Persian-Specific Pipeline Considerations

* **VAD & Turn-Taking:** Use **Silero VAD** only (do not enable English-centric semantic turn detectors). Start with `stop_secs=0.6` and `min_volume=0.6` in `config.py` so natural Persian pauses don't prematurely cut off the user.
* **Barge-In:** Enable `allow_interruptions=True` on the pipeline so speaking over the assistant immediately cancels both the `PersianSanitizerProcessor` buffer and `AvaTTSService` audio output.
* **Verification Tests:** Before finishing, create and run unit tests (`uv run pytest`) verifying:
1. No files were written outside `$PWD/.cache` or `$PWD/models`.
2. `text_norm.py` converts `ي`/`ك` to `ی`/`ک`, strips Markdown/emojis, and preserves `\u200c`.
3. `PersianSanitizerProcessor` splits on `؟` and `،` and clears its buffer on interruption.
4. A smoke test that transcribes a short Persian WAV with `ShenavaSTTService` and synthesizes `"سلام، حالت چطوره؟"` with `AvaTTSService`.



```

*Note on verified specs used above: `pipecat-ai` supports Python 3.11–3.14 via `uv` with optional extras like `[silero,openai,webrtc]`, `xmanii/Ava-82M` (`ava_tts` v0.2.0) requires Python 3.11–3.13 and outputs 24 kHz audio using `Homo-GE2PE`, and `Reza2kn/Shenava-Rizeh-v1.6-sherpa-onnx` provides `int8` offline transducer weights (`encoder.int8.onnx`, `decoder.int8.onnx`, `joiner.int8.onnx`, `tokens.txt`) for `sherpa_onnx.OfflineRecognizer.from_transducer`.*

```

