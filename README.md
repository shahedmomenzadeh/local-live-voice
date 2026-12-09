# Local Bilingual Live Voice AI & Agentic Harness

A low-latency, self-hosted bilingual (**Persian / English**) live voice assistant with a minimalist glassmorphic WebRTC UI, multi-model ASR & neural TTS, selectable headless CLI and OpenAI-compatible LLM backends, coding/workspace agent tools, and a bundled **Siftdog + SearXNG** web search MCP server.

Everything runs on **CPU out of the box** with lightweight container images (no multi-gigabyte CUDA toolkit downloads) and project-isolated caches.

---

## Quick Start (All-in-One Docker Compose, CPU-Only)

1. **Clone the repository:**
   ```bash
   git clone https://github.com/shahedmomenzadeh/local-live-voice.git
   cd local-live-voice
   ```

2. **Start the full stack** (`searxng`, `siftdog` search MCP, and `voice-app`):
   ```bash
   docker compose up --build
   ```

3. **Open the Web UI & run First-Time Setup:**
   Open [http://localhost:7860/](http://localhost:7860/) in Chrome, Edge, or Firefox.
   On first launch, the **Setup Wizard** automatically opens so you can:
   - Choose **Persian**, **English**, or **Both**
   - Pick only the **ASR & TTS models** you want to download (with live percentage progress & direct HuggingFace **Model Card** links)
   - Select and verify your **LLM Backend** connection
   - Toggle the bundled **Siftdog Search MCP** server

   Models download in the background into `./models/` and caches persist in `./.cache/` across restarts. Additional ASR or TTS models can be downloaded anytime later under **Settings -> ASR Models / TTS Models** or in the **Voice Picker**.

---

## Using Host CLI Agents (`agy`, `claude`, `codex`)

Docker containers run in an isolated environment and **cannot invoke CLI tools installed on your host OS** (`agy`, `claude`, or `codex`).
- If running inside `docker compose`, use an **OpenAI-compatible API endpoint** (`Local Server` via `http://host.docker.internal:<port>/v1` or `Custom API`).
- If you want to use host CLI harnesses (`agy`, `claude`, or `codex`), run Siftdog + SearXNG in Docker and start `voice-app` natively on your host:

```bash
docker compose up -d searxng siftdog
source scripts/env.sh
uv sync
uv run python -m persian_voice.pipeline
```

---

## Interactive CLI Setup (Local / Without Docker)

If you prefer setting up models directly on your host with `uv`:

```bash
source scripts/env.sh
uv sync
uv run python scripts/setup.py
```

The CLI setup wizard asks you which language(s), ASR/TTS models (showing sizes & HuggingFace Model Card links), LLM backend, and Siftdog MCP settings you want, saves `.cache/harness_settings.json`, and downloads only the models you chose.

To download additional models later from the CLI:
```bash
uv run python scripts/download_models.py --list
uv run python scripts/download_models.py --asr niagara-84m-batch.en
uv run python scripts/download_models.py --tts gooya-v2 tiny-ava
uv run python scripts/download_models.py --language en
```

---

## Supported Speech Models & Model Cards

### Speech Recognition (ASR)
| Model | Language | Size | Notes | Model Card |
| --- | --- | --- | --- | --- |
| **Shenava-Rizeh v1.6** (`shenava-rizeh-v1.6`) | Persian (`fa`) | ~70 MB | Offline `sherpa-onnx` int8 transducer (CPU) | [HuggingFace Card](https://huggingface.co/Reza2kn/Shenava-Rizeh-v1.6-sherpa-onnx) |
| **Niagara 84M English** (`niagara-84m-batch.en`) | English (`en`) | ~850 MB | Fast offline English ASR (`niagara-84m-batch.en`) | [HuggingFace Card](https://huggingface.co/abr-ai/niagara-84m-batch.en) |

### Text-to-Speech (TTS)
| Model | Languages | Voices | Size | Model Card |
| --- | --- | --- | --- | --- |
| **Ava 82M** (`ava-82m`) | Persian | Ava | ~350 MB | [HuggingFace Card](https://huggingface.co/xmanii/Ava-82M) |
| **Tiny-Ava v2** (`tiny-ava`) | Persian + English | Parisa, Mana, Aria, Maya | ~90 MB (+G2P) | [HuggingFace Card](https://huggingface.co/mehdi-hf/tiny-ava) |
| **Tiny-Voca Persian** (`tiny-voca-persian`) | Persian | Sara, Reza | ~80 MB (+G2P) | [HuggingFace Card](https://huggingface.co/oddadmix/tiny-voca-persian) |
| **Gooya v2** (`gooya-v2`) | Persian | Gooya | ~120 MB | [HuggingFace Card](https://huggingface.co/Reza2kn/Gooya-RizehPizeh-v2-exp) |
| **Kokoro 82M** (`kokoro-82m`) | English (US/UK) | Heart, Bella, Sky, Nova, Adam, Michael, Emma, George | ~330 MB | [HuggingFace Card](https://huggingface.co/hexgrad/Kokoro-82M) |

Every ASR and TTS model includes a **Model Card ↗** link directly inside the Web UI, where models can be downloaded anytime on demand with live percentage tracking.

---

## Supported LLM Backends

1. **Local Server (OpenAI Base URL):** Connect `llama.cpp`, `vLLM`, `LM Studio`, or `Ollama` (`http://host.docker.internal:8888/v1` from Docker or `http://127.0.0.1:8888/v1` natively) with health check & full harness tool calling.
2. **Custom API (OpenAI Base URL + API Key):** Connect any OpenAI-compatible remote provider (OpenAI, OpenRouter, DeepSeek, Groq, etc.) with live connection verification & model discovery.
3. **Antigravity CLI (`agy` — host mode):** Headless `agy -p ... --output-format stream-json` with quota/model/auth verification and multi-turn session resume.
4. **Claude Code CLI (`claude` — optional host mode):** Headless `claude -p ... --output-format stream-json` with auth status check and `--resume` session continuity. *(Not pre-installed; requires your own Claude CLI installation and subscription or `ANTHROPIC_API_KEY`.)*
5. **OpenAI Codex CLI (`codex` — optional host mode):** Headless `codex exec --json` / `codex exec resume` with login status check and sandbox configuration. *(Not pre-installed; requires your own Codex CLI installation and OpenAI/Codex account or `OPENAI_API_KEY`.)*

---

## Project Structure & Testing

- `src/persian_voice/pipeline.py` — Main WebRTC audio pipeline, ASR/TTS/LLM assembly, and server entrypoint
- `src/persian_voice/server.py` — FastAPI routes (`/api/models/status`, `/api/models/download`, `/api/setup/complete`, `/api/language`, `/api/tts/*`, `/api/settings`, `/api/llm/*`, `/api/offer`)
- `src/persian_voice/text_norm.py` — Persian/English normalization & Persian number-to-words conversion (up to 9 digits)
- `src/persian_voice/services/model_manager.py` — Central ASR/TTS catalog, HuggingFace model cards, install detection & percentage-tracked downloader
- `src/persian_voice/services/agy_llm_service.py` — Headless CLI LLM harnesses (`agy`, `claude`, `codex`) & auth/endpoint/container checkers
- `src/persian_voice/services/harness_tools.py` — Coding/file/shell harness tools, approval gates, persistent memory, & MCP client tools
- `services/siftdog/` — Bundled Siftdog web search & extraction MCP server

Run the test suite:
```bash
source scripts/env.sh
uv run --no-sync pytest -v
```
