# OpenAI-Compatible STT Server for Nemotron Speech ASR

A FastAPI server that wraps NVIDIA's [`nemotron-asr-streaming-multilingual-0.6b`](https://huggingface.co/nvidia/nemotron-asr-streaming-multilingual-0.6b) model behind an OpenAI-compatible `/v1/audio/transcriptions` API.

The model uses NeMo's cache-aware FastConformer-RNNT architecture (600M params) and supports true streaming transcription via Server-Sent Events. It transcribes 35+ languages with native punctuation and capitalization, using a language-ID prompt (`target_lang`) to steer decoding — pass a code like `es-ES`, or `auto` to let the model detect the language from the audio.

It is very fast, easily hitting EOU transcription times below 150ms on an M4 Macbook Pro, and <30ms on capable NVIDIA hardware.

## Setup

```bash
# Install dependencies (handles NeMo + triton workaround on Mac)
./install.sh

# Activate the venv
source .venv/bin/activate
```

## Usage

```bash
export PYTORCH_ENABLE_MPS_FALLBACK=1
python server.py
```

The server starts on `http://localhost:8000`. Pass `--host` and `--port` to customize.

## API

### `POST /v1/audio/transcriptions`

OpenAI-compatible transcription endpoint. Accepts multipart form data.

**Parameters:**

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `file` | file | yes | Audio file (wav, mp3, m4a, etc.) |
| `model` | string | yes | Model name (any value accepted) |
| `response_format` | string | no | `"json"` (default), `"text"`, or `"verbose_json"` |
| `stream` | string | no | `"true"` to enable SSE streaming |
| `language` | string | no | Target language code (e.g. `es-ES`, `ja-JP`). Omit for `auto` (detect from audio). |
| `temperature` | string | no | Ignored |
| `prompt` | string | no | Ignored |

**Non-streaming:**

```bash
curl http://localhost:8000/v1/audio/transcriptions \
  -F file=@audio.wav \
  -F model=nemotron-asr-streaming-multilingual
```

```json
{"text": "The transcribed text."}
```

**Pinning a language** (otherwise the model auto-detects):

```bash
curl http://localhost:8000/v1/audio/transcriptions \
  -F file=@audio.wav \
  -F model=nemotron-asr-streaming-multilingual \
  -F language=es-ES
```

**Streaming (SSE):**

```bash
curl http://localhost:8000/v1/audio/transcriptions \
  -F file=@audio.wav \
  -F model=nemotron-asr-streaming-multilingual \
  -F stream=true
```

```
data: {"type": "transcript.text.delta", "delta": "The "}
data: {"type": "transcript.text.delta", "delta": "transcribed "}
data: {"type": "transcript.text.delta", "delta": "text."}
data: {"type": "transcript.text.done", "text": "The transcribed text."}
data: [DONE]
```

### `GET /v1/models`

Lists available models (for client compatibility).

### `GET /health`

Returns server and model status.

## LiveKit Agents

Works as a drop-in STT provider for LiveKit Agents using the [OpenAI plugin](https://docs.livekit.io/agents/models/stt/plugins/openai/):

```python
from livekit.agents import AgentSession
from livekit.plugins import openai

session = AgentSession(
    stt=openai.STT(
        model="nemotron-asr-streaming-multilingual",
        base_url="http://localhost:8000/v1",
        api_key="unused",
        language="es-ES",  # or omit for auto-detect
    ),
    # ... llm, tts, etc.
)
```

For live word-by-word streaming over a WebSocket (what the teleprompter agent
uses), see the bundled `LocalNemotronSTT` plugin, which sends a
`{"type": "config", "language": "..."}` control message when the socket opens.

## Selecting a language

Decoding is steered by a language-ID prompt:

- **`auto`** (default) — the model detects the language from the audio. Best
  when you don't know the language up front or expect a mix.
- **A specific code** (`es-ES`, `ja-JP`, `de-DE`, …) — pins decoding to one
  language. Prefer this for known-language input: it avoids the model
  code-switching on short or ambiguous phrases.

Set the server-wide default with `STT_TARGET_LANG`, override per request with
the `language` form field, or per WebSocket connection with the `config`
message.

## Latency vs. accuracy knob

`STT_ATT_CONTEXT_SIZE` sets the encoder's cache-aware right-context (lookahead).
The model card documents `[56,0] [56,1] [56,3]` (default) `[56,6] [56,13]` — a
larger second value buys accuracy at the cost of latency. The default `[56,3]`
is the balanced setting.

## How it works

The server bypasses NeMo's high-level `transcribe()` API (which has a lhotse dataloader dependency that breaks on some setups) and instead runs inference directly:

1. **Audio preprocessing** — Uploaded audio is decoded, converted to 16kHz mono float32
2. **Mel spectrogram** — `model.preprocessor` converts raw audio to mel features
3. **Encoding** — `model.encoder` runs the FastConformer encoder
4. **Decoding** — `model.decoding.rnnt_decoder_predictions_tensor` runs the RNNT decoder to produce text

For streaming, the server uses `model.conformer_stream_step()` which processes audio in chunks using the model's cache-aware streaming config, carrying forward encoder cache state and RNNT hypotheses between steps to produce incremental transcript deltas.

The multilingual checkpoint is a *prompted* model: a language-ID prompt steers decoding. The server applies that prompt once before a stream starts (`apply_target_lang`), so the per-chunk streaming step is unchanged from the English model. That single conditioning call is the one place to re-confirm against the public weights when they land.
