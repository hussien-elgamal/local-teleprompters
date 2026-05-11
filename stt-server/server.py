"""
OpenAI-compatible STT server wrapping NVIDIA's nemotron-speech-streaming-en-0.6b model.

Exposes:
    POST /v1/audio/transcriptions   OpenAI-compatible (whole-file).
    WS   /v1/audio/stream           Live PCM-in / text-deltas-out streaming.
    GET  /v1/models                 Model listing.
    GET  /health                    Liveness/readiness.

Usage:
    export PYTORCH_ENABLE_MPS_FALLBACK=1
    python server.py [--host 0.0.0.0] [--port 8000]
"""

import argparse
import asyncio
import json
import logging
import os
import tempfile
import time
from contextlib import asynccontextmanager
from typing import Optional

import numpy as np
import soundfile as sf
import torch
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, StreamingResponse

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

logger = logging.getLogger("stt-server")
logging.basicConfig(level=logging.INFO)

MODEL_NAME = "nvidia/nemotron-speech-streaming-en-0.6b"
MODEL_ID = "nemotron-speech-streaming"
TARGET_SAMPLE_RATE = 16000
MEL_HOP_SAMPLES = 160  # 10ms hop @ 16kHz, standard for this preprocessor

asr_model = None


def _try_empty_cache(device) -> None:
    try:
        if torch.cuda.is_available() and "cuda" in str(device):
            torch.cuda.empty_cache()
        elif hasattr(torch, "mps") and "mps" in str(device):
            torch.mps.empty_cache()
    except Exception:
        pass


def load_model():
    global asr_model
    logger.info("Loading model %s ...", MODEL_NAME)
    import nemo.collections.asr as nemo_asr

    asr_model = nemo_asr.models.ASRModel.from_pretrained(MODEL_NAME)
    asr_model.eval()

    if torch.cuda.is_available():
        asr_model = asr_model.cuda()
        logger.info("Model on CUDA")
    elif torch.backends.mps.is_available():
        try:
            asr_model = asr_model.to("mps")
            logger.info("Model on MPS")
        except Exception:
            logger.info("MPS failed, using CPU")
    else:
        logger.info("Model on CPU")

    logger.info("Model loaded successfully")


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    yield


app = FastAPI(title="NeMo STT Server", lifespan=lifespan)


# ---------------------------------------------------------------------------
# Audio preprocessing
# ---------------------------------------------------------------------------

def load_audio(audio_bytes: bytes, filename: str) -> np.ndarray:
    """Load audio bytes, resample to 16kHz mono, return float32 numpy array."""
    suffix = os.path.splitext(filename)[1] if filename else ".wav"

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp_in:
        tmp_in.write(audio_bytes)
        tmp_in_path = tmp_in.name

    try:
        data, sr = sf.read(tmp_in_path, dtype="float32")
    except Exception:
        import torchaudio
        waveform, sr = torchaudio.load(tmp_in_path)
        data = waveform.numpy()
        if data.ndim == 2:
            data = data.mean(axis=0)
    finally:
        os.unlink(tmp_in_path)

    if data.ndim > 1:
        data = data.mean(axis=-1) if data.shape[-1] <= data.shape[0] else data.mean(axis=0)

    if sr != TARGET_SAMPLE_RATE:
        import torchaudio
        waveform = torch.tensor(data).unsqueeze(0)
        resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=TARGET_SAMPLE_RATE)
        waveform = resampler(waveform)
        data = waveform.squeeze(0).numpy()

    return data


# ---------------------------------------------------------------------------
# Direct (whole-file) inference
# ---------------------------------------------------------------------------

def direct_transcribe(audio: np.ndarray) -> str:
    audio_tensor = torch.tensor(audio).unsqueeze(0).to(asr_model.device)
    audio_len = torch.tensor([audio.shape[0]], dtype=torch.long).to(asr_model.device)

    with torch.no_grad():
        processed, processed_len = asr_model.preprocessor(
            input_signal=audio_tensor, length=audio_len,
        )
        encoded, encoded_len = asr_model.encoder(
            audio_signal=processed, length=processed_len,
        )
        hypotheses = asr_model.decoding.rnnt_decoder_predictions_tensor(
            encoded, encoded_len, return_hypotheses=False,
        )
        return hypotheses[0].text


# ---------------------------------------------------------------------------
# Streaming transcription (SSE / whole-file, kept for back-compat)
# ---------------------------------------------------------------------------

def streaming_transcribe(audio: np.ndarray):
    """Yield incremental transcript deltas using conformer_stream_step."""
    model = asr_model
    device = model.device

    audio_tensor = torch.tensor(audio).unsqueeze(0).to(device)
    audio_len = torch.tensor([audio.shape[0]], dtype=torch.long).to(device)

    with torch.no_grad():
        processed, processed_len = model.preprocessor(
            input_signal=audio_tensor, length=audio_len,
        )

        scfg = model.encoder.streaming_cfg
        cs = scfg.chunk_size[0] if isinstance(scfg.chunk_size, (list, tuple)) else scfg.chunk_size
        ss = scfg.shift_size[0] if isinstance(scfg.shift_size, (list, tuple)) else scfg.shift_size
        pre_cache = scfg.pre_encode_cache_size
        pre_cache = pre_cache[0] if isinstance(pre_cache, (list, tuple)) else pre_cache

        total_frames = processed.shape[2]
        prev_text = ""
        previous_hypotheses = None

        cache_last_channel, cache_last_time, cache_last_channel_len = (
            model.encoder.get_initial_cache_state(batch_size=1)
        )

        if pre_cache > 0:
            pad = torch.zeros(
                processed.shape[0], processed.shape[1], pre_cache,
                device=device, dtype=processed.dtype,
            )
            processed = torch.cat([pad, processed], dim=2)
            total_frames = processed.shape[2]

        offset = 0
        while offset < total_frames:
            end = min(offset + cs, total_frames)
            chunk = processed[:, :, offset:end]
            chunk_len = torch.tensor([chunk.shape[2]], dtype=torch.long).to(device)

            result = model.conformer_stream_step(
                processed_signal=chunk,
                processed_signal_length=chunk_len,
                cache_last_channel=cache_last_channel,
                cache_last_time=cache_last_time,
                cache_last_channel_len=cache_last_channel_len,
                previous_hypotheses=previous_hypotheses,
                return_transcription=True,
            )

            (
                _preds,
                all_hyps,
                cache_last_channel,
                cache_last_time,
                cache_last_channel_len,
                best_hyp,
            ) = result

            if best_hyp and len(best_hyp) > 0:
                hyp = best_hyp[0]
                current_text = hyp.text if hasattr(hyp, "text") else str(hyp)
            elif isinstance(all_hyps, list) and len(all_hyps) > 0:
                if isinstance(all_hyps[0], str):
                    current_text = all_hyps[0]
                elif hasattr(all_hyps[0], "text"):
                    current_text = all_hyps[0].text
                else:
                    current_text = str(all_hyps[0])
            else:
                current_text = ""

            previous_hypotheses = best_hyp

            if current_text and current_text != prev_text:
                delta = current_text[len(prev_text):]
                if delta:
                    yield delta
                prev_text = current_text

            offset += ss


async def sse_generator(audio: np.ndarray):
    full_text = ""
    for delta in streaming_transcribe(audio):
        full_text += delta
        event = {"type": "transcript.text.delta", "delta": delta}
        yield f"data: {json.dumps(event)}\n\n"

    done_event = {"type": "transcript.text.done", "text": full_text.strip()}
    yield f"data: {json.dumps(done_event)}\n\n"
    yield "data: [DONE]\n\n"


# ---------------------------------------------------------------------------
# Live WebSocket streaming
# ---------------------------------------------------------------------------

class StreamingASR:
    """Stateful wrapper around conformer_stream_step for an open audio stream.

    Audio is fed as float32 PCM @ 16kHz mono. Internally we buffer raw samples,
    preprocess into mel frames a chunk at a time, and run cache-aware streaming
    steps. The hypothesis text returned by the RNNT decoder is cumulative — we
    report the running cumulative text on every chunk.

    Attributes set after each `feed()`:
        last_chunk_silent: True if the last processed chunk's RMS was below
            SILENCE_RMS — useful for silence-driven state resets.
    """

    # Energy below this RMS is treated as silence. Audio is float32 in [-1, 1];
    # 1e-3 is roughly -60 dBFS — quieter than typical mic self-noise.
    SILENCE_RMS = 1e-3

    def __init__(self, model):
        self.model = model
        self.device = model.device

        scfg = model.encoder.streaming_cfg
        cs = scfg.chunk_size[0] if isinstance(scfg.chunk_size, (list, tuple)) else scfg.chunk_size
        self.chunk_mel_frames = cs
        self.chunk_audio_samples = cs * MEL_HOP_SAMPLES

        pre_cache = scfg.pre_encode_cache_size
        self.pre_cache_mel = pre_cache[0] if isinstance(pre_cache, (list, tuple)) else pre_cache

        self.reset()

    def reset(self):
        self.cache_ch, self.cache_t, self.cache_ch_len = (
            self.model.encoder.get_initial_cache_state(batch_size=1)
        )
        self.previous_hypotheses = None
        self.current_text = ""
        self.audio_buffer = np.zeros(0, dtype=np.float32)
        self._first_chunk = True
        self.last_chunk_silent = True
        self._chunks_since_cache_clear = 0

    def feed(self, pcm_f32: np.ndarray) -> bool:
        """Append samples and process whole chunks. Returns True if text grew."""
        if pcm_f32.size > 0:
            self.audio_buffer = np.concatenate([self.audio_buffer, pcm_f32])

        changed = False
        while len(self.audio_buffer) >= self.chunk_audio_samples:
            chunk = self.audio_buffer[: self.chunk_audio_samples]
            self.audio_buffer = self.audio_buffer[self.chunk_audio_samples :]
            rms = float(np.sqrt(np.mean(chunk * chunk))) if chunk.size else 0.0
            self.last_chunk_silent = rms < self.SILENCE_RMS
            new_text = self._process_chunk(chunk)
            if new_text != self.current_text:
                self.current_text = new_text
                changed = True

            # Periodically free cached MPS / CUDA allocations so long sessions
            # don't drift into memory pressure.
            self._chunks_since_cache_clear += 1
            if self._chunks_since_cache_clear >= 50:
                self._chunks_since_cache_clear = 0
                _try_empty_cache(self.device)
        return changed

    def flush(self) -> str:
        """Drain any leftover audio, return the final cumulative text, then reset."""
        if len(self.audio_buffer) > 0:
            new_text = self._process_chunk(self.audio_buffer)
            if new_text:
                self.current_text = new_text
            self.audio_buffer = np.zeros(0, dtype=np.float32)
        final = self.current_text.strip()
        self.reset()
        return final

    def _process_chunk(self, audio: np.ndarray) -> str:
        with torch.no_grad():
            audio_tensor = torch.tensor(audio).unsqueeze(0).to(self.device)
            audio_len = torch.tensor([audio.shape[0]], dtype=torch.long).to(self.device)
            processed, processed_len = self.model.preprocessor(
                input_signal=audio_tensor, length=audio_len,
            )

            # On the very first chunk only, prepend pre-encode cache zeros so
            # the encoder gets the same left-context shape as the offline path.
            if self._first_chunk and self.pre_cache_mel > 0:
                pad = torch.zeros(
                    processed.shape[0], processed.shape[1], self.pre_cache_mel,
                    device=self.device, dtype=processed.dtype,
                )
                processed = torch.cat([pad, processed], dim=2)
                processed_len = torch.tensor(
                    [processed.shape[2]], dtype=torch.long
                ).to(self.device)
            self._first_chunk = False

            result = self.model.conformer_stream_step(
                processed_signal=processed,
                processed_signal_length=processed_len,
                cache_last_channel=self.cache_ch,
                cache_last_time=self.cache_t,
                cache_last_channel_len=self.cache_ch_len,
                previous_hypotheses=self.previous_hypotheses,
                return_transcription=True,
            )

            (_preds, _all_hyps, ch, ct, ch_len, best_hyp) = result
            self.cache_ch = ch
            self.cache_t = ct
            self.cache_ch_len = ch_len
            self.previous_hypotheses = best_hyp

            if best_hyp and len(best_hyp) > 0:
                hyp = best_hyp[0]
                return hyp.text if hasattr(hyp, "text") else str(hyp)
            return self.current_text


# Cap on chunks of incoming audio queued for the worker. If the worker can't
# keep up (slow MPS / CPU), oldest queued audio is dropped so we don't spiral
# into unbounded buffer growth and miss WebSocket pings.
_AUDIO_QUEUE_MAX = 64

# After this many *consecutive* silent chunks the streamer auto-flushes and
# resets, emitting a final so the cumulative text doesn't grow without bound
# and the conformer cache state doesn't drift over very long sessions.
# 0.8s @ 80ms-chunks ≈ 10. Tune via SILENCE_RESET_CHUNKS env var.
_SILENCE_RESET_CHUNKS = int(os.environ.get("SILENCE_RESET_CHUNKS", "20"))


@app.websocket("/v1/audio/stream")
async def stream_endpoint(ws: WebSocket):
    """Bidirectional live STT.

    Client → Server:
        binary frames: int16 little-endian PCM @ 16kHz mono.
        text frames: JSON control messages.
            {"type": "flush"}   – emit a final, reset state, keep socket open.
            {"type": "reset"}   – silently reset state.

    Server → Client (text frames):
        {"type": "ready"}                                  – on accept.
        {"type": "delta", "text": "<cumulative text>"}     – text grew.
        {"type": "final", "text": "<final text>"}          – after flush or
            silence-driven auto-reset.
        {"type": "error", "message": "..."}                – fatal error.

    Internally we split message receiving from inference: the reader pulls
    frames into a bounded queue; the worker drains the queue and runs the
    model. That keeps the WebSocket reader loop responsive (so server-side
    pings keep flowing) even when inference falls behind realtime.
    """
    await ws.accept()
    if asr_model is None:
        await ws.send_text(json.dumps({"type": "error", "message": "model not loaded"}))
        await ws.close(code=1011)
        return

    streamer = StreamingASR(asr_model)
    queue: asyncio.Queue = asyncio.Queue(maxsize=_AUDIO_QUEUE_MAX)
    closed = asyncio.Event()
    await ws.send_text(json.dumps({"type": "ready"}))

    async def reader() -> None:
        try:
            while not closed.is_set():
                msg = await ws.receive()
                mtype = msg.get("type", "")
                if mtype == "websocket.disconnect":
                    closed.set()
                    return

                data_bytes = msg.get("bytes")
                if data_bytes:
                    item = ("audio", data_bytes)
                    if queue.full():
                        # Drop the oldest queued audio so we stay close to
                        # realtime instead of accumulating latency.
                        try:
                            queue.get_nowait()
                            queue.task_done()
                        except asyncio.QueueEmpty:
                            pass
                    await queue.put(item)
                    continue

                data_text = msg.get("text")
                if data_text:
                    await queue.put(("ctrl", data_text))
        except WebSocketDisconnect:
            closed.set()
        except Exception:
            logger.exception("reader task error")
            closed.set()
        finally:
            await queue.put(("eof", None))  # wake the worker

    async def worker() -> None:
        consecutive_silent = 0
        try:
            while not closed.is_set():
                kind, payload = await queue.get()
                try:
                    if kind == "eof":
                        return
                    if kind == "audio":
                        pcm_int16 = np.frombuffer(payload, dtype=np.int16)
                        pcm_f32 = pcm_int16.astype(np.float32) / 32768.0
                        changed = await asyncio.to_thread(streamer.feed, pcm_f32)
                        if changed:
                            await ws.send_text(json.dumps({
                                "type": "delta",
                                "text": streamer.current_text,
                            }))

                        # Silence-driven auto-flush: when the user pauses long
                        # enough, emit a final and reset state. Avoids
                        # unbounded cumulative-text growth and keeps the RNNT
                        # decoder hypothesis bounded.
                        if streamer.last_chunk_silent:
                            consecutive_silent += 1
                        else:
                            consecutive_silent = 0
                        if (
                            consecutive_silent >= _SILENCE_RESET_CHUNKS
                            and streamer.current_text.strip()
                        ):
                            final = await asyncio.to_thread(streamer.flush)
                            await ws.send_text(json.dumps({
                                "type": "final",
                                "text": final,
                            }))
                            consecutive_silent = 0
                    elif kind == "ctrl":
                        try:
                            ctrl = json.loads(payload)
                        except Exception:
                            continue
                        t = ctrl.get("type")
                        if t == "flush":
                            final = await asyncio.to_thread(streamer.flush)
                            await ws.send_text(json.dumps({
                                "type": "final",
                                "text": final,
                            }))
                            consecutive_silent = 0
                        elif t == "reset":
                            streamer.reset()
                            consecutive_silent = 0
                finally:
                    queue.task_done()
        except WebSocketDisconnect:
            pass
        except Exception as e:
            logger.exception("worker task error")
            try:
                await ws.send_text(json.dumps({"type": "error", "message": str(e)}))
            except Exception:
                pass

    reader_task = asyncio.create_task(reader())
    worker_task = asyncio.create_task(worker())
    try:
        done, pending = await asyncio.wait(
            [reader_task, worker_task],
            return_when=asyncio.FIRST_COMPLETED,
        )
        closed.set()
        for t in pending:
            t.cancel()
            try:
                await t
            except (asyncio.CancelledError, Exception):
                pass
    finally:
        if not closed.is_set():
            closed.set()


# ---------------------------------------------------------------------------
# REST routes
# ---------------------------------------------------------------------------

@app.post("/v1/audio/transcriptions")
async def transcribe(
    file: UploadFile = File(...),
    model: str = Form(MODEL_ID),
    response_format: Optional[str] = Form("json"),
    stream: Optional[str] = Form(None),
    language: Optional[str] = Form(None),
    temperature: Optional[str] = Form(None),
    prompt: Optional[str] = Form(None),
):
    if asr_model is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")

    is_stream = stream is not None and stream.lower() in ("true", "1", "yes")

    audio_bytes = await file.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Empty audio file")

    try:
        audio = load_audio(audio_bytes, file.filename or "audio.wav")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to process audio: {e}")

    if is_stream:
        return StreamingResponse(
            sse_generator(audio),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    try:
        text = direct_transcribe(audio)
    except Exception as e:
        logger.exception("Transcription failed")
        raise HTTPException(status_code=500, detail=f"Transcription failed: {e}")

    if response_format == "text":
        return JSONResponse(content=text, media_type="text/plain")
    elif response_format == "verbose_json":
        return JSONResponse(content={
            "text": text,
            "task": "transcribe",
            "language": "en",
            "duration": None,
        })
    else:
        return JSONResponse(content={"text": text})


@app.get("/v1/models")
async def list_models():
    return JSONResponse(content={
        "object": "list",
        "data": [
            {
                "id": MODEL_ID,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "nvidia",
            }
        ],
    })


@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": asr_model is not None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NeMo STT Server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    uvicorn.run(app, host=args.host, port=args.port)
