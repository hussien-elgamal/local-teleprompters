"""Streaming STT plugin against the local Nemotron WebSocket server.

Talks to fastapi-nemotron-speech-streaming's /v1/audio/stream endpoint.
Sends raw 16kHz mono int16 PCM frames; receives JSON deltas; emits
INTERIM_TRANSCRIPT/FINAL_TRANSCRIPT events into the LiveKit AgentSession.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
from urllib.parse import urlparse, urlunparse

import aiohttp
from livekit import rtc
from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    APIConnectionError,
    APIConnectOptions,
    LanguageCode,
    stt,
    utils,
)
from livekit.agents.types import NOT_GIVEN, NotGivenOr

SAMPLE_RATE = 16000
NUM_CHANNELS = 1


def _http_to_ws_stream_url(base_url: str) -> str:
    """`http://host:8000/v1` → `ws://host:8000/v1/audio/stream`."""
    parsed = urlparse(base_url)
    scheme = "wss" if parsed.scheme == "https" else "ws"
    path = parsed.path.rstrip("/") + "/audio/stream"
    return urlunparse((scheme, parsed.netloc, path, "", "", ""))


class LocalNemotronSTT(stt.STT):
    """Streaming STT against a local fastapi-nemotron-speech-streaming server.

    Args:
        base_url: HTTP base URL including the /v1 prefix
            (e.g. ``http://localhost:8000/v1``). Converted internally to ws(s)
            and pointed at ``/v1/audio/stream``.
        language: target language for the multilingual model. A code like
            ``"es-ES"`` / ``"ja-JP"`` pins one language; ``"auto"`` (default)
            lets the model detect the language from the audio. Sent to the
            server as a ``config`` control message when the stream opens.
    """

    def __init__(
        self,
        *,
        base_url: str = "http://localhost:8000/v1",
        language: str = "auto",
    ) -> None:
        super().__init__(
            capabilities=stt.STTCapabilities(
                streaming=True,
                interim_results=True,
            )
        )
        self._ws_url = _http_to_ws_stream_url(base_url)
        self._default_language = language

    @property
    def label(self) -> str:
        return "nemotron-local"

    async def _recognize_impl(
        self,
        buffer,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions,
    ):
        raise NotImplementedError(
            "LocalNemotronSTT is streaming-only; AgentSession should use .stream()"
        )

    def stream(
        self,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> LocalNemotronSpeechStream:
        # Per-stream override (e.g. AgentSession(stt=..., language="fr-FR"))
        # falls back to the instance default.
        resolved = language if language is not NOT_GIVEN else self._default_language
        return LocalNemotronSpeechStream(
            stt=self,
            ws_url=self._ws_url,
            language=resolved,
            conn_options=conn_options,
        )


class LocalNemotronSpeechStream(stt.SpeechStream):
    def __init__(
        self,
        *,
        stt: LocalNemotronSTT,
        ws_url: str,
        language: str = "auto",
        conn_options: APIConnectOptions,
    ) -> None:
        super().__init__(
            stt=stt,
            conn_options=conn_options,
            sample_rate=SAMPLE_RATE,
        )
        self._ws_url = ws_url
        self._target_lang = language
        self._language = LanguageCode(language)

    @utils.log_exceptions(logger=None)
    async def _run(self) -> None:
        # Default ClientSession timeout is 5min total; an STT WebSocket should
        # stay open for the lifetime of the room. Disable it.
        timeout = aiohttp.ClientTimeout(total=None, connect=15.0)
        session = aiohttp.ClientSession(timeout=timeout)
        try:
            backoff = 1.0
            while True:
                try:
                    await self._run_once(session)
                    # Clean exit (input channel closed) — done.
                    return
                except (
                    aiohttp.ClientError,
                    aiohttp.WSServerHandshakeError,
                    asyncio.TimeoutError,
                    ConnectionError,
                ):
                    # Transient: log, back off, retry.
                    await asyncio.sleep(backoff)
                    backoff = min(backoff * 2, 10.0)
        finally:
            await session.close()

    async def _run_once(self, session: aiohttp.ClientSession) -> None:
        try:
            ws = await asyncio.wait_for(
                session.ws_connect(
                    self._ws_url,
                    heartbeat=20.0,    # client-side keepalive
                    autoping=True,     # auto-respond to server pings
                    receive_timeout=None,
                ),
                timeout=self._conn_options.timeout,
            )
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            raise APIConnectionError(
                f"Could not connect to local STT at {self._ws_url}: {e}"
            ) from e

        # Pin the target language before any audio so the first chunk is decoded
        # with the right language prompt. "auto" lets the model detect it.
        await ws.send_str(json.dumps({"type": "config", "language": self._target_lang}))

        try:
            send_task = asyncio.create_task(self._send_loop(ws))
            recv_task = asyncio.create_task(self._recv_loop(ws))

            done, pending = await asyncio.wait(
                [send_task, recv_task],
                return_when=asyncio.FIRST_COMPLETED,
            )

            for t in pending:
                t.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await t

            for t in done:
                exc = t.exception()
                if exc is not None:
                    raise exc
        finally:
            if not ws.closed:
                await ws.close()

    async def _send_loop(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        # Forward 50ms PCM chunks; the server batches into model-sized chunks itself.
        audio_bstream = utils.audio.AudioByteStream(
            sample_rate=SAMPLE_RATE,
            num_channels=NUM_CHANNELS,
            samples_per_channel=SAMPLE_RATE // 20,
        )

        async for data in self._input_ch:
            if isinstance(data, rtc.AudioFrame):
                for frame in audio_bstream.write(data.data.tobytes()):
                    await ws.send_bytes(frame.data.tobytes())
            elif isinstance(data, self._FlushSentinel):
                for frame in audio_bstream.flush():
                    await ws.send_bytes(frame.data.tobytes())
                await ws.send_str(json.dumps({"type": "flush"}))

    async def _recv_loop(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        async for msg in ws:
            if msg.type == aiohttp.WSMsgType.CLOSED:
                return
            if msg.type != aiohttp.WSMsgType.TEXT:
                continue
            try:
                payload = json.loads(msg.data)
            except (ValueError, TypeError):
                continue

            msg_type = payload.get("type")
            text = payload.get("text", "") or ""

            if msg_type == "delta":
                if text:
                    self._event_ch.send_nowait(
                        stt.SpeechEvent(
                            type=stt.SpeechEventType.INTERIM_TRANSCRIPT,
                            alternatives=[
                                stt.SpeechData(text=text, language=self._language)
                            ],
                        )
                    )
            elif msg_type == "final":
                if text:
                    self._event_ch.send_nowait(
                        stt.SpeechEvent(
                            type=stt.SpeechEventType.FINAL_TRANSCRIPT,
                            alternatives=[
                                stt.SpeechData(text=text, language=self._language)
                            ],
                        )
                    )
            elif msg_type == "error":
                raise APIConnectionError(
                    f"Local STT error: {payload.get('message', 'unknown')}"
                )
            # "ready" — handshake ack, no-op
