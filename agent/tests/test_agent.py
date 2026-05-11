"""Smoke tests for the teleprompter agent.

The agent has no LLM or TTS, so the usual response-evaluation pattern doesn't
apply. We just verify that the local streaming STT plugin can be constructed
and that the AgentSession accepts it without blowing up — a shape check that
fails loudly if the upstream APIs change.
"""

import pytest
from livekit.agents import Agent, AgentSession

from local_stt import LocalNemotronSTT, _http_to_ws_stream_url


def test_url_conversion_http() -> None:
    assert (
        _http_to_ws_stream_url("http://localhost:8000/v1")
        == "ws://localhost:8000/v1/audio/stream"
    )


def test_url_conversion_https() -> None:
    assert (
        _http_to_ws_stream_url("https://example.com/v1")
        == "wss://example.com/v1/audio/stream"
    )


def test_url_conversion_trailing_slash() -> None:
    assert (
        _http_to_ws_stream_url("http://localhost:8000/v1/")
        == "ws://localhost:8000/v1/audio/stream"
    )


@pytest.mark.asyncio
async def test_session_constructs_with_local_stt() -> None:
    stt = LocalNemotronSTT(base_url="http://localhost:8000/v1")

    async with AgentSession(stt=stt) as session:
        transcripts: list[tuple[bool, str]] = []

        @session.on("user_input_transcribed")
        def _(ev) -> None:
            transcripts.append((ev.is_final, ev.transcript))

        await session.start(Agent(instructions="Transcribe the user's speech."))

        # No audio was pushed, but the handler must be registered without error
        # and the session must be started.
        assert session is not None
        assert transcripts == []
