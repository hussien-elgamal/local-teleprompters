import asyncio
import logging
import os

from dotenv import load_dotenv
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    AutoSubscribe,
    JobContext,
    cli,
    room_io,
)

from local_stt import LocalNemotronSTT

logger = logging.getLogger("teleprompter-agent")

load_dotenv(".env.local")


server = AgentServer()


@server.rtc_session(agent_name="local-teleprompter")
async def entrypoint(ctx: JobContext):
    ctx.log_context_fields = {"room": ctx.room.name}

    # Canonical order: connect, then start the session. Internal
    # `set_attributes` calls inside session.start need a connected room.
    await ctx.connect(auto_subscribe=AutoSubscribe.AUDIO_ONLY)

    stt_base_url = os.environ.get("STT_BASE_URL", "http://localhost:8000/v1")
    # "auto" lets the multilingual model detect the language from the audio.
    # Pin one (e.g. STT_LANGUAGE=es-ES) to avoid code-switching on short phrases.
    stt_language = os.environ.get("STT_LANGUAGE", "auto")

    session = AgentSession(
        stt=LocalNemotronSTT(base_url=stt_base_url, language=stt_language),
    )

    @session.on("user_input_transcribed")
    def on_transcript(ev):
        marker = "final" if ev.is_final else "interim"
        logger.info(f"[{marker}] {ev.transcript}")

    # No TTS, so disable the audio output channel — keeps RoomIO from spinning
    # up a TranscriptSynchronizer waiting on a never-published audio track.
    await session.start(
        agent=Agent(instructions="Transcribe the user's speech."),
        room=ctx.room,
        room_options=room_io.RoomOptions(audio_output=False),
    )

    # Workaround for @livekit/components-react@2.9.20 useAgent:
    # the hook only registers its AttributesChanged listener inside a
    # useEffect that fires AFTER React sees the agent participant — it
    # never reads agentParticipant.attributes at that moment. AgentSession
    # sets `lk.agent.state="listening"` during session.start(), which lands
    # before that useEffect runs, so the listener never sees a change and
    # the hook reports state='connecting' forever. Its 20s timeout then
    # fires "Agent joined the room but did not complete initializing", and
    # the connected useAgentErrors hook calls end(), disconnecting the
    # browser (CLIENT_INITIATED). We force a fresh AttributesChanged event
    # here, after the frontend listener has had time to attach. The brief
    # detour through "initializing" guarantees a value change so
    # livekit-client publishes the update even when the cache already
    # holds "listening".
    await asyncio.sleep(0.5)
    await ctx.room.local_participant.set_attributes({"lk.agent.state": "initializing"})
    await asyncio.sleep(0.05)
    await ctx.room.local_participant.set_attributes({"lk.agent.state": "listening"})


if __name__ == "__main__":
    cli.run_app(server)
