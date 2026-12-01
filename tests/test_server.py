"""Tests for the WebSocket audio server (Day 7).

Most tests drive VoiceSession directly — no network, no microphone —
and one test runs a real server and client against each other in
process, to prove the wire protocol works end to end.
"""

import asyncio
import json

from voice.audio import samples_to_bytes, sine_wave
from voice.server import VoiceSession, create_handler

FRAME = 320  # samples in a 20 ms frame at 16 kHz


def loud_frame():
    return sine_wave(440, 20, 16000, amplitude=12000)


def quiet_frame():
    return [0] * FRAME


def feed(session, frames):
    """Feed frames of audio; returns all outgoing messages."""
    messages = []
    for frame in frames:
        messages.extend(session.handle_audio(samples_to_bytes(frame)))
    return messages


def split(messages):
    """Split outgoing messages into (json events, audio byte blobs)."""
    events = [m for m in messages if isinstance(m, dict)]
    audio = [m for m in messages if isinstance(m, bytes)]
    return events, audio


def speak(session, loud=30, quiet=30):
    """One utterance: loud frames, then enough silence to end it."""
    return feed(session, [loud_frame()] * loud + [quiet_frame()] * quiet)


def test_audio_turn_end_to_end():
    session = VoiceSession()
    messages = speak(session)
    events, audio = split(messages)
    kinds = [e["type"] for e in events]
    assert "speech_start" in kinds
    assert "speech_end" in kinds
    assert {"type": "transcript", "text": "hello world"} in events
    assert {"type": "reply", "text": "You said: hello world"} in events
    assert audio, "reply audio should stream back as binary"
    done = [e for e in events if e["type"] == "turn_done"][0]
    assert done["turns"] == 1
    assert done["latency_ms"] >= 0
    assert session.turns == 1


def test_partials_arrive_while_speaking():
    session = VoiceSession()
    messages = feed(session, [loud_frame()] * 30)
    events, _ = split(messages)
    partials = [e["text"] for e in events if e["type"] == "partial"]
    assert partials, "streaming STT should emit partials mid-utterance"
    assert partials[-1] == "hello world"


def test_silence_only_produces_no_turn():
    session = VoiceSession()
    messages = feed(session, [quiet_frame()] * 40)
    events, audio = split(messages)
    assert not [e for e in events if e["type"] in ("transcript", "reply")]
    assert not audio
    assert session.turns == 0


def test_text_message_runs_a_turn_without_audio():
    session = VoiceSession()
    messages = session.handle_text(json.dumps({"type": "text",
                                               "text": "hello"}))
    events, audio = split(messages)
    assert {"type": "transcript", "text": "hello"} in events
    assert {"type": "reply",
            "text": "Hello! How can I help you today?"} in events
    assert audio
    assert session.turns == 1


def test_empty_text_message_is_ignored():
    session = VoiceSession()
    assert session.handle_text(json.dumps({"type": "text",
                                          "text": "  "})) == []
    assert session.turns == 0


def test_config_changes_sample_rate():
    session = VoiceSession()
    messages = session.handle_text(json.dumps({"type": "config",
                                               "sample_rate": 8000}))
    assert messages == [{"type": "listening", "sample_rate": 8000}]
    assert session.sample_rate == 8000


def test_config_rejects_unknown_sample_rate():
    session = VoiceSession()
    messages = session.handle_text(json.dumps({"type": "config",
                                               "sample_rate": 12345}))
    assert messages[0]["type"] == "error"
    assert session.sample_rate == 16000


def test_malformed_json_is_an_error_event():
    session = VoiceSession()
    assert session.handle_text("not json")[0]["type"] == "error"


def test_message_without_type_is_an_error_event():
    session = VoiceSession()
    assert session.handle_text(json.dumps({"hello": 1}))[0]["type"] == "error"


def test_unknown_message_type_is_an_error_event():
    session = VoiceSession()
    messages = session.handle_text(json.dumps({"type": "dance"}))
    assert messages[0]["type"] == "error"


def test_finish_flushes_an_open_utterance():
    session = VoiceSession()
    feed(session, [loud_frame()] * 30)
    events, audio = split(session.finish())
    assert {"type": "transcript", "text": "hello world"} in events
    assert audio
    assert session.turns == 1


def test_second_utterance_uses_next_script_line():
    session = VoiceSession()
    speak(session)
    events, _ = split(speak(session))
    assert {"type": "transcript", "text": "what time is it"} in events
    assert session.turns == 2


def test_audio_ms_received_is_tracked():
    session = VoiceSession()
    feed(session, [loud_frame()] * 50)
    assert session.audio_ms_received == 50 * 20


def test_socket_round_trip():
    """A real client talks to a real server over a local socket."""
    from websockets.asyncio.client import connect
    from websockets.asyncio.server import serve

    async def run():
        async with serve(create_handler(), "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            async with connect(f"ws://127.0.0.1:{port}") as ws:
                greeting = json.loads(await ws.recv())
                assert greeting == {"type": "listening",
                                    "sample_rate": 16000}
                for _ in range(30):
                    await ws.send(samples_to_bytes(loud_frame()))
                for _ in range(30):
                    await ws.send(samples_to_bytes(quiet_frame()))
                events, audio = [], []
                while True:
                    message = await asyncio.wait_for(ws.recv(), timeout=5)
                    if isinstance(message, bytes):
                        audio.append(message)
                    else:
                        event = json.loads(message)
                        events.append(event)
                        if event["type"] == "turn_done":
                            break
                kinds = [e["type"] for e in events]
                assert "transcript" in kinds
                assert "reply" in kinds
                assert audio, "reply audio should arrive as binary frames"

    asyncio.run(run())
