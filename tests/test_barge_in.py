"""Tests for barge-in (Day 8).

The controller plays a reply one chunk at a time and listens to the
mic frames that arrived during each chunk. Loud frames are a sine
tone at 440 Hz, quiet frames are silence; the VAD needs five loud
frames in a row before it calls it speech, so a single blip never
cuts a reply off. With the fake synthesizer one chunk is one word,
so the spoken/discarded split is exact word for word.
"""

import json

import pytest

from voice.agent import VoiceAgent
from voice.audio import samples_to_bytes, sine_wave
from voice.barge_in import (
    BargeInController,
    Interruption,
    speak_interruptibly,
)
from voice.llm import Conversation, FakeLanguageModel
from voice.server import VoiceSession
from voice.tts import FakeSynthesizer

RATE = 16000
FRAME = 320  # samples in a 20 ms frame at 16 kHz
REPLY = "one two three four five six seven"


def loud_frame():
    return sine_wave(440, 20, RATE, amplitude=12000)


def quiet_frame():
    return [0] * FRAME


def feed(session, frames):
    messages = []
    for frame in frames:
        messages.extend(session.handle_audio(samples_to_bytes(frame)))
    return messages


def test_silent_mic_plays_the_whole_reply():
    controller = BargeInController()
    played = []
    result = controller.speak(REPLY, FakeSynthesizer(),
                              [quiet_frame()] * 100, played.append)
    assert result == Interruption(
        interrupted=False,
        chunks_played=7,
        chunks_discarded=0,
        spoken_text=REPLY,
        discarded_text="",
        spoken_ms=pytest.approx(7 * 150 + 6 * 20),
    )
    assert len(played) == 7
    assert played[-1].is_last


def test_user_speech_stops_the_reply_mid_sentence():
    controller = BargeInController()
    played = []
    # Quiet through the first chunk, then loud: the VAD confirms
    # speech on the fifth loud frame, during the second chunk.
    frames = [quiet_frame()] * 8 + [loud_frame()] * 10 + [quiet_frame()] * 50
    result = controller.speak(REPLY, FakeSynthesizer(), frames,
                              played.append)
    assert result.interrupted
    assert result.chunks_played == 2
    assert result.chunks_discarded == 5
    assert result.spoken_text == "one two"
    assert result.discarded_text == "three four five six seven"
    assert result.spoken_ms == pytest.approx(2 * 170)
    assert len(played) == 2
    assert controller.queue.is_empty
    assert not controller.speaking


def test_a_single_loud_blip_does_not_interrupt():
    controller = BargeInController()
    played = []
    frames = [quiet_frame()] * 8 + [loud_frame()] + [quiet_frame()] * 100
    result = controller.speak(REPLY, FakeSynthesizer(), frames,
                              played.append)
    assert not result.interrupted
    assert result.chunks_played == 7
    assert result.spoken_text == REPLY


def test_no_mic_frames_plays_everything():
    result = speak_interruptibly(REPLY, FakeSynthesizer(), [],
                                 lambda c: None)
    assert not result.interrupted
    assert result.chunks_played == 7
    assert result.spoken_text == REPLY


def test_speech_before_a_reply_is_not_a_barge_in():
    controller = BargeInController()
    assert not controller.listen(loud_frame())
    assert not controller.listen(loud_frame())
    played = []
    result = controller.speak(REPLY, FakeSynthesizer(),
                              [quiet_frame()] * 100, played.append)
    assert not result.interrupted
    assert result.chunks_played == 7


def test_interrupt_clears_the_queue_and_reports_what_played():
    controller = BargeInController()
    played = []
    controller.begin_reply(REPLY, FakeSynthesizer())
    assert controller.speaking
    assert controller.play_step(played.append) is not None
    result = controller.interrupt()
    assert result.interrupted
    assert result.chunks_played == 1
    assert result.chunks_discarded == 6
    assert result.spoken_text == "one"
    assert result.discarded_text == "two three four five six seven"
    assert controller.queue.is_empty
    assert not controller.speaking
    assert controller.interrupt() is None  # nothing left to interrupt


def test_empty_reply_plays_just_the_end_marker():
    result = speak_interruptibly("", FakeSynthesizer(), [],
                                 lambda c: None)
    assert not result.interrupted
    assert result.chunks_played == 1
    assert result.spoken_text == ""


def test_play_step_returns_none_when_nothing_is_playing():
    controller = BargeInController()
    assert controller.play_step(lambda c: None) is None
    assert controller.result() == Interruption()


def test_agent_respond_cuts_the_reply_short_on_mic_speech():
    agent = VoiceAgent()
    frames = [quiet_frame()] * 8 + [loud_frame()] * 10 + [quiet_frame()] * 50
    turn = agent.respond("hello", mic_frames=frames)
    assert turn.reply_text == "Hello! How can I help you today?"
    assert turn.interrupted
    assert turn.chunks_played == 2
    assert turn.spoken_text == "Hello! How"
    assert turn.discarded_text == "can I help you today?"
    assert turn.audio_ms == pytest.approx(2 * 170)
    # The history keeps only the words the user actually heard.
    assert agent.conversation.messages[-1].content == "Hello! How"
    assert agent.conversation.turns[-1].reply_text == "Hello! How"
    assert agent.turn_count == 1


def test_agent_respond_without_mic_frames_is_unchanged():
    agent = VoiceAgent()
    turn = agent.respond("hello")
    assert not turn.interrupted
    assert turn.spoken_text == turn.reply_text
    assert turn.discarded_text == ""
    assert turn.chunks_played == 7


def test_agent_keeps_talking_after_a_barge_in():
    agent = VoiceAgent()
    frames = [quiet_frame()] * 8 + [loud_frame()] * 10 + [quiet_frame()] * 50
    agent.respond("hello", mic_frames=frames)
    turn = agent.respond("tell me a joke")
    assert not turn.interrupted
    assert "programmer" in turn.reply_text
    assert turn.chunks_played == 12
    assert agent.turn_count == 2


def test_amend_last_reply_rewrites_the_recorded_reply():
    conversation = Conversation(model=FakeLanguageModel(canned={"ping": "pong"}))
    conversation.turn("ping")
    assert conversation.messages[-1].content == "pong"
    conversation.amend_last_reply("po")
    assert conversation.messages[-1].content == "po"
    assert conversation.turns[-1].reply_text == "po"


def test_session_emits_barge_in_when_user_talks_over_a_reply():
    session = VoiceSession()
    session.handle_text(json.dumps({"type": "text", "text": "hello"}))
    messages = feed(session, [loud_frame()] * 6)
    events = [m for m in messages if isinstance(m, dict)]
    kinds = [e["type"] for e in events]
    assert "barge_in" in kinds
    assert kinds.index("barge_in") < kinds.index("speech_start")
    barge_in = [e for e in events if e["type"] == "barge_in"][0]
    assert barge_in["reply_text"] == "Hello! How can I help you today?"


def test_no_barge_in_once_the_reply_has_finished_playing():
    session = VoiceSession()
    session.handle_text(json.dumps({"type": "text", "text": "hello"}))
    # Stand in for time passing: the reply was sent long ago.
    session._reply_in_flight["sent_at"] -= 10
    messages = feed(session, [loud_frame()] * 6)
    events = [m for m in messages if isinstance(m, dict)]
    kinds = [e["type"] for e in events]
    assert "barge_in" not in kinds
    assert "speech_start" in kinds


def test_no_barge_in_without_a_reply_in_flight():
    session = VoiceSession()
    messages = feed(session, [loud_frame()] * 6)
    events = [m for m in messages if isinstance(m, dict)]
    kinds = [e["type"] for e in events]
    assert "barge_in" not in kinds
    assert "speech_start" in kinds
