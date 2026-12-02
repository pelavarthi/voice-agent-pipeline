"""Tests for turn-taking polish (Day 9).

Endpointing tuning, backchannels, and the latency budget — plus the
wiring into the agent and the server session.
"""

import pytest

from voice.agent import VoiceAgent
from voice.audio import samples_for_ms, sine_wave
from voice.server import VoiceSession
from voice.turn_taking import (
    Backchanneler,
    LatencyBudget,
    TurnTaker,
)

RATE = 16000
FRAME_MS = 20
FRAME = 320  # samples in a 20 ms frame at 16 kHz


def make_stream(*parts):
    """Build samples from ("silence"|"tone", milliseconds) parts."""
    out = []
    for kind, ms in parts:
        if kind == "silence":
            out += [0] * samples_for_ms(ms, RATE)
        elif kind == "tone":
            out += sine_wave(440, ms, RATE, amplitude=12000)
    return out


def frames_of(samples, frame_ms=FRAME_MS, rate=RATE):
    n = samples_for_ms(frame_ms, rate)
    return [samples[i:i + n] for i in range(0, len(samples), n)]


def loud_frame():
    return sine_wave(440, 20, 16000, amplitude=12000)


def quiet_frame():
    return [0] * FRAME


# --- LatencyBudget ---


def test_budget_totals_stages_and_spots_over_budget():
    budget = LatencyBudget()
    budget.record("llm", 300)
    budget.record("tts", 100)
    assert budget.total_ms == 400
    assert budget.stage_ms("stt") == 0.0
    assert not budget.over_budget
    budget.record("stt", 500)
    assert budget.total_ms == 900
    assert budget.over_budget


def test_budget_render_lists_each_stage():
    budget = LatencyBudget()
    budget.record("llm", 300)
    rendered = budget.render()
    assert rendered.startswith("latency 300ms / 800ms budget")
    assert "llm" in rendered
    assert "300ms" in rendered


def test_budget_render_flags_a_stage_over_its_own_budget():
    budget = LatencyBudget()
    budget.record("llm", 400)
    assert "over" in budget.render()
    assert "over budget" not in budget.render()


def test_budget_render_says_so_when_the_turn_is_over_budget():
    budget = LatencyBudget()
    budget.record("llm", 900)
    assert "over budget" in budget.render()


# --- Backchanneler ---


def test_backchanneler_needs_speech_and_a_pause():
    backchanneler = Backchanneler()
    assert backchanneler.maybe(100, 300, 0) is None  # too little speech
    assert backchanneler.maybe(1000, 100, 0) is None  # no real pause
    assert backchanneler.maybe(1000, 300, 0) == "mm-hmm"


def test_backchanneler_waits_between_backchannels_and_rotates():
    backchanneler = Backchanneler()
    assert backchanneler.maybe(1000, 300, 0) == "mm-hmm"
    assert backchanneler.maybe(1000, 300, 500) is None  # too soon
    assert backchanneler.maybe(1000, 300, 2500) == "yeah"


def test_backchanneler_reset_starts_over():
    backchanneler = Backchanneler()
    assert backchanneler.maybe(1000, 300, 0) == "mm-hmm"
    backchanneler.reset()
    assert backchanneler.maybe(1000, 300, 0) == "mm-hmm"


# --- TurnTaker endpointing ---


def test_finished_sentence_shortens_the_timeout():
    taker = TurnTaker()
    for frame in frames_of(make_stream(("tone", 600))):
        taker.process(frame, partial_text="how are you?")
    assert taker.speaking
    # 250 ms is not a whole number of 20 ms frames, so it lands on 240.
    assert taker.silence_timeout_ms == pytest.approx(250, abs=20)


def test_long_utterance_lengthens_the_timeout():
    taker = TurnTaker()
    for frame in frames_of(make_stream(("tone", 7000))):
        taker.process(frame, partial_text="well you see")
    assert taker.speaking
    assert taker.silence_timeout_ms == 600


def test_short_burst_gets_a_shorter_timeout_than_a_mid_length_one():
    short = TurnTaker()
    for frame in frames_of(make_stream(("tone", 600))):
        short.process(frame, partial_text="well")
    assert short.silence_timeout_ms == 300
    mid = TurnTaker()
    for frame in frames_of(make_stream(("tone", 3000))):
        mid.process(frame, partial_text="well you see")
    assert mid.silence_timeout_ms == 400


def test_pause_mid_sentence_gets_one_backchannel():
    taker = TurnTaker()
    heard = []
    for frame in frames_of(make_stream(("tone", 1000))):
        _, backchannel = taker.process(frame, partial_text="well you see")
        if backchannel:
            heard.append(backchannel)
    for frame in frames_of(make_stream(("silence", 300))):
        _, backchannel = taker.process(frame, partial_text="well you see")
        if backchannel:
            heard.append(backchannel)
    assert heard == ["mm-hmm"]


def test_no_backchannel_when_the_sentence_is_finished():
    # A finished sentence ends the turn at 250 ms of silence, before
    # the 300 ms pause a backchannel needs.
    taker = TurnTaker()
    heard = []
    for frame in frames_of(make_stream(("tone", 1000))):
        taker.process(frame, partial_text="how are you?")
    for frame in frames_of(make_stream(("silence", 500))):
        event, backchannel = taker.process(frame, partial_text="how are you?")
        if backchannel:
            heard.append(backchannel)
    assert heard == []


def test_very_long_utterance_is_cut_off():
    taker = TurnTaker(max_utterance_ms=1000)
    ends = []
    for frame in frames_of(make_stream(("tone", 2000))):
        event, _ = taker.process(frame)
        if event is not None and event.kind == "end":
            ends.append(event)
    assert ends, "a 2 s ramble with a 1 s cap should be cut off"
    assert ends[0].segment.duration_ms == pytest.approx(1000, abs=50)


def test_flush_closes_an_open_utterance():
    taker = TurnTaker()
    for frame in frames_of(make_stream(("tone", 500))):
        taker.process(frame)
    assert taker.speaking
    event = taker.flush()
    assert event.kind == "end"
    assert not taker.speaking


# --- Wiring: agent and server ---


def test_agent_records_latency_stages_for_a_turn():
    agent = VoiceAgent()
    agent.respond("hello")
    budget = agent.last_latency
    assert budget.total_budget_ms == 800
    assert budget.stage_ms("llm") >= 0
    assert budget.stage_ms("tts") >= 0
    assert budget.stage_ms("playback") >= 0
    assert not budget.over_budget


def test_session_emits_a_backchannel_mid_utterance():
    from voice.audio import samples_to_bytes
    from voice.server import VoiceSession

    session = VoiceSession()
    messages = []
    for frame in [loud_frame()] * 50 + [quiet_frame()] * 15:
        messages.extend(session.handle_audio(samples_to_bytes(frame)))
    events = [m for m in messages if isinstance(m, dict)]
    backchannels = [e for e in events if e["type"] == "backchannel"]
    assert backchannels
    assert backchannels[0]["text"] == "mm-hmm"


def test_session_turn_done_carries_the_budget():
    from voice.audio import samples_to_bytes
    from voice.server import VoiceSession

    session = VoiceSession()
    messages = []
    for frame in [loud_frame()] * 30 + [quiet_frame()] * 30:
        messages.extend(session.handle_audio(samples_to_bytes(frame)))
    events = [m for m in messages if isinstance(m, dict)]
    done = [e for e in events if e["type"] == "turn_done"][0]
    assert done["budget_ms"] == 800
    assert done["over_budget"] is False
