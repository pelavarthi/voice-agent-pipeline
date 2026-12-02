import pytest

from voice.agent import SpokenTurn, VoiceAgent, create_agent
from voice.llm import Conversation, FakeLanguageModel
from voice.tts import FakeSynthesizer


def test_greeting_turn_replies_and_plays_one_chunk_per_word():
    agent = VoiceAgent()
    turn = agent.respond("hello")
    assert turn.reply_text == "Hello! How can I help you today?"
    assert turn.user_text == "hello"
    # Fake synthesizer: one audio chunk per word, seven words in the reply.
    assert turn.chunks_played == 7
    assert len(agent.played_chunks) == 7


def test_audio_duration_matches_the_reply():
    agent = VoiceAgent()
    turn = agent.respond("hello")
    # 7 words at 150 ms, 6 gaps at 20 ms.
    assert turn.audio_ms == pytest.approx(7 * 150 + 6 * 20)


def test_empty_line_plays_nothing():
    agent = VoiceAgent()
    turn = agent.respond("   ")
    assert turn == SpokenTurn(
        user_text="", reply_text="", chunks_played=0, audio_ms=0.0
    )
    assert agent.turn_count == 0
    assert agent.played_chunks == []


def test_conversation_state_carries_across_turns():
    agent = VoiceAgent()
    agent.respond("hello")
    turn = agent.respond("tell me a joke")
    assert "programmer" in turn.reply_text
    assert agent.turn_count == 2
    assert len(agent.played_chunks) == 7 + 12


def test_custom_sink_receives_the_chunks_in_order():
    heard = []
    agent = VoiceAgent(sink=heard.append)
    agent.respond("hello")
    assert len(heard) == 7
    assert all(chunk.samples for chunk in heard)
    assert heard[-1].is_last


def test_custom_model_and_synthesizer_are_used():
    model = FakeLanguageModel(canned={"ping": "pong"})
    agent = VoiceAgent(
        conversation=Conversation(model=model),
        synthesizer=FakeSynthesizer(ms_per_word=10, gap_ms=0),
    )
    turn = agent.respond("ping")
    assert turn.reply_text == "pong"
    assert turn.chunks_played == 1
    assert turn.audio_ms == pytest.approx(10)


def test_run_script_drives_several_lines():
    agent = VoiceAgent()
    turns = agent.run_script(["hello", "tell me a joke"])
    assert len(turns) == 2
    assert turns[0].reply_text == "Hello! How can I help you today?"
    assert "programmer" in turns[1].reply_text
    assert agent.turn_count == 2


def test_run_script_stops_at_quit():
    agent = VoiceAgent()
    turns = agent.run_script(["hello", "quit", "tell me a joke"])
    assert len(turns) == 1
    assert agent.turn_count == 1


def test_run_script_stops_at_exit():
    agent = VoiceAgent()
    turns = agent.run_script(["exit"])
    assert turns == []


def test_text_loop_prints_reply_and_audio_summary():
    lines = iter(["hello", "quit"])
    printed = []
    agent = VoiceAgent()
    agent.run_text_loop(input_fn=lambda _: next(lines), output_fn=printed.append)
    assert printed[0].startswith("Voice agent ready")
    assert printed[1] == "agent: Hello! How can I help you today?"
    assert printed[2] == "[played 7 audio chunks, 1170 ms]"
    assert printed[3].startswith("latency ")
    assert "llm" in printed[3]
    assert printed[4] == "Goodbye!"


def test_text_loop_skips_empty_lines():
    lines = iter(["  ", "quit"])
    printed = []
    agent = VoiceAgent()
    agent.run_text_loop(input_fn=lambda _: next(lines), output_fn=printed.append)
    assert agent.turn_count == 0
    assert printed[-1] == "Goodbye!"


def test_text_loop_ends_cleanly_on_eof():
    def raise_eof(_prompt):
        raise EOFError

    printed = []
    agent = VoiceAgent()
    agent.run_text_loop(input_fn=raise_eof, output_fn=printed.append)
    assert printed[-1] == "\nGoodbye!"


def test_factory_builds_a_working_agent():
    agent = create_agent()
    assert isinstance(agent, VoiceAgent)
    assert agent.respond("hello").reply_text.startswith("Hello!")


def test_agent_exposes_its_turn_count():
    agent = VoiceAgent()
    assert agent.turn_count == 0
    agent.respond("hello")
    assert agent.turn_count == 1
