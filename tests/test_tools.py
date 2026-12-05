import re

import pytest

from voice.agent import VoiceAgent
from voice.llm import Conversation
from voice.tools import (
    FakeWeatherProvider,
    Tool,
    ToolCall,
    ToolRegistry,
    ToolResult,
    create_time_tool,
    create_weather_tool,
    default_tool_registry,
    get_time,
    get_weather,
)


def test_time_tool_returns_a_speakable_time():
    result = get_time()
    assert result.ok
    assert re.match(r"It's \d{1,2}:\d{2} [AP]M\.", result.text)


def test_time_tool_names_the_timezone():
    result = get_time("London")
    assert result.ok
    assert "London" in result.text or "GMT" in result.text or "BST" in result.text
    assert re.search(r"\d{1,2}:\d{2} [AP]M", result.text)


def test_time_tool_accepts_a_timezone_alias():
    assert get_time("eastern").ok
    assert get_time("America/New_York").ok


def test_time_tool_rejects_an_unknown_timezone():
    result = get_time("Mars/Olympus")
    assert not result.ok
    assert "Mars/Olympus" in result.text


def test_weather_tool_reports_the_fake_forecast():
    result = get_weather("Charlottesville")
    assert result.ok
    assert result.text == (
        "In Charlottesville it's sunny and 75 degrees Fahrenheit."
    )
    assert result.data["condition"] == "sunny"
    assert result.data["temp_c"] == 24


def test_weather_tool_is_case_insensitive_about_cities():
    result = get_weather("london")
    assert result.ok
    assert "London" in result.text
    assert "rainy" in result.text


def test_weather_tool_answers_unknown_cities_with_the_default():
    result = get_weather("Nowhereville")
    assert result.ok
    assert "Nowhereville" in result.text
    assert "clear" in result.text


def test_weather_tool_needs_a_city():
    result = get_weather("")
    assert not result.ok
    assert "city" in result.text


def test_weather_tool_uses_a_custom_provider():
    provider = FakeWeatherProvider(
        forecasts={"Paris": {"condition": "windy", "temp_c": 10}}
    )
    result = get_weather("Paris", provider)
    assert result.text == "In Paris it's windy and 50 degrees Fahrenheit."


def test_registry_calls_a_tool_by_name():
    registry = default_tool_registry()
    result = registry.call("weather", {"city": "London"})
    assert result.ok
    assert "London" in result.text


def test_registry_reports_an_unknown_tool():
    registry = default_tool_registry()
    result = registry.call("teleport", {})
    assert not result.ok
    assert "teleport" in result.text


def test_registry_turns_a_crashing_tool_into_a_failed_result():
    def boom(_args):
        raise RuntimeError("kaboom")

    registry = ToolRegistry([Tool("boom", "explodes", boom)])
    assert not registry.call("boom").ok


def test_registry_describes_its_tools():
    registry = default_tool_registry()
    assert registry.names() == ["time", "weather"]
    assert "time:" in registry.describe()
    assert "weather:" in registry.describe()


def test_match_finds_the_time():
    assert default_tool_registry().match("what time is it") == ToolCall(
        "time", {}
    )
    assert default_tool_registry().match("what's the time") == ToolCall(
        "time", {}
    )


def test_match_finds_the_time_in_a_timezone():
    assert default_tool_registry().match(
        "what time is it in London"
    ) == ToolCall("time", {"timezone": "London"})


def test_match_finds_weather_with_a_city():
    assert default_tool_registry().match(
        "what's the weather in Charlottesville"
    ) == ToolCall("weather", {"city": "Charlottesville"})
    assert default_tool_registry().match(
        "how is the weather in New York?"
    ) == ToolCall("weather", {"city": "New York"})


def test_match_finds_weather_without_a_city():
    assert default_tool_registry().match(
        "how is the weather today"
    ) == ToolCall("weather", {})


def test_match_returns_none_for_ordinary_chat():
    assert default_tool_registry().match("hello") is None
    assert default_tool_registry().match("tell me a joke") is None


def test_conversation_speaks_the_time():
    convo = Conversation()
    reply = convo.turn("what time is it")
    assert re.match(r"It's \d{1,2}:\d{2} [AP]M\.", reply)
    assert convo.last_tool_call == ToolCall("time", {})
    roles = [m.role for m in convo.messages]
    assert roles == ["system", "user", "tool", "assistant"]
    assert convo.messages[2].content == reply


def test_conversation_speaks_the_weather():
    convo = Conversation()
    reply = convo.turn("weather in Charlottesville")
    assert reply == "In Charlottesville it's sunny and 75 degrees Fahrenheit."
    assert convo.last_tool_call == ToolCall(
        "weather", {"city": "Charlottesville"}
    )


def test_conversation_uses_home_city_when_none_is_given():
    convo = Conversation()
    convo.turn("I live in Charlottesville")
    reply = convo.turn("what's the weather")
    assert "Charlottesville" in reply
    assert convo.last_tool_call == ToolCall(
        "weather", {"city": "Charlottesville"}
    )


def test_conversation_without_a_home_city_still_answers():
    convo = Conversation()
    reply = convo.turn("what's the weather")
    assert "I need a city" in reply


def test_conversation_without_a_tool_resets_last_tool_call():
    convo = Conversation()
    convo.turn("what time is it")
    assert convo.last_tool_call is not None
    convo.turn("hello")
    assert convo.last_tool_call is None


def test_conversation_with_an_empty_registry_has_no_tools():
    convo = Conversation(tools=ToolRegistry([]))
    reply = convo.turn("what time is it")
    assert reply == "You said: what time is it"
    assert convo.last_tool_call is None


def test_stream_turn_speaks_the_tool_result():
    convo = Conversation()
    chunks = list(convo.stream_turn("weather in London"))
    assert "".join(chunks).strip() == (
        "In London it's rainy and 54 degrees Fahrenheit."
    )
    assert convo.last_tool_call == ToolCall("weather", {"city": "London"})


def test_agent_turn_reports_the_tool_and_plays_the_answer():
    agent = VoiceAgent()
    turn = agent.respond("what time is it")
    assert turn.tool_used == "time"
    assert re.match(r"It's \d{1,2}:\d{2} [AP]M\.", turn.reply_text)
    # The answer is spoken back: one chunk per word of the reply.
    assert turn.chunks_played == len(turn.reply_text.split())
    assert turn.chunks_played > 0


def test_agent_turn_without_a_tool_reports_none():
    agent = VoiceAgent()
    turn = agent.respond("hello")
    assert turn.tool_used == ""
    assert turn.chunks_played == 7


def test_agent_exposes_its_tools():
    agent = VoiceAgent()
    assert agent.tools.names() == ["time", "weather"]


def test_text_loop_notes_the_tool_used():
    lines = iter(["weather in Charlottesville", "quit"])
    printed = []
    agent = VoiceAgent()
    agent.run_text_loop(input_fn=lambda _: next(lines), output_fn=printed.append)
    assert printed[1] == (
        "agent: In Charlottesville it's sunny and 75 degrees Fahrenheit."
    )
    assert printed[2] == "[looked up weather]"
