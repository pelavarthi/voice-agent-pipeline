"""Tests for the end-to-end demo (Day 14).

The demo runs the whole pipeline on a scripted call and checks seven
guarantees. These tests run it in-process: the default script passes
every check, and a script that never asks about the weather fails
exactly the weather check, so a broken demo is caught, not silent.
"""

import importlib.util
from pathlib import Path

_DEMO_PATH = Path(__file__).resolve().parent.parent / "demo" / "demo.py"
_spec = importlib.util.spec_from_file_location("voice_demo", _DEMO_PATH)
demo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(demo)


def _silent(_line):
    pass


def test_demo_passes_all_checks():
    result = demo.run_demo(output_fn=_silent)
    assert result.passed
    assert len(result.checks) == 7
    assert all(check.passed for check in result.checks)
    assert len(result.turns) == 4  # three scripted turns, plus barge-in
    assert result.turns[0].reply_text
    assert result.turns[1].tool_used == "weather"
    assert result.turns[2].tool_used == "time"
    assert result.turns[3].interrupted


def test_demo_main_returns_zero():
    assert demo.main() == 0


def test_demo_fails_the_weather_check_without_a_weather_question():
    script = [
        "my name is Pranav",
        "hello",
        "what time is it in London",
    ]
    result = demo.run_demo(script=script, output_fn=_silent)
    assert not result.passed
    by_name = {check.name: check for check in result.checks}
    assert not by_name["weather question used the weather tool"].passed
    assert by_name["memory remembers the name"].passed
    assert by_name["time question used the time tool"].passed


def test_demo_reports_a_failed_check_in_its_output():
    lines = []
    script = [
        "my name is Pranav",
        "hello",
        "what time is it in London",
    ]
    demo.run_demo(script=script, output_fn=lines.append)
    joined = "\n".join(lines)
    assert "[FAIL] weather question used the weather tool" in joined
    assert "[PASS] memory remembers the name" in joined
