"""Tools for the voice agent: time and weather lookups, spoken back.

A Tool is one thing the agent can look up instead of guessing: it has
a name, a short description for the model, and a run() that takes
named arguments and returns a ToolResult — a short sentence ready to
be spoken. The ToolRegistry holds the tools, matches a transcript
against them ("what time is it", "weather in Charlottesville"), and
runs the match. The Conversation asks the registry first each turn:
when a tool matches, its result goes into the history as a tool
message and the model speaks it, so the answer comes from the lookup,
not from the model's memory.

The weather tool reads from a WeatherProvider. The fake provider
answers from a small table of cities, so the loop is testable with no
API key; a real provider plugs in behind the same interface later.
"""

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime

try:
    from zoneinfo import ZoneInfo
except ImportError:  # pragma: no cover - Python 3.8 and older
    ZoneInfo = None

# Friendly names for timezones, so "what time is it in London" works
# without the caller knowing the IANA database by heart.
TIMEZONE_ALIASES = {
    "eastern": "America/New_York",
    "central": "America/Chicago",
    "mountain": "America/Denver",
    "pacific": "America/Los_Angeles",
    "london": "Europe/London",
    "paris": "Europe/Paris",
    "tokyo": "Asia/Tokyo",
    "utc": "UTC",
}


@dataclass
class ToolResult:
    """What a tool found: a speakable sentence, and the raw data behind it."""

    ok: bool
    text: str
    data: dict = field(default_factory=dict)


@dataclass
class Tool:
    """One lookup the agent can do: name, description, and the work."""

    name: str
    description: str
    run: object  # callable: dict of args -> ToolResult


@dataclass
class ToolCall:
    """A matched tool request: which tool, and with what arguments."""

    name: str
    args: dict = field(default_factory=dict)


def get_time(timezone=None):
    """The current time as a speakable sentence.

    With no timezone it is local time; with one it names the zone, so
    the spoken answer stays true ("It's 4:58 PM Eastern Standard
    Time"). An unknown zone is a failed result, not a crash.
    """
    if timezone is None:
        now = datetime.now()
        return ToolResult(True, f"It's {now:%I:%M %p}.".replace(" 0", " "))
    zone_name = TIMEZONE_ALIASES.get(timezone.lower(), timezone)
    if ZoneInfo is None:
        return ToolResult(False, "I can't look up timezones on this machine.")
    try:
        now = datetime.now(ZoneInfo(zone_name))
    except Exception:
        return ToolResult(False, f"I don't know the timezone {timezone}.")
    zone_label = now.tzname() or zone_name
    return ToolResult(
        True,
        f"It's {now:%I:%M %p} {zone_label}.".replace(" 0", " "),
        {"timezone": zone_name},
    )


class WeatherProvider(ABC):
    """Where weather comes from: a city in, a forecast out, or None."""

    @abstractmethod
    def forecast(self, city):
        """Return {"condition": str, "temp_c": number} or None."""


class FakeWeatherProvider(WeatherProvider):
    """Canned forecasts for a few cities, so tests need no API key.

    Any other city gets a mild default, so the agent still answers
    instead of stalling on a place it has never heard of.
    """

    def __init__(self, forecasts=None, default=None):
        self.forecasts = {
            city.lower(): data
            for city, data in (forecasts or {
                "Charlottesville": {"condition": "sunny", "temp_c": 24},
                "New York": {"condition": "cloudy", "temp_c": 18},
                "San Francisco": {"condition": "foggy", "temp_c": 16},
                "London": {"condition": "rainy", "temp_c": 12},
            }).items()
        }
        self.default = default or {"condition": "clear", "temp_c": 21}

    def forecast(self, city):
        return self.forecasts.get(city.lower(), self.default)


def _celsius_to_fahrenheit(temp_c):
    return round(temp_c * 9 / 5 + 32)


def get_weather(city, provider=None):
    """The weather in a city as a speakable sentence.

    Needs a city — without one there is nothing to look up. The fake
    provider answers from its table; a real one plugs in the same way.
    """
    if not city or not city.strip():
        return ToolResult(False, "I need a city to check the weather for.")
    city = city.strip()
    forecast = (provider or FakeWeatherProvider()).forecast(city)
    if forecast is None:
        return ToolResult(False, f"I couldn't get the weather for {city}.")
    temp_f = _celsius_to_fahrenheit(forecast["temp_c"])
    return ToolResult(
        True,
        f"In {city.title()} it's {forecast['condition']} "
        f"and {temp_f} degrees Fahrenheit.",
        {"city": city, "condition": forecast["condition"],
         "temp_c": forecast["temp_c"]},
    )


def create_weather_tool(provider=None):
    """A weather tool backed by the given provider, or the fake one."""
    return Tool(
        name="weather",
        description="the weather in a city; takes a city name",
        run=lambda args: get_weather(args.get("city"), provider),
    )


def create_time_tool():
    """A time tool: the current time, optionally in a named timezone."""
    return Tool(
        name="time",
        description="the current time; optionally in a named timezone",
        run=lambda args: get_time(args.get("timezone")),
    )


# Phrases that ask for a tool, in the order they are tried. Each named
# group in the pattern becomes an argument to the tool.
_TOOL_PATTERNS = [
    (re.compile(
        r"\bwhat(?:'s| is) the time(?: in (?P<timezone>[a-z]+))?",
        re.IGNORECASE,
    ), "time"),
    (re.compile(r"\bwhat time is it(?: in (?P<timezone>[a-z]+))?",
                re.IGNORECASE), "time"),
    (re.compile(
        r"\bweather in (?P<city>[a-zA-Z][a-zA-Z ]*?)[?.!]*$",
        re.IGNORECASE,
    ), "weather"),
    (re.compile(r"\bweather\b", re.IGNORECASE), "weather"),
]


class ToolRegistry:
    """The tools the agent knows, and how to reach them."""

    def __init__(self, tools=None):
        self._tools = {}
        for tool in tools or []:
            self.register(tool)

    def register(self, tool):
        """Add a tool; a later tool with the same name replaces it."""
        self._tools[tool.name] = tool

    def names(self):
        """The tool names, in the order they were registered."""
        return list(self._tools)

    def describe(self):
        """One line per tool, for the model's system prompt."""
        return "\n".join(
            f"- {tool.name}: {tool.description}"
            for tool in self._tools.values()
        )

    def call(self, name, args=None):
        """Run a tool by name; an unknown tool or a failed lookup is a
        failed result with a speakable reason, never an exception."""
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(False, f"I don't have a tool called {name}.")
        try:
            return tool.run(dict(args or {}))
        except Exception:
            return ToolResult(False, "Sorry, that lookup failed.")

    def match(self, text):
        """The tool call a transcript asks for, or None.

        The first pattern that matches wins, so "what time is it"
        reaches the clock even though the weather patterns are broader.
        Only tools actually in the registry can match — a registry
        without the time tool never claims to answer the time.
        """
        for pattern, name in _TOOL_PATTERNS:
            if name not in self._tools:
                continue
            found = pattern.search(text)
            if found is None:
                continue
            args = {k: v for k, v in found.groupdict().items() if v}
            return ToolCall(name=name, args=args)
        return None


def default_tool_registry(provider=None):
    """A registry with the built-in tools: time and weather."""
    return ToolRegistry([create_time_tool(),
                         create_weather_tool(provider)])
