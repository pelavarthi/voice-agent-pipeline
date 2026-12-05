"""The LLM turn loop: take a transcript, build a reply, hold state.

A LanguageModel turns a chat history into a reply. It works two ways:
one-shot, for a full reply at once, and streaming, for a reply that
arrives word by word so TTS can start speaking before the sentence is
done. The fake model answers from a few canned rules and echoes anything
else, so the whole loop is testable with no API key. A real model plugs
in behind the same interface on Day 10.

Conversation is the state: it keeps the message history, adds each
user transcript and each reply to it, and trims old turns so the
history never grows without bound. It also learns facts about the
user into a Memory (Day 11) and hands them back to the model, so the
agent remembers across turns.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

from voice.memory import Memory
from voice.tools import ToolCall, default_tool_registry

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful voice assistant. Keep replies short, one or two "
    "sentences, because they will be spoken out loud."
)
DEFAULT_MAX_TURNS = 10


@dataclass
class ChatMessage:
    """One message in the conversation: system, user, or assistant."""

    role: str
    content: str


@dataclass
class Turn:
    """One round trip: what the user said and what the agent replied."""

    user_text: str
    reply_text: str


class LanguageModel(ABC):
    """Turns a chat history into a reply, one-shot or streaming."""

    @abstractmethod
    def reply(self, messages):
        """Reply to the history; returns the assistant's text."""

    @abstractmethod
    def stream_reply(self, messages):
        """Reply word by word; yields text chunks, last one ends the reply."""


class FakeLanguageModel(LanguageModel):
    """A model that answers from a few canned rules and echoes the rest.

    Greetings, thanks, and a couple of stock questions get a fixed
    answer; anything else is echoed back, which keeps the turn loop
    honest — the reply always comes from the transcript, never from
    nowhere. Empty transcripts get no reply at all.
    """

    def __init__(self, canned=None):
        self.canned = canned or {
            "hello": "Hello! How can I help you today?",
            "hi": "Hi there! What can I do for you?",
            "how are you": "I'm doing well, thanks for asking!",
            "thank you": "You're welcome!",
            "thanks": "You're welcome!",
            "tell me a joke": (
                "Why did the programmer quit their job? "
                "Because they didn't get arrays."
            ),
        }

    def _last_user_text(self, messages):
        for message in reversed(messages):
            if message.role == "user":
                return message.content.strip()
        raise ValueError("no user message in history")

    def reply(self, messages):
        # A tool result is already a speakable sentence: the model's job
        # is to say it, not to rephrase it. A real model would word the
        # result in its own voice; the fake one reads it out as-is.
        if messages and messages[-1].role == "tool":
            return messages[-1].content
        text = self._last_user_text(messages)
        if not text:
            return ""
        return self.canned.get(text.lower(), f"You said: {text}")

    def stream_reply(self, messages):
        for word in self.reply(messages).split(" "):
            yield word + " "


def create_language_model(kind="fake", **kwargs):
    """Build a language model by name; Day 10 adds real ones behind keys."""
    if kind == "fake":
        return FakeLanguageModel(**kwargs)
    raise ValueError(f"unknown language model: {kind}")


class Conversation:
    """Holds the chat history and runs one turn at a time.

    Each turn appends the user's transcript and the model's reply to
    the history. Old turns are trimmed once the history passes
    max_turns, but the system prompt is always kept first. The
    conversation also learns facts about the user into its memory and
    hands what it knows back to the model on the system prompt, so a
    fact from an earlier turn is still there in a later one. When a
    transcript asks for a lookup — the time, the weather — the matching
    tool runs first and its result goes into the history as a tool
    message, so the reply speaks what the tool found. Resetting the
    conversation clears the history, not the memory.
    """

    def __init__(self, model=None, system_prompt=DEFAULT_SYSTEM_PROMPT,
                 max_turns=DEFAULT_MAX_TURNS, memory=None, tools=None):
        if max_turns < 1:
            raise ValueError("max_turns must be at least 1")
        self.model = model or FakeLanguageModel()
        self.max_turns = max_turns
        self.memory = memory or Memory()
        self.tools = tools if tools is not None else default_tool_registry()
        # The tool the last turn used, if any; reset each turn.
        self.last_tool_call = None
        self._messages = [ChatMessage("system", system_prompt)]
        self.turns = []

    @property
    def messages(self):
        return list(self._messages)

    @property
    def turn_count(self):
        return len(self.turns)

    def _trim(self):
        keep = self.max_turns * 2
        if len(self._messages) > keep + 1:
            self._messages = [self._messages[0]] + self._messages[-keep:]

    def _messages_for_model(self):
        """History as the model sees it: facts appended to the system prompt.

        The stored history stays clean — the memory block is built fresh
        each turn, so a forgotten fact disappears from the next reply
        instead of lingering in the log. The tools the agent can use are
        listed the same way, so a real model knows what it may call.
        """
        parts = [self._messages[0].content]
        block = self.memory.context_block()
        if block:
            parts.append(block)
        if self.tools is not None:
            listed = self.tools.describe()
            if listed:
                parts.append(f"You can look things up with these tools:\n{listed}")
        system = ChatMessage("system", "\n\n".join(parts))
        return [system] + self._messages[1:]

    def _tool_call_for(self, text):
        """The tool call this transcript asks for, or None.

        A weather question with no city uses the user's home from
        memory when one is known, so "what's the weather" just works
        after "I live in Charlottesville".
        """
        if self.tools is None:
            return None
        call = self.tools.match(text)
        if call is None:
            return None
        if call.name == "weather" and "city" not in call.args:
            home = self.memory.get("home")
            if home:
                return ToolCall("weather", {"city": home})
        return call

    def _run_matching_tool(self, text):
        """Run the tool this transcript asks for, if any.

        The tool's result goes into the history as a tool message, for
        the model to speak. Returns the call, or None when no tool
        matched.
        """
        call = self._tool_call_for(text)
        if call is None:
            return None
        result = self.tools.call(call.name, call.args)
        self._messages.append(ChatMessage("tool", result.text))
        return call

    def turn(self, transcript):
        """One turn: transcript in, reply out. Empty input is skipped."""
        text = transcript.strip()
        self.last_tool_call = None
        if not text:
            return ""
        self.memory.learn(text)
        self._messages.append(ChatMessage("user", text))
        self.last_tool_call = self._run_matching_tool(text)
        reply = self.model.reply(self._messages_for_model())
        self._messages.append(ChatMessage("assistant", reply))
        self.turns.append(Turn(user_text=text, reply_text=reply))
        self._trim()
        return reply

    def stream_turn(self, transcript):
        """One turn with the reply streamed word by word.

        Yields each chunk as it arrives, then records the full reply
        in the history once the stream ends.
        """
        text = transcript.strip()
        self.last_tool_call = None
        if not text:
            return
        self.memory.learn(text)
        self._messages.append(ChatMessage("user", text))
        self.last_tool_call = self._run_matching_tool(text)
        reply = ""
        for chunk in self.model.stream_reply(self._messages_for_model()):
            reply += chunk
            yield chunk
        reply = reply.strip()
        self._messages.append(ChatMessage("assistant", reply))
        self.turns.append(Turn(user_text=text, reply_text=reply))
        self._trim()

    def amend_last_reply(self, text):
        """Replace the last assistant message with what was actually said.

        Barge-in cuts a reply short: the history should hold the words
        the user heard, not the rest of the sentence that never played.
        A no-op when there is no assistant message to amend.
        """
        for message in reversed(self._messages):
            if message.role == "assistant":
                message.content = text
                break
        if self.turns:
            self.turns[-1].reply_text = text

    def reset(self):
        """Start a fresh conversation, keeping the system prompt.

        The memory is kept: facts learned in this call stay known.
        """
        system = self._messages[0]
        self._messages = [system]
        self.turns = []


def run_conversation(transcripts, model=None, **kwargs):
    """Run a list of transcripts through a fresh conversation.

    Returns the list of turns, so a demo or a test can drive several
    exchanges without managing the conversation object itself.
    """
    conversation = Conversation(model=model, **kwargs)
    for transcript in transcripts:
        conversation.turn(transcript)
    return list(conversation.turns)
