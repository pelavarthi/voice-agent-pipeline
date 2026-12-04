"""Memory: per-call notes and facts the agent remembers about the user.

A Memory holds the facts the user has told the agent — their name, where
they live, what they like — learned from plain sentences like "my name is
Pranav" or "remember that my birthday is June 5". The Conversation
learns facts from each turn and hands what it knows back to the model
as a short block on the system prompt, so the agent can use them in
later turns without them taking up history. Facts live in memory, not
in the chat log: resetting the conversation keeps them, and save() /
load() writes them to a JSON file so they survive between calls.

Extraction is deliberately simple pattern matching, not an LLM call:
the rules are small, predictable, and testable. A value runs to the
end of the sentence it was stated in.
"""

import json
import re
from dataclasses import asdict, dataclass

MAX_VALUE_LEN = 60

# Keys that collect a list of values instead of overwriting: "i like
# pizza" then "i like pasta" remembers both.
APPEND_KEYS = ("likes", "dislikes")

_SIMPLE_PATTERNS = [
    (re.compile(r"\bmy name is (.+)", re.IGNORECASE), "name"),
    (re.compile(r"\bcall me (.+)", re.IGNORECASE), "name"),
    (re.compile(r"\bi live in (.+)", re.IGNORECASE), "home"),
    (re.compile(r"\bi['\u2019]?m from (.+)", re.IGNORECASE), "from"),
    (re.compile(r"\bi work as (?:an? )?(.+)", re.IGNORECASE), "job"),
    (re.compile(r"\bmy job is (?:an? )?(.+)", re.IGNORECASE), "job"),
    (re.compile(r"\bi prefer (.+)", re.IGNORECASE), "prefers"),
    (re.compile(r"\bi don['\u2019]?t like (.+)", re.IGNORECASE), "dislikes"),
    (re.compile(r"\bi dislike (.+)", re.IGNORECASE), "dislikes"),
    (re.compile(r"\bi like (.+)", re.IGNORECASE), "likes"),
]

_FAVORITE = re.compile(r"\bmy favou?rite (\w+) is (.+)", re.IGNORECASE)
_REMEMBER_CALLED = re.compile(
    r"\bremember that (.+?) is called (.+)", re.IGNORECASE
)
_REMEMBER_IS = re.compile(r"\bremember that (.+?) is (.+)", re.IGNORECASE)


def _clean(value):
    """Trim a raw extracted value: whitespace, trailing punctuation."""
    return value.strip().strip(".!?").strip()


def _normalize_key(raw):
    """Turn a phrase like 'my dog' into a fact key like 'dog'."""
    key = raw.strip().lower()
    for prefix in ("my ", "the "):
        if key.startswith(prefix):
            key = key[len(prefix):]
            break
    return re.sub(r"\s+", "_", key)


@dataclass
class Fact:
    """One remembered fact: a key, its value, and where it came from."""

    key: str
    value: str
    learned_from: str = ""

    def __str__(self):
        return f"{self.key}: {self.value}"


class Memory:
    """Facts the agent remembers about the user, plus notes from the call.

    Notes are a short running record: every fact learned adds one line,
    and the caller can add its own with note(). summary() renders the
    whole thing as the call notes to show when the call ends.
    """

    def __init__(self, facts=None, notes=None):
        self._facts = {}
        for fact in facts or []:
            self._facts[fact.key] = fact
        self.notes = list(notes or [])

    def __len__(self):
        return len(self._facts)

    def __contains__(self, key):
        return key in self._facts

    def get(self, key, default=None):
        fact = self._facts.get(key)
        return fact.value if fact else default

    def remember(self, key, value, source=""):
        """Store a fact; returns True when it is new or changed.

        Append keys collect values ("pizza, pasta") instead of
        replacing them; every other key overwrites what was there.
        """
        value = _clean(value)
        if not value or len(value) > MAX_VALUE_LEN:
            return False
        old = self._facts.get(key)
        if key in APPEND_KEYS and old and value not in old.value.split(", "):
            value = f"{old.value}, {value}"
        if old and old.value == value:
            return False
        self._facts[key] = Fact(key=key, value=value, learned_from=source)
        self.notes.append(f"Learned: {key} is {value}")
        return True

    def learn(self, text):
        """Pull facts out of one user turn; returns what was learned."""
        learned = []
        for pattern, key in _SIMPLE_PATTERNS:
            match = pattern.search(text)
            if match and self.remember(key, match.group(1), source=text):
                learned.append(self._facts[key])
        match = _FAVORITE.search(text)
        if match:
            key = f"favorite_{match.group(1).lower()}"
            if self.remember(key, match.group(2), source=text):
                learned.append(self._facts[key])
        match = _REMEMBER_CALLED.search(text) or _REMEMBER_IS.search(text)
        if match:
            key = _normalize_key(match.group(1))
            if self.remember(key, match.group(2), source=text):
                learned.append(self._facts[key])
        return learned

    def forget(self, key):
        """Drop a fact; returns True when there was one to drop."""
        if key not in self._facts:
            return False
        del self._facts[key]
        self.notes.append(f"Forgot: {key}")
        return True

    def recall(self, text=None):
        """Facts relevant to some text, or all of them when text is None.

        A fact is relevant when a word from its key or value shows up
        in the text. The user's name is always relevant — it is the
        fact the agent reaches for most.
        """
        facts = list(self._facts.values())
        if text is None:
            return facts
        words = set(re.findall(r"[a-z0-9]+", text.lower()))
        relevant = []
        for fact in facts:
            fact_words = set(
                re.findall(r"[a-z0-9]+", f"{fact.key} {fact.value}".lower())
            )
            if fact.key == "name" or fact_words & words:
                relevant.append(fact)
        return relevant

    def context_block(self, text=None):
        """Facts as a short block to append to the system prompt."""
        facts = self.recall(text)
        if not facts:
            return ""
        lines = "\n".join(f"- {fact}" for fact in facts)
        return f"What I remember about you:\n{lines}"

    def note(self, text):
        """Add a free-form line to the call notes."""
        self.notes.append(text)

    def summary(self):
        """The call notes: remembered facts, then what was learned."""
        if not self._facts and not self.notes:
            return ""
        lines = ["Call notes:"]
        if self._facts:
            lines.append("Remembered:")
            lines.extend(f"  - {fact}" for fact in self._facts.values())
        if self.notes:
            lines.append("Learned this call:")
            lines.extend(f"  - {note}" for note in self.notes)
        return "\n".join(lines)

    def to_dict(self):
        return {
            "facts": [asdict(fact) for fact in self._facts.values()],
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data):
        facts = [Fact(**item) for item in data.get("facts", [])]
        return cls(facts=facts, notes=data.get("notes", []))

    def save(self, path):
        """Write facts and notes to a JSON file."""
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2)

    @classmethod
    def load(cls, path):
        """Read a saved memory; an empty one when the file is missing."""
        try:
            with open(path, encoding="utf-8") as handle:
                return cls.from_dict(json.load(handle))
        except FileNotFoundError:
            return cls()
