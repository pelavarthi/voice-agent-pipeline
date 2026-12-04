from voice.agent import VoiceAgent
from voice.llm import ChatMessage, Conversation, LanguageModel
from voice.memory import Fact, Memory


class RecordingModel(LanguageModel):
    """A model that records what it was asked and replies 'noted'."""

    def __init__(self):
        self.seen = []

    def reply(self, messages):
        self.seen.append(list(messages))
        return "noted"

    def stream_reply(self, messages):
        yield self.reply(messages) + " "


def test_learns_name_from_a_sentence():
    memory = Memory()
    learned = memory.learn("my name is Pranav")
    assert len(learned) == 1
    assert memory.get("name") == "Pranav"


def test_learns_home_job_and_from():
    memory = Memory()
    memory.learn("I live in Charlottesville")
    memory.learn("I'm from Reston")
    memory.learn("I work as a student")
    assert memory.get("home") == "Charlottesville"
    assert memory.get("from") == "Reston"
    assert memory.get("job") == "student"


def test_learns_favorite_thing():
    memory = Memory()
    memory.learn("my favorite color is blue")
    assert memory.get("favorite_color") == "blue"


def test_remember_that_stores_an_explicit_fact():
    memory = Memory()
    memory.learn("remember that my birthday is June 5")
    assert memory.get("birthday") == "June 5"


def test_remember_that_called_stores_a_named_thing():
    memory = Memory()
    memory.learn("remember that my dog is called Biscuit")
    assert memory.get("dog") == "Biscuit"


def test_likes_collect_instead_of_overwriting():
    memory = Memory()
    memory.learn("I like pizza")
    memory.learn("I like pasta")
    assert memory.get("likes") == "pizza, pasta"


def test_repeating_a_like_does_not_duplicate_it():
    memory = Memory()
    memory.learn("I like pizza")
    memory.learn("I like pizza")
    assert memory.get("likes") == "pizza"


def test_new_value_replaces_the_old_one():
    memory = Memory()
    memory.learn("my name is Pranav")
    memory.learn("call me Pran")
    assert memory.get("name") == "Pran"


def test_unlearning_a_fact_removes_it():
    memory = Memory()
    memory.learn("my name is Pranav")
    assert memory.forget("name") is True
    assert "name" not in memory
    assert memory.forget("name") is False


def test_plain_small_talk_learns_nothing():
    memory = Memory()
    assert memory.learn("hello, how are you today") == []
    assert len(memory) == 0


def test_trailing_punctuation_is_stripped():
    memory = Memory()
    memory.learn("my name is Pranav.")
    assert memory.get("name") == "Pranav"


def test_context_block_is_empty_with_no_facts():
    assert Memory().context_block() == ""


def test_context_block_lists_each_fact():
    memory = Memory()
    memory.learn("my name is Pranav")
    memory.learn("I live in Charlottesville")
    block = memory.context_block()
    assert "What I remember about you:" in block
    assert "- name: Pranav" in block
    assert "- home: Charlottesville" in block


def test_recall_matches_on_words_in_the_text():
    memory = Memory()
    memory.learn("my favorite color is blue")
    memory.learn("I live in Charlottesville")
    found = memory.recall("what is my favorite color")
    assert [fact.key for fact in found] == ["favorite_color"]


def test_recall_always_includes_the_name():
    memory = Memory()
    memory.learn("my name is Pranav")
    memory.learn("I live in Charlottesville")
    found = memory.recall("how is the weather")
    assert [fact.key for fact in found] == ["name"]


def test_notes_record_each_fact_learned():
    memory = Memory()
    memory.learn("my name is Pranav")
    assert memory.notes == ["Learned: name is Pranav"]


def test_summary_is_empty_with_nothing_remembered():
    assert Memory().summary() == ""


def test_summary_lists_facts_and_notes():
    memory = Memory()
    memory.learn("my name is Pranav")
    summary = memory.summary()
    assert "Call notes:" in summary
    assert "- name: Pranav" in summary
    assert "Learned: name is Pranav" in summary


def test_save_and_load_round_trips_facts_and_notes(tmp_path):
    memory = Memory()
    memory.learn("my name is Pranav")
    memory.learn("I like pizza")
    path = tmp_path / "memory.json"
    memory.save(path)
    loaded = Memory.load(path)
    assert loaded.get("name") == "Pranav"
    assert loaded.get("likes") == "pizza"
    assert loaded.notes == memory.notes


def test_load_missing_file_returns_empty_memory(tmp_path):
    assert len(Memory.load(tmp_path / "nope.json")) == 0


def test_fact_round_trips_through_dict():
    memory = Memory(facts=[Fact("name", "Pranav", "my name is Pranav")])
    loaded = Memory.from_dict(memory.to_dict())
    assert loaded.get("name") == "Pranav"


def test_conversation_learns_facts_from_turns():
    convo = Conversation()
    convo.turn("my name is Pranav")
    assert convo.memory.get("name") == "Pranav"


def test_conversation_hands_facts_to_the_model():
    model = RecordingModel()
    convo = Conversation(model=model)
    convo.turn("my name is Pranav")
    convo.turn("what is my name")
    system = model.seen[-1][0]
    assert system.role == "system"
    assert "name: Pranav" in system.content


def test_history_stays_clean_of_the_memory_block():
    model = RecordingModel()
    convo = Conversation(model=model)
    convo.turn("my name is Pranav")
    assert "name: Pranav" not in convo.messages[0].content


def test_memory_survives_a_conversation_reset():
    convo = Conversation()
    convo.turn("my name is Pranav")
    convo.reset()
    assert convo.memory.get("name") == "Pranav"
    assert convo.turn_count == 0


def test_stream_turn_learns_facts_too():
    convo = Conversation()
    list(convo.stream_turn("my name is Pranav"))
    assert convo.memory.get("name") == "Pranav"


def test_agent_learns_facts_across_turns():
    agent = VoiceAgent()
    agent.respond("my name is Pranav")
    agent.respond("hello")
    assert agent.memory.get("name") == "Pranav"
    assert agent.turn_count == 2


def test_agent_accepts_a_shared_memory():
    memory = Memory()
    memory.learn("my name is Pranav")
    agent = VoiceAgent(memory=memory)
    assert agent.memory.get("name") == "Pranav"


def test_text_loop_prints_call_notes_on_quit():
    lines = []
    inputs = iter(["my name is Pranav", "quit"])
    agent = VoiceAgent()
    agent.run_text_loop(
        input_fn=lambda prompt: next(inputs),
        output_fn=lines.append,
    )
    assert any("name: Pranav" in line for line in lines)
