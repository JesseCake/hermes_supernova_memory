"""Household hints: one-line notes on how to handle a kind of question, recalled when one comes up."""

from __future__ import annotations

import json

import pytest

from conftest import plugin

store_mod = plugin("store")
extract = plugin("extract")
HINTS, HOUSEHOLD = store_mod.HINTS, store_mod.HOUSEHOLD

TRAIN_HINT = ("Questions about trains, like when is the next train, can I make the 8:30, or I need to be in the "
              "city by nine: use the train_departures tool straight away.")
TIME_HINT = ("Questions like what time is it, what's the date or what day is it: check the live clock by "
             "running date in the terminal.")


def test_hints_are_shared_and_recalled_separately(mem):
    jesse = mem.people.get("jesse")
    saved = mem.remember(TRAIN_HINT, "hint", jesse)
    assert saved["about"] == HINTS and mem.store.get_fact(saved["id"]).person == HINTS
    mem.remember("Jesse catches the train from Anstey station", None, jesse)

    for person in (jesse, mem.people.get("dean"), None):  # everyone gets hints, even an unknown voice
        assert TRAIN_HINT in {h.text for h in mem.recall("when is the next train to the city", person)}

    block = mem.format_recall(mem.recall("when is the next train from Anstey", jesse))
    facts, hints = block.split("How to handle this")
    assert "Anstey station" in facts and TRAIN_HINT not in facts
    assert TRAIN_HINT in hints


def test_hint_needs_a_clearer_match_than_a_fact(mem):
    mem.settings.min_score, mem.settings.hint_min_score = 0.0, 0.99
    mem.remember(TRAIN_HINT, "hint", None)
    mem.remember("The household takes the train on Saturdays", "household", None)
    texts = {h.text for h in mem.recall("train", None)}
    assert TRAIN_HINT not in texts and "The household takes the train on Saturdays" in texts


def test_anyone_can_find_and_forget_a_hint(mem):
    saved = mem.remember(TRAIN_HINT, "hints", None)
    found = mem.search("train", mem.people.get("dean"))
    assert found and found[0].id == saved["id"]
    assert mem.describe(found[0])["about"] == HINTS
    assert mem.forget(saved["id"], mem.people.get("dean")) == {"forgotten": TRAIN_HINT}


def test_hints_is_not_a_person():
    people = plugin("people")
    with pytest.raises(ValueError):
        people.person_id_for("Hints")


def test_learner_may_save_hints(mem):
    old = mem.remember("Questions about trains: check the timetable website.", "hint", None)
    mem.store.queue_turn("voice", "s1", "jesse", "Jesse",
                         "[Identified by voice: Jesse] remember that when I ask about trains you use the train tool",
                         "Will do.")
    seen = {}

    def llm(messages):
        seen["system"], seen["prompt"] = messages[0]["content"], messages[1]["content"]
        return json.dumps({"update": [{"id": old["id"], "fact": TRAIN_HINT}],
                           "add": [{"about": "hints", "fact": TIME_HINT}]})

    changes = mem.learn("voice", "s1", llm)
    assert changes.update == [(old["id"], TRAIN_HINT)] and changes.add == [(HINTS, TIME_HINT)]
    assert "- hints:" in seen["prompt"] and "check the timetable website" in seen["prompt"]  # shown to compare
    assert "Only save a hint someone" in seen["system"]
    assert {h.text for h in mem.store.facts(HINTS)} == {TRAIN_HINT, TIME_HINT}


def test_both_tag_forms_identify_the_speaker():
    assert extract.speaker_name("[Identified by voice: Jesse] hi") == "Jesse"
    assert extract.speaker_name("[Speaker: Dean] hi") == "Dean"
    assert extract.clean_user_text("[Identified by voice: Jesse] when is the next train") == "when is the next train"


def test_time_tag_is_not_part_of_what_was_said():
    stamp = "[Current Time: 12:38 pm (twelve thirty-eight pm). Current Date: Sunday 13 December 2026] "
    assert extract.speaker_name("[Identified by voice: Jesse] " + stamp + "when is the next train") == "Jesse"
    assert extract.clean_user_text("[Identified by voice: Jesse] " + stamp + "when is the next train") == "when is the next train"
    assert extract.clean_user_text(stamp + "thanks") == "thanks"
    first = "[Identified by voice: Jesse] [Via the Kitchen speaker] " + stamp + "lights off"
    assert extract.clean_user_text(first) == "[Via the Kitchen speaker] lights off"
    assert extract.clean_user_text("the current time: it's late [really]") == "the current time: it's late [really]"
    # The older stamp, still in conversations from before.
    tagged = "[Identified by voice: Jesse] [Sunday 13 December 2026, 12:38 pm AEDT] when is the next train"
    assert extract.speaker_name(tagged) == "Jesse"
    assert extract.clean_user_text(tagged) == "when is the next train"
    assert extract.clean_user_text("[Monday 1 June 2026, 9:07 am AEST] thanks") == "thanks"
    assert extract.clean_user_text("[Monday 1 June 2026, 9:07 am] thanks") == "thanks"


def test_cli_hints(mem, monkeypatch, capsys):
    cli = plugin("cli")
    args = lambda **kw: type("A", (), {"hints_action": None, **kw})()
    assert cli.cmd_hints(mem, "voice", args(hints_action="add", text=TRAIN_HINT)) == 0
    cli.cmd_hints(mem, "voice", args(hints_action="list"))
    hid = mem.store.facts(HINTS)[0].id
    cli.cmd_hints(mem, "voice", args(hints_action="test", question="when is the next train"))
    out = capsys.readouterr().out
    assert TRAIN_HINT in out and "recalled" in out
    assert cli.cmd_hints(mem, "voice", args(hints_action="remove", id=hid)) == 0
    fact = mem.remember("Jesse likes tea", "jesse", None)
    assert cli.cmd_hints(mem, "voice", args(hints_action="remove", id=fact["id"])) == 1  # only hints


def test_real_model_recalls_the_right_hint(tmp_path):
    memory = plugin("memory")
    m = memory.HouseholdMemory(tmp_path / "sm")
    try:
        m.remember(TRAIN_HINT, "hint", None)
        m.remember(TIME_HINT, "hint", None)
        m.remember("Shopping list questions, like what's on the shopping list or add milk: use the lists tools.",
                   "hint", None)
        hinted = lambda q: {h.text for h in m.recall(q, None) if h.person == HINTS}
        for q in ["When is the next train?", "Can I make the 8:30?", "I need to be in the city by nine",
                  "Are the trains running today?"]:
            assert TRAIN_HINT in hinted(q), q
            assert TIME_HINT not in hinted(q), q      # the mix-up that sent "when is the next train" to `date`
        for q in ["What's the date today?", "What day is it?"]:
            assert hinted(q) == {TIME_HINT}, q
        for q in ["Turn the outside lights on", "What's the weather like?", "How long until Christmas?"]:
            assert not hinted(q), q
    finally:
        m.close()
