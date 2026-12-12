from __future__ import annotations

import json
import time

import pytest

from conftest import HERMES_SRC, plugin

store_mod = plugin("store")
extract = plugin("extract")
HOUSEHOLD = store_mod.HOUSEHOLD


def test_people_resolution(mem):
    people = mem.people
    assert people.resolve("111", "telegram", "voice").id == "jesse"          # linked account
    assert people.resolve("dean", "supernova_satellite", "voice").id == "dean"  # recognised voice
    assert people.resolve("kitchen-speaker", "supernova_satellite", "voice") is None  # unknown voice, shared profile
    assert people.resolve(None, "cli", "default").id == "jesse"              # profile owner
    assert people.resolve("999", "telegram", "supernova---dean").id == "dean"
    # A profile has one owner: giving it to someone else takes it from the first.
    people.upsert("Dean", profiles=("default",))
    assert people.owner_of("default").id == "dean"
    assert "default" not in people.get("jesse").profiles


def test_privacy_in_recall_and_tools(mem):
    jesse, dean = mem.people.get("jesse"), mem.people.get("dean")
    mem.remember("Jesse is allergic to cats", None, jesse)
    mem.remember("Dean is allergic to peanuts", None, dean)
    mem.remember("The household cat is called Biscuit", "household", jesse)

    texts = lambda hits: {h.text for h in hits}
    assert texts(mem.recall("am I allergic to anything", jesse)) >= {"Jesse is allergic to cats"}
    assert "Dean is allergic to peanuts" not in texts(mem.recall("allergic peanuts", jesse))
    assert texts(mem.recall("allergic cats peanuts cat", None)) <= {"The household cat is called Biscuit"}

    deans = mem.search("allergic peanuts", dean)[0]
    assert mem.forget(deans.id, jesse).get("error")       # Jesse can't delete Dean's facts
    assert mem.forget(deans.id, dean) == {"forgotten": "Dean is allergic to peanuts"}
    assert mem.remember("I like tea", "me", None).get("error")  # unidentified: household only


def test_restated_fact_updates_instead_of_duplicating(mem):
    jesse = mem.people.get("jesse")
    first = mem.remember("Jesse drinks oat milk flat whites", None, jesse)
    second = mem.remember("Jesse drinks oat milk flat whites!", None, jesse)
    assert second["replaced_similar"] and second["id"] == first["id"]
    assert len(mem.store.facts("jesse")) == 1


def test_learning_applies_only_what_it_was_allowed(mem):
    jesse = mem.people.get("jesse")
    old = mem.remember("Jesse's favourite band is Low", None, jesse)
    mem.remember("Dean's favourite colour is green", None, mem.people.get("dean"))
    mem.store.queue_turn("voice", "s1", "jesse", "Jesse", "[Identified by voice: Jesse] my favourite band is now Stereolab, "
                         "and we got a dog called Pickle", "Nice!")
    mem.store.queue_turn("voice", "s1", None, None, "who is that?", "I'm not sure.")
    seen = {}

    def llm(messages):
        seen["prompt"] = messages[1]["content"]
        return "<think>hmm</think>```json\n" + json.dumps({
            "add": [{"about": "household", "fact": "The household has a dog called Pickle."},
                    {"about": "dean", "fact": "Dean was not here."},          # not a participant: dropped
                    {"about": "jesse", "fact": ""}],                          # empty: dropped
            "update": [{"id": old["id"], "fact": "Jesse's favourite band is Stereolab."},
                       {"id": 999, "fact": "never shown"}],                   # not shown: dropped
            "delete": [999]}) + "\n```"

    changes = mem.learn("voice", "s1", llm)
    assert changes.add == [("household", "The household has a dog called Pickle.")]
    assert changes.update == [(old["id"], "Jesse's favourite band is Stereolab.")]
    assert changes.delete == []
    assert "Jesse: my favourite band" in seen["prompt"] and "Unidentified person: who is that?" in seen["prompt"]
    assert "Identified by voice" not in seen["prompt"] and "Dean's favourite colour" not in seen["prompt"]
    assert mem.store.get_fact(old["id"]).text == "Jesse's favourite band is Stereolab."
    assert mem.store.queued() == 0
    assert mem.learn("voice", "s1", llm) is None


def test_learning_failure_requeues_then_gives_up(mem):
    mem.store.queue_turn("voice", "s2", "jesse", "Jesse", "remember my bike is blue", "OK")

    def broken(messages):
        raise RuntimeError("model down")

    for attempt in range(3):
        with pytest.raises(RuntimeError):
            mem.learn("voice", "s2", broken)
    assert mem.store.queued() == 0  # dropped after three attempts


def test_unidentified_conversation_learns_nothing(mem):
    mem.store.queue_turn("voice", "s3", None, None, "my name is Bob and I love trains", "Hi Bob")
    called = []
    changes = mem.learn("voice", "s3", lambda m: called.append(1) or "{}")
    assert changes.empty and not called


def test_sessions_ready_waits_for_quiet(mem):
    mem.store.queue_turn("voice", "s4", "jesse", "Jesse", "hello there friend", "hi")
    assert mem.store.sessions_ready("voice", quiet_s=60, max_turns=20) == []
    assert mem.store.sessions_ready("voice", quiet_s=0, max_turns=20) == ["s4"]
    assert mem.store.sessions_ready("default", quiet_s=0, max_turns=20) == []
    for i in range(19):
        mem.store.queue_turn("voice", "s4", "jesse", "Jesse", f"turn {i}", "ok")
    assert mem.store.sessions_ready("voice", quiet_s=60, max_turns=20) == ["s4"]


def test_rename_person_moves_vectors(mem):
    jesse = mem.people.get("jesse")
    mem.remember("Jesse plays the theremin", None, jesse)
    assert mem.store.rename_person("jesse", "jess") == 1
    vector = mem.embedder.embed_one("theremin")
    assert mem.store.search(vector, "jess", 3)[0].text == "Jesse plays the theremin"
    assert mem.store.search(vector, "jesse", 3) == []


def test_old_supernova_import(tmp_path, mem):
    import sqlite3

    db = sqlite3.connect(tmp_path / "chroma.sqlite3")
    db.execute("CREATE TABLE embedding_metadata (id INTEGER, key TEXT, string_value TEXT)")
    db.executemany("INSERT INTO embedding_metadata VALUES (?,?,?)", [
        (1, "chroma:document", "Jesse likes the gym"), (1, "user_id", "jesse"),
        (2, "chroma:document", "We drive a white Nissan Cube"), (2, "user_id", "global"),
        (3, "chroma:document", "Chudney likes walks"), (3, "user_id", "chudney"),
        (4, "chroma:document", "None"), (4, "user_id", "jesse")])
    db.commit()
    db.close()
    cli = plugin("cli")

    class Args:
        path = str(tmp_path)
        dry_run = False

    assert cli.cmd_import_supernova(mem, "voice", Args) == 0
    assert {(f.person, f.text) for f in mem.store.facts()} == {
        ("jesse", "Jesse likes the gym"), ("household", "We drive a white Nissan Cube"),
        ("chudney", "Chudney likes walks")}
    assert mem.people.get("chudney").name == "Chudney"


@pytest.mark.skipif(not (plugin("embedder").model_dir() / "model.onnx").is_file()
                    and not plugin("embedder").CHROMA_ARCHIVE.is_file(), reason="embedding model not available")
def test_real_model_recalls_by_meaning(tmp_path):
    memory = plugin("memory")
    m = memory.HouseholdMemory(tmp_path / "sm")
    try:
        m.people.upsert("Jesse")
        jesse = m.people.get("jesse")
        for text in ["Jesse and Dean drive a white 2011 Nissan Cube.", "Jesse weight trains at the gym twice a week.",
                     "Jesse is allergic to cats.", "Dean works at the Arts Centre."]:
            m.remember(text, "household" if "Dean" in text else None, jesse)
        top = lambda q: m.recall(q, jesse)[0].text
        assert "Nissan" in top("what car do we have again?")
        assert "gym" in top("when should I exercise this week?")
        t = time.perf_counter()
        m.recall("is there anything I can't eat or be near?", jesse)
        assert time.perf_counter() - t < 0.5
    finally:
        m.close()


hermes = pytest.mark.skipif(not (HERMES_SRC / "agent" / "memory_provider.py").is_file(), reason="needs Hermes source")


@hermes
def test_provider_turn_flow(tmp_path, monkeypatch):
    import sys

    sys.path.insert(0, str(HERMES_SRC))
    from conftest import FakeEmbedder

    provider_mod = plugin("provider")
    memory = plugin("memory")
    monkeypatch.setattr(memory, "shared_embedder", lambda: FakeEmbedder())
    monkeypatch.setattr(provider_mod, "_ask_model", lambda messages: json.dumps(
        {"add": [{"about": "jesse", "fact": "Jesse is learning the cello."}]}))

    root = tmp_path / "hermes"
    voice_home = root / "profiles" / "voice"
    voice_home.mkdir(parents=True)
    (root / "config.yaml").write_text("{}")
    m = memory.HouseholdMemory(memory.data_dir(root), embedder=FakeEmbedder())
    m.people.upsert("Jesse", profiles=("default",))
    m.remember("Jesse's cello lessons are on Tuesdays", None, m.people.get("jesse"))
    m.close()

    p = provider_mod.SupernovaMemoryProvider()
    p.initialize("sess-1", hermes_home=str(voice_home), platform="supernova_satellite", agent_context="primary")
    p._memory.settings.quiet_s = 0.2
    assert p._profile == "voice" and p._person is None  # the speakers' profile has no owner
    if p._worker:
        p._worker.join(5)

    # An unrecognised voice: household only, so Jesse's lesson day stays private.
    p.on_turn_start(1, "when are my cello lessons", author_id="kitchen", author_is_bot=False)
    assert "Tuesdays" not in p.prefetch("when are my cello lessons")

    # Jesse recognised: their facts come back, and the speaker tag means no extra "talking with" line.
    # The speakers can't pass the person to Hermes, so the author is the speaker's own id and the
    # person comes from the tag. A tag typed on another platform is ignored (see below).
    p.on_turn_start(2, "[Identified by voice: Jesse] when are my cello lessons", author_id="supernova-voice")
    recalled = p.prefetch("[Identified by voice: Jesse] when are my cello lessons")
    assert "Tuesdays" in recalled and "You are talking with" not in recalled
    assert p.recall_status().count >= 1

    out = json.loads(p.handle_tool_call("remember", {"fact": "Jesse prefers mornings"}))
    assert out["about"] == "Jesse"

    p.sync_turn("[Identified by voice: Jesse] I started learning the cello", "Lovely!", session_id="sess-1",
                turn_author={"id": "supernova-voice", "name": "Kitchen", "is_bot": False})
    deadline = time.time() + 10
    while time.time() < deadline and not any("learning the cello" in f.text for f in p._memory.store.facts("jesse")):
        time.sleep(0.1)
    assert any("learning the cello" in f.text for f in p._memory.store.facts("jesse"))
    p.shutdown()

    # A personal profile: the owner is known without any author id (web UI, command line).
    d = provider_mod.SupernovaMemoryProvider()
    d.initialize("sess-2", hermes_home=str(root), platform="cli", agent_context="primary")
    d.on_turn_start(1, "cello?", author_id=None)
    assert d._person.id == "jesse"
    assert d.prefetch("when are my cello lessons").startswith("You are talking with Jesse.")
    d._memory.people.upsert("Dean")
    d.on_turn_start(2, "[Speaker: Dean] cello?", author_id=None)
    assert d._person.id == "jesse"  # typed tags aren't trusted outside the speakers
    d.shutdown()


def test_setup_sends_instructions_to_soul(tmp_path, mem, monkeypatch):
    wizard = plugin("setup_wizard")
    home = tmp_path / "profiles" / "voice"
    (home / "memories").mkdir(parents=True)
    (home / "SOUL.md").write_text("Your name is Supernova.\n")
    (home / "memories" / "USER.md").write_text("Keep replies short.\n§\nJesse likes tea.\n§\nWe have solar panels.\n")
    answers = iter(["o", "1", "h"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    wizard.sort_builtin(mem, str(home), "voice")
    assert (home / "SOUL.md").read_text() == "Your name is Supernova.\n\nKeep replies short.\n"
    assert {(f.person, f.text) for f in mem.store.facts()} == {("jesse", "Jesse likes tea."),
                                                               ("household", "We have solar panels.")}
