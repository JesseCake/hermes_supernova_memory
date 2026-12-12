# supernova-memory

Household long-term memory for [Hermes Agent](https://github.com/NousResearch/hermes-agent), in the
spirit of the original Supernova: before each reply the agent "just remembers" what's relevant to what
was said, the way people do, and it learns new facts from conversations by itself.

- **Per person, plus shared.** Each fact belongs to someone in the household or to the household
  itself. You get your own facts and the household's; nobody else's.
- **Recall by meaning.** The incoming message is embedded and the nearest facts (above a similarity
  cutoff) are added to it. "What car do we have?" finds "Jesse and Dean drive a white 2011 Nissan Cube".
- **Learns after conversations.** Once a conversation has been quiet for five minutes, the model reads
  it alongside the related stored facts and adds, updates or deletes facts. Small talk and one-off
  requests are ignored. Nothing is learned from a conversation where nobody was identified.
- **One people registry for everything.** The same person across the speakers (voice ID), Telegram,
  the web UI and their own Hermes profile.
- **Local and small.** One SQLite file with [sqlite-vec](https://github.com/asg017/sqlite-vec), and
  the all-MiniLM-L6-v2 embedding model (the one ChromaDB uses, so memories from the original
  Supernova import directly). Recall takes about 10 ms on a Jetson.

It replaces Hermes' built-in plain-text notes (MEMORY.md / USER.md), which setup offers to switch off.

## Install

In each Hermes profile that should use it (`hermes` for the default profile, `hermes -p voice` and so
on for others):

```bash
hermes plugins install JesseCake/hermes_supernova_memory
hermes memory setup            # choose supernova-memory; it walks you through the rest
hermes gateway restart
```

For development, link a checkout into each profile instead of installing:

```bash
git clone https://github.com/JesseCake/hermes_supernova_memory ~/hermes_supernova_memory
ln -s ~/hermes_supernova_memory ~/.hermes/plugins/supernova-memory                      # default profile
ln -s ~/hermes_supernova_memory ~/.hermes/profiles/voice/plugins/supernova-memory       # voice profile
hermes memory setup; hermes -p voice memory setup
hermes gateway restart
```

The link must be named `supernova-memory`: that name is the provider name. Nothing is installed by
hand. Hermes installs the Python dependencies from `pyproject.toml` into its own environment during
setup, and the embedding model (83 MB, checksum-verified) is downloaded into
`~/.cache/hermes-supernova-memory/` (or copied from ChromaDB's cache if it's already there).

`hermes memory setup` asks, for that profile:

1. **Whose agent is this?** Chats in a personal profile are its owner's unless someone else is
   identified. Leave it blank for a shared agent such as the speakers, where only recognised voices
   are personal and everyone else gets household memories only.
2. **Sort the built-in notes?** Each MEMORY.md / USER.md entry goes to a person (type a new name to
   add someone), the household, the profile's `SOUL.md` (for an instruction that should always apply),
   or nowhere.
3. **Turn the built-in notes off?** Memory then comes from one place. The files stay on disk.

It then sends learning to the llama-server slot the profile's other background tasks use (so it
doesn't evict the conversation's cache) and activates the provider.

## People

Everything is shared by every profile that uses the plugin, in `~/.hermes/supernova_memory/`:
`people.yaml` (who's who) and `memory.db` (facts, and conversations waiting to be learned from).

```yaml
people:
  jesse:
    name: Jesse
    profiles: [default]                 # this profile is Jesse's
    accounts: ["telegram:123456789"]    # Jesse's Telegram account
  dean:
    name: Dean
    profiles: [supernova---dean]
```

Who wrote a message is decided in this order:

1. an account listed for someone (`telegram:123456789`);
2. a recognised voice: the speakers put `[Speaker: Jesse]` in front of the message, and that name is
   looked up here (enrolling "Jesse" gives `jesse`, the same id, so there is nothing to link). The tag
   is only trusted on messages from the speakers; typed on Telegram it means nothing;
3. the profile's owner (web UI and command line chats in a personal profile);
4. nobody: household memories only, and nothing is learned.

```bash
hermes supernova-memory people                                  # list
hermes supernova-memory people add Dean --profile supernova---dean --account telegram:987654321
hermes supernova-memory people unlink dean --account telegram:987654321
```

A Telegram id is the number you gave Hermes to allow someone (`TELEGRAM_ALLOWED_USERS` in the
profile's `.env`); Telegram's @userinfobot also tells you yours.

## Facts

The agent has three tools: `remember`, `search_memory` and `forget`. From the command line:

```bash
hermes supernova-memory status
hermes supernova-memory facts                          # everything
hermes supernova-memory facts list --person jesse      # one person (or 'household')
hermes supernova-memory facts list --search "car"      # best matches, with similarity scores
hermes supernova-memory facts add household "The bins go out on Sunday night."
hermes supernova-memory facts forget 42
hermes supernova-memory learn                           # learn from waiting conversations now
```

### Importing

```bash
hermes supernova-memory import-supernova [~/supernova/data/memory/chromadb] [--dry-run]
hermes supernova-memory import-builtin                  # sort this profile's MEMORY.md / USER.md
```

`import-supernova` reads the original Supernova's ChromaDB: each user's memories go to that person
(added to the registry if new) and `global` ones to the household.

## How it fits into Hermes

It is a Hermes **memory provider** (`memory.provider: supernova-memory`):

| Hermes hook | What happens |
| --- | --- |
| `on_turn_start` | works out who is speaking (author id, platform, profile → person) |
| `prefetch` | recall: up to 3 of the person's facts and 2 household facts scoring ≥ 0.33, added to the message |
| `sync_turn` | queues the turn; after 5 quiet minutes (or 20 turns) the conversation is learned from |
| tools | `remember`, `search_memory`, `forget` |

Learning calls the model through its own background task, `auxiliary.supernova_memory` in the
profile's config.yaml, so it can be given its own model or slot like any other background task.
Queued turns are stored, so a restart doesn't lose them: the next conversation in that profile
picks them up.

Nothing is added to the system prompt: recall goes into the message itself, so the speakers' prompt
cache (which relies on a byte-identical system prompt between wakes) is unaffected.

Behaviour ("answer time questions by running `date`") is not memory. Hermes already covers it: the
agent writes and updates its own **skills** (`skill_manage`), and standing instructions that should
always apply go in the profile's `SOUL.md`.

## Security

Recognising a voice is not proof of who is speaking. Memory is personalisation, not access control:
don't store secrets in it, and don't give the agent powers that rely on knowing who asked.

## Tests

```bash
python3 -m venv ~/venvs/supernova-memory-tests
~/venvs/supernova-memory-tests/bin/pip install numpy onnxruntime tokenizers sqlite-vec pyyaml pytest
~/venvs/supernova-memory-tests/bin/python -m pytest ~/hermes_supernova_memory/tests
```

The provider test also runs against Hermes' own classes when its source is at `~/.hermes/hermes-agent`;
the recall test uses the real model when it's in the cache.

## Layout

| File | What |
| --- | --- |
| `__init__.py` | `register()`: the provider and its background task |
| `provider.py` | the Hermes memory provider: who's speaking, recall, tools, the learning queue |
| `memory.py` | the household memory without Hermes: privacy scopes, recall, remember/forget, learning |
| `store.py` | SQLite + sqlite-vec: facts and vectors, queued turns |
| `people.py` | `people.yaml` and working out who wrote a message |
| `extract.py` | the learning prompt and checking the model's answer |
| `embedder.py` | all-MiniLM-L6-v2 on onnxruntime: download, checksum, embeddings |
| `setup_wizard.py` | `hermes memory setup` for this provider |
| `cli.py` | `hermes supernova-memory ...` |
