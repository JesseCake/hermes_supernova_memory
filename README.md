# supernova-memory

Household long-term memory for [Hermes Agent](https://github.com/NousResearch/hermes-agent). Before
each reply the agent "just remembers" what's relevant to what was said, the way people do, and it
learns new things about the people it talks with by itself. Everyone in the house has their own
memories, plus a shared set for the household.

## Where this comes from

[Supernova](https://github.com/JesseCake/supernova) was a home-grown voice assistant built to be a
friendly presence for a household: speakers around the house, a server on a Jetson, and a memory
that knew each person. [Hermes Agent](https://github.com/NousResearch/hermes-agent) now does the agent
part far better than one person's project could, so rather than keep building a parallel framework,
the parts that made Supernova a household companion are being ported to Hermes as plugins:

- **this plugin**: Supernova's per-person memory, recalled by meaning, as a Hermes memory provider;
- **[hermes_supernova_speaker_plugin](https://github.com/JesseCake/hermes_supernova_speaker_plugin)**:
  Supernova's smart speakers and voice ID, as a Hermes platform. With voice ID, each person talking
  to a speaker gets their own memories.

Supernova kept its memories in ChromaDB; this plugin keeps the same idea and the same embedding
model in a single SQLite file, and imports Supernova's memories directly.

## What you get

- **Per person, plus shared.** Each fact belongs to someone in the household or to the household
  itself. You see your own facts and the household's, never anyone else's.
- **Recall by meaning.** "What car do we have?" finds "Jesse and Dean drive a white 2011 Nissan
  Cube." Recall takes about 10 ms on a Jetson, so it adds nothing noticeable to a spoken reply.
- **Learns after conversations.** Once a conversation goes quiet, the model reads it next to the
  related stored facts and adds, updates or deletes facts. "I've given up the gym and swim on
  Thursdays now" replaces the old gym fact rather than adding a second one.
- **Household hints.** One-line notes on how to handle a kind of question ("Questions about trains,
  like when is the next train: use train_departures straight away"), brought in only when a question
  matches. A small model that overlooks a tool gets the nudge right next to the question.
- **One people registry.** The same person across the speakers (voice ID), Telegram, the web UI and
  their own Hermes profile.
- **Local.** One SQLite file with [sqlite-vec](https://github.com/asg017/sqlite-vec) and the
  all-MiniLM-L6-v2 embedding model; learning uses your own model through Hermes.

It replaces Hermes' built-in plain-text notes (MEMORY.md and USER.md), which setup offers to switch
off. Behaviour has three homes: a **hint** for a one-line nudge about a kind of question, a Hermes
**skill** for a longer how-to the agent loads when it decides to, and the profile's **`SOUL.md`** for
an instruction that always applies.

## Install

Install it in each Hermes profile that should use it. The memories themselves are shared by all of
them. For the default profile the plugin folder is `~/.hermes/plugins/`; for another profile (say
`voice`) it is `~/.hermes/profiles/voice/plugins/`.

```bash
git clone https://github.com/JesseCake/hermes_supernova_memory ~/hermes_supernova_memory
mkdir -p ~/.hermes/plugins ~/.hermes/profiles/voice/plugins
ln -s ~/hermes_supernova_memory ~/.hermes/plugins/supernova-memory
ln -s ~/hermes_supernova_memory ~/.hermes/profiles/voice/plugins/supernova-memory
hermes memory setup                 # default profile: choose supernova-memory
hermes -p voice memory setup        # voice profile
hermes gateway restart
```

- The link must be named `supernova-memory`: that is the provider's name.
- Nothing is installed by hand. `hermes memory setup` installs the Python dependencies
  (`pyproject.toml`) into Hermes' own environment, and downloads the embedding model (83 MB,
  checksum-verified) into `~/.cache/hermes-supernova-memory/`, or copies it from ChromaDB's cache if
  Supernova left one.
- `hermes plugins install JesseCake/hermes_supernova_memory` should also work in place of the clone
  and link, but hasn't been tested yet.

**Updating:** `cd ~/hermes_supernova_memory && git pull`, then `hermes gateway restart`.

### Setup

`hermes memory setup` (or later, `hermes supernova-memory setup`) asks, for that profile:

1. **Whose agent is this?** Chats in a personal profile are its owner's unless someone else is
   identified. Leave it blank for a shared agent such as the speakers: there only recognised voices
   are personal, and anyone else gets household memories only.
2. **Sort the built-in notes?** Each MEMORY.md / USER.md entry goes to a person (type a name to add
   someone new), the household, a hint (you can reword it as you go), the profile's `SOUL.md` (an
   instruction that should always apply), or nowhere.
3. **Turn the built-in notes off?** Memory then comes from one place. The files stay on disk.

It then points learning at the llama-server slot the profile's other background tasks use, so it
never evicts the conversation's cache, and activates the provider.

### Bringing in old memories

```bash
hermes supernova-memory import-supernova --dry-run    # see what's in Supernova's ChromaDB
hermes supernova-memory import-supernova [PATH]        # default ~/supernova/data/memory/chromadb
hermes supernova-memory import-builtin                 # sort this profile's MEMORY.md / USER.md again
```

Each Supernova user's memories go to that person (added to the registry if new), and `global` ones
to the household. Old databases tend to hold a few junk entries; `facts` and `facts forget ID` clean
them up.

## People

`~/.hermes/supernova_memory/people.yaml`, shared by every profile:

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

Edit it with the commands below, or by hand (it's re-read when it changes):

```bash
hermes supernova-memory people                                  # list
hermes supernova-memory people add Dean --profile supernova---dean --account telegram:987654321
hermes supernova-memory people unlink dean --account telegram:987654321
hermes supernova-memory people remove dean
```

A person's id is their name in lower case, the same rule the speakers' voice ID uses, so a voice
enrolled as "Jesse" is already `jesse` here. A Telegram id is the number you gave Hermes to allow
someone (`TELEGRAM_ALLOWED_USERS` in the profile's `.env`); Telegram's @userinfobot also tells you
yours.

## Using it

Mostly you don't: recall and learning are automatic. The agent also has three tools, for when
you ask it to remember or forget something:

| Tool | |
| --- | --- |
| `remember` | save a fact about the speaker, another household member, or the household, or a hint |
| `search_memory` | look something up (results come with ids) |
| `forget` | delete a fact by id |

From the command line:

```bash
hermes supernova-memory status                          # owner, counts, conversations waiting
hermes supernova-memory facts                           # everything
hermes supernova-memory facts list --person jesse       # one person, or 'household'
hermes supernova-memory facts list --search "car"       # best matches, with similarity scores
hermes supernova-memory facts add household "The bins go out on Sunday night."
hermes supernova-memory facts forget 42
hermes supernova-memory learn                           # learn from waiting conversations now
```

### Hints

A hint says how to handle a kind of question. Hints belong to the household, so everyone gets them,
including a voice the speakers don't recognise; keep anything personal out of them.

Recall finds a hint by matching your question against its wording, so **start with the questions it's
for, in the words people actually use, then say what to do**:

```bash
hermes supernova-memory hints add "Questions about trains, like when is the next train, can I make \
the 8:30, or I need to be in the city by nine: use the train_departures tool straight away."
hermes supernova-memory hints test "I need to be in the city by nine"   # would it come up?
hermes supernova-memory hints                                           # list them
hermes supernova-memory hints remove 12
```

`hints test` shows each hint's score against a question, and whether it would be recalled. Written as
an instruction ("Always use the train tool"), a hint scores too low against "can I make the 8:30?" to
come up; written in the words of the questions, it scores well above the cutoff.

You can also just ask, on any platform: "remember that when I ask about trains, you use the train
tool". Learning saves it as a hint even if the agent doesn't. It only saves hints someone asks for,
never from a mistake or a complaint, so a bad moment doesn't turn into a standing rule.

These commands appear in profiles whose memory provider is supernova-memory.

## How it works

It is a Hermes **memory provider** (`memory.provider: supernova-memory` in a profile's config).
Hermes creates one instance per conversation; all of them share the data in
`~/.hermes/supernova_memory/` (`people.yaml`, and `memory.db` holding facts, their vectors, and
conversations waiting to be learned from). SQLite's WAL mode lets the gateway and the command line
use it at the same time.

### Who is speaking

At the start of each turn Hermes says who wrote the message (an author id) and on which platform.
The plugin turns that into a person:

1. **On the speakers**, the `[Identified by voice: Jesse]` tag that voice ID puts in front of the message. The
   tag is trusted only on messages from the speakers; typed on Telegram, it means nothing.
2. An account listed for someone (`telegram:123456789`).
3. An author id that is a person's id.
4. The profile's owner, for the web UI and command line in a personal profile.
5. Otherwise nobody: household memories only, and nothing is learned from the conversation.

### Recall

Before each reply, the message (without the speaker tag) is embedded with all-MiniLM-L6-v2, and
sqlite-vec finds the nearest facts: up to 3 of the person's own and 2 of the household's, each with
a cosine similarity of at least 0.33, and up to 2 hints at 0.35 or more (a little stricter, since a
hint tells the agent what to do). Hermes adds them to the message as recalled context, hints under
their own heading, "How to handle this". Greetings
and one-word replies are skipped. On the first turn in a personal profile, the agent is also told
who it's talking with.

Nothing goes into the system prompt, so the speakers' prompt cache, which relies on a
byte-identical system prompt between wakes, is unaffected.

The 0.33 cutoff was tuned on real household memories: relevant facts score about 0.35-0.75 against
everyday questions, unrelated ones stay below 0.30.

### Learning

1. **Queue.** After each reply the turn is stored (profile, conversation, person, what they said,
   what the agent answered).
2. **Wait.** Learning starts when the conversation has been quiet for 5 minutes, when 20 turns are
   waiting, or when Hermes ends the session (`/new`). The queue survives restarts; the next
   conversation in that profile picks up what was left.
3. **Gather.** The participants are the people identified in it. For each thing they said, the
   related stored facts of each participant, of the household and among the hints are looked up
   (up to 12 each).
4. **Ask.** One call to the profile's model, as Hermes background task `auxiliary.supernova_memory`
   (so it can have its own model or slot), with the conversation, the people, and the related facts
   with their ids. The instructions: keep only lasting facts (not small talk, one-off requests or
   the agent's own words), never copy what other tools keep and look up (recipes, lists,
   reminders, timetables, smart-home settings: a copy only goes stale), only the preference behind
   it ("Jesse uses flax egg in baking", not "Jesse has a pikelet recipe"), write each as one third-person sentence naming who it's about, update a
   fact rather than duplicate it, delete what's no longer true. The answer is JSON:
   `{"add": [...], "update": [...], "delete": [...]}`.
5. **Check and apply.** A new fact may only be about a participant, the household or a hint; updates and
   deletes only apply to facts the model was shown; a new fact that nearly repeats a stored one
   (similarity ≥ 0.92) updates it instead. The log says
   `learned from session ... (4 turns): +1 ~1 -0`. If the call fails the turns are queued again, and
   dropped after three failures.

A fact can only go to someone who took part: if Jesse alone mentions Dean's sister's birthday, it
goes to Jesse's facts or the household's, never into Dean's.

## Privacy and security

- Each person sees their own facts and the household's. An unidentified speaker gets household facts
  only and can only save household facts; nothing private is recalled for, or editable by, anyone
  else.
- Everything stays on the machine: the database, the embedding model, and learning through your own
  model (unless your Hermes model is a cloud one).
- Recognising a voice is not proof of who is speaking. Memory is personalisation, not access control:
  don't keep secrets in it, and don't give the agent powers that rely on knowing who asked.

## Troubleshooting

Logs: `~/.hermes/logs/agent.log` for the default profile, `~/.hermes/profiles/<name>/logs/agent.log`
for others. `grep supernova-memory` them.

**`hermes supernova-memory` says "invalid choice".** The commands only exist in profiles whose
memory provider is supernova-memory: run `hermes memory setup` there (or use `hermes -p voice ...`).

**Hermes says the provider is unavailable / dependencies are missing.** Run `hermes memory setup`
again: it installs them. A restart may be needed afterwards.

**Nothing is recalled.**
- `embedding model unavailable; recall is off until it loads`: the model couldn't download. Run
  `hermes supernova-memory setup` to fetch it, or check the network.
- Check what would match: `hermes supernova-memory facts list --search "your question"`. Scores
  below 0.33 aren't recalled.
- Unrecognised speakers only get household facts. On the speakers, check the voice ID line in the
  log (`speaker jesse (score ...)`); without a recognised voice there is no `[Identified by voice: ...]` tag.

**Nothing is learned.**
- `status` shows how many turns are waiting; they're learned 5 minutes after the conversation goes
  quiet. `hermes supernova-memory learn` does it now and prints each change.
- `nobody identified in session ...`: no participant was known, so nothing was saved by design.
- `learning from session ... failed (will retry)`: the model call failed; check that the model (or
  the slot in `auxiliary.supernova_memory`) is reachable.

**Memories go to the wrong person.** `hermes supernova-memory people` shows who owns which profile
and account. A personal profile's chats are its owner's unless another account is identified, so
link other people's Telegram accounts with `people add NAME --account telegram:ID`.

## Development

Run the tests in their own virtual environment (not Hermes'):

```bash
python3 -m venv ~/venvs/supernova-memory-tests
~/venvs/supernova-memory-tests/bin/pip install numpy onnxruntime tokenizers sqlite-vec pyyaml pytest
~/venvs/supernova-memory-tests/bin/python -m pytest ~/hermes_supernova_memory/tests
```

The provider test also runs against Hermes' own classes when its source is at
`~/.hermes/hermes-agent`, and the recall test uses the real model when it's in the cache. Recall and
learning settings (cutoff, counts, quiet time) are the `Settings` defaults in `memory.py`.

| File | What |
| --- | --- |
| `__init__.py` | `register()`: the provider and its background task |
| `provider.py` | The Hermes memory provider: who's speaking, recall, tools, the learning queue |
| `memory.py` | The household memory without Hermes: privacy scopes, recall, remember/forget, learning |
| `store.py` | SQLite + sqlite-vec: facts and vectors, queued turns |
| `people.py` | `people.yaml` and working out who wrote a message |
| `extract.py` | The learning prompt, and checking the model's answer |
| `embedder.py` | all-MiniLM-L6-v2 on onnxruntime: download, checksum, embeddings |
| `setup_wizard.py` | `hermes memory setup` for this provider |
| `cli.py` | `hermes supernova-memory ...` |

## Licence

MIT: see [LICENSE](LICENSE).

This covers the plugin's own code. The all-MiniLM-L6-v2 embedding model is downloaded at install
time and keeps its own licence (Apache-2.0).
