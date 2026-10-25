# hand-scope

Does opponent modeling help a Pokémon TCG agent? We test whether a belief head
that predicts the opponent's hidden cards (hand / prizes / deck) improves win
rate and sample efficiency for a PPO self-play agent, on the Kaggle PTCG AI
Battle Challenge simulator (`cabt`), in a Dragapult mirror.

Team: Jack Wen, Yulin Xue, Chongwei Ma.

## Setup

Requires [uv](https://docs.astral.sh/uv/). Python 3.12 is pinned in `.python-version`.

```sh
uv sync
uv run pytest
uv run python scripts/bench.py
```

`kaggle-environments` is pinned to a GitHub commit, because the PyPI release
does not include the best-of-three `cabt` env.

## Engine

`hand_scope.engine.Game` drives the compiled cabt engine (`libcg`) directly
through ctypes. It skips `kaggle_environments`' env loop and its global
single-battle state:

- Each `Game` owns its own battle pointer, so many games can run in one
  process.
- About 16x faster than `make("cabt").run(...)`: around 195 random-vs-random
  games/s on one M5 Pro core.
- `Game.obs` is the acting player's observation, with the opponent's hand
  hidden. `Game.replay()` returns full-information frames (both hands,
  prizes and deck order, with card names). Belief-head labels come from
  these frames.

Notes:

- The binding loads a private copy of `libcg` from `~/.cache/hand_scope`.
  Importing `kaggle_environments` runs cabt's `sim.py`, which calls
  `GameInitialize()` on the original file, and a second init on the same
  image aborts with `buffer full`.
- `libcg` also exports a determinized search API (`SearchBegin/Step/End/Release`):
  you pass guesses for the opponent's hand, prizes and deck, then step the
  game forward. It is not bound yet. Docs: https://matsuoinstitute.github.io/cabt/api.html
- `AllCard` (card metadata) aborts in this build; use the names in replay frames.

### Building the engine from source

The engine source (`ptcg_engine_playground.zip`, in the Playground's Data tab)
is licensed for competition use only. Each teammate downloads it from Kaggle.
Never commit it, or anything built from it. `*.zip`, `ptcgProgram*/` and
`build/` are gitignored.

```sh
CABT_SRC=/path/to/ptcgProgram scripts/build_engine.sh   # about 8 s
export CABT_LIB=$PWD/build/libcg.dylib                  # .so on Linux
```

`tests/parity/parity.py` checks a build against the shipped library. A shim
makes `std::random_device` deterministic (macOS only), each game is replayed
with the same seed and moves on both engines, and every observation is
compared. As of Oct 25 the source build matches the shipped one on 925/925
games (`--games 1000`, about 7 s). Games run in parallel processes, one per
core by default (`--workers N`).

Agents use the Kaggle signature `agent(obs) -> list[int]`, so the same agent
works for local play and for submission.

## Layout

```
src/hand_scope/
  engine.py   ctypes binding to libcg
  agents.py   baseline agents (random; heuristic TODO)
  play.py     game runner
  decks.py    deck lists (Dragapult TODO)
scripts/      benchmarks, eval harness
tests/
```
