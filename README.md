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

#### Seeded games

The build compiles `scripts/engine_seed.cpp`, which includes the engine source
unchanged and adds `BattleStartSeeded`. `Game(deck0, deck1, seed=n)` then fixes
every shuffle and coin flip: the same seed and the same moves replay the same
game, also when many games run interleaved in one process. Unseeded games are
unchanged (that's what the parity check covers). The shipped library has no
seeding; `Game(seed=...)` raises there.

Agents use the Kaggle signature `agent(obs) -> list[int]`, so the same agent
works for local play and for submission.

## Evaluating agents

```sh
uv run python scripts/arena.py heuristic heuristic_v5 random --games 10000
uv run python scripts/arena.py heuristic heuristic_v5 --replay 17   # rerun one game
uv run python scripts/snapshot.py "what changed"                    # freeze agents.py as heuristic_vN
uv run python scripts/competency.py ppo:runs/arm1-s0/latest.pt     # pass/fail competency checks
```

- `heuristic` is the working copy in `agents.py`; `heuristic_vN` are frozen
  snapshots in `src/hand_scope/baselines/`, each with the deck it was built on.
  Pairings on different decks are refused unless `--allow-mixed-decks`.
- With `CABT_LIB` set to the source build, games are seeded: deal `i // 2` is
  played once from each seat, and reruns give identical results. On the shipped
  library games are unseeded; read the confidence interval, not single games.
- Results are win rates with 95% Wilson intervals; seats alternate.
- `competency.py` checks for obvious failures, so far one: losing with an
  empty deck in more than 1% of games against random or the newest heuristic
  (exit code 1 on failure). Self-play games rarely run long enough to deck
  out, so learned policies can lose this way against random play while still
  beating the heuristic. Training evals log the same rate as
  `deckout/<opponent>` in `metrics.jsonl`.

## Watching games

```sh
uv run python scripts/record_games.py ppo:results/arm1-s1/final.pt heuristic_v5 --variety 400 --per-category 2
uv run python scripts/record_games.py ppo:results/arm1-s1/final.pt random --games 12 71
open replays/arm1-s1-final-vs-heuristic-v5/index.html
```

`record_games.py` plays seeded games between any two arena agents (game `i` is the same
game as in `arena.py --replay i` and `competency.py`). It saves each game as JSON, and
writes an `index.html` that has the games built in, so it opens straight from disk. With
`--variety N` it scans N games and keeps a mix: blowouts and close games either way,
comebacks, deck-outs, bench-outs, the longest and the shortest. Needs the source-built
engine.

The viewer (`viewer/viewer.html`) shows the full board at every decision: both hands and
the prize cards (H hides the opponent's), HP and energy, each choice with the number of
options it had, and the engine's events. The strip along the bottom is the prize race:
the agent's prizes above the line, the opponent's below. Click or drag it to move through
the game. When a trained model is in the game (or `--value-model ppo:<checkpoint>` names
one), each step also shows its value head's estimate of the agent's chance to win, drawn as
a line over the prize race, and how its policy rated the move that was played, with its own
pick when that differs. On the opponent's turns the estimate is judged from the opponent's
side (with its hand) and flipped. The address keeps the game and step (`#game=17&step=88`) for linking to a
moment. Opened on its own, the viewer takes game files dropped onto it. Recorded games
go to `replays/`, which is gitignored.

## Training (PPO self-play)

```sh
export CABT_LIB=$PWD/build/libcg.dylib            # seeded games (recommended)
uv run python scripts/train.py --run runs/arm1-s0 --seed 0 --iterations 500
uv run python scripts/train.py --run runs/arm1-s0 --resume --iterations 1000
uv run python scripts/arena.py ppo:runs/arm1-s0/latest.pt heuristic_v5 random --games 2000
```

This is arm 1 of the plan (no belief module):

- **Actions.** The policy scores the options the engine offers, so the action
  set is always exactly the legal one. Multi-pick selections are decided one
  pick at a time, with a STOP choice once `minCount` picks are in. Picks with
  a single legal choice skip the network and are not recorded.
- **Network** (`rl/model.py`, about 0.57M parameters). A 3-layer transformer
  over a global token (turn state, public counters, own hand / discard /
  unseen-card counts, opponent discard, the selection prompt), the occupied
  board slots, and one token per option. Each option token is scored to a
  logit; the global token's output `h` feeds the value head (tanh, predicts
  the final result) and is where the belief head will attach. Public
  information only.
- **Event history** (`--events 32`, the default for new runs). The last 32
  public events, as the seat received them in its observations' `logs`, join
  the sequence as tokens. Each token gives the event type, whose it is, the
  card(s), the from- and to-zone, the attack, and its age. The engine already
  strips card ids from what the seat may not see, such as the opponent's draws
  and face-down moves. What it does reveal (searches, discard retrievals,
  plays) is the history that a card counter or a belief head can use.
  Checkpoints from before this load with `events=0`.
- **Positions don't matter** (`--pointer`, the default for new runs). Board
  tokens know only whose Pokémon it is and whether it is active, and options
  ignore positions (hand, deck or bench index, place in the option list). An
  option that acts on a Pokémon in play gets that Pokémon's token added in, so
  "attach to this Munkidori" carries what the Munkidori already has. The model
  gives the same output whatever the bench order. Arm 1 seeds 0 and 1 were
  trained before this (`--no-pointer`, slot embeddings), and their checkpoints
  still load that way. The arm 1 baseline is now
  [`results/arm1-ptr-s0`](results/arm1-ptr-s0/README.md), trained with
  `--pointer`. Its final checkpoint beats seed 0's 62–38 and seed 1's 53–47
  head to head.
- **Self-play.** Opponents are frozen snapshots from `<run>/pool/` (one every
  `--snapshot-every` iterations), sampled with PFSP weights `(1 - win rate)^2`
  so pool members that still beat us are played more. `--self-play F` mixes
  in games against the current policy itself.
- **PPO.** Reward is +1 / -1 / 0 at game end only; GAE with γ 0.995, λ 0.95;
  clipped objective, entropy bonus, early stop on KL; bf16 autocast on MPS.
  Rollout workers run CPU inference, batched across all of their games; the
  learner runs on MPS. With `--overlap` (default) the next rollout is
  collected while the learner updates, so each update uses games from the
  weights one update old.
- **Evaluation.** Every `--eval-every` iterations the policy plays (greedily)
  random and the newest heuristic snapshot, seeded exactly like
  `scripts/arena.py`, so `arena.py ppo:<ckpt> heuristic_v5` reproduces the
  numbers.

Output: console, `<run>/metrics.jsonl` (one row per iteration, plus a row
per evaluation), `<run>/pool/itNNNNN.pt`, and `<run>/latest.pt` (weights,
optimizer, pool and RNG state for `--resume`). `--help` lists every setting.

### Belief head (arms 2 and 3)

```sh
uv run python scripts/train.py --run runs/arm2-s0 --seed 0 --iterations 2000 --belief aux --belief-coef 0.3
uv run python scripts/train.py --run runs/arm3-s0 --seed 0 --iterations 2000 --belief input
```

- **Targets** (`rl/belief.py`). For each of the deck's 25 card types: is at
  least one copy in the opponent's hand, and is at least one among its prizes?
  That makes 50 binary facts. The deck is then fixed by elimination. Labels
  are read from the engine's full-information replay when a game ends: frame k
  is the state of the k-th decision. They are training targets only, and the
  observation stays public.
- **Head.** A 2-layer MLP on `h`, trained with binary cross-entropy. Total loss
  = PPO loss + `belief_coef` × BCE.
  - `--belief aux` (arm 2): the prediction is discarded, so the loss can only
    act through what it teaches the encoder.
  - `--belief input` (arm 3): the probabilities, detached, are also appended to
    every option token before the policy head scores it.
  - `--belief none` (arm 1) is the default, and older checkpoints load that way.
- **Logged per iteration.** `belief_loss`: the head's BCE, averaged over the
  first PPO epoch, so each minibatch is scored before it is trained on.
  `belief_prior_loss`: the BCE of the card counter on the same labels. The
  counter takes the deck list minus the opponent's public cards and spreads
  the unseen copies uniformly over hand, prizes and deck (arm 4's estimate).
  The head is useful once it gets below the counter.

## Layout

```
src/hand_scope/
  engine.py   ctypes binding to libcg (seeded games on source builds)
  agents.py   random and heuristic agents (the heuristic's working copy)
  baselines/  frozen heuristic snapshots + registry
  play.py     game runner
  decks.py    the Dragapult list and card IDs
  stats.py    Wilson intervals
  competency.py  competency checks (deck-out losses)
  replay.py   recording games for the viewer
  rl/         PPO self-play: features, model, belief targets, batched play, workers, ppo, train loop
scripts/      arena, train, competency, record_games, snapshot, engine build (+ engine_seed.cpp), benchmarks
tests/        engine, agent and RL tests; parity/ engine parity check
results/      finished runs: config, metrics, final weights, 2000-game checks
viewer/       replay viewer (single HTML file)
```
