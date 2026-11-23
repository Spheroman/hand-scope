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

#### Native observations (no JSON)

The same build also includes `scripts/engine_native.h` (ours): `Hs*` exports that
write the network's input arrays straight from the engine state, bit-identical
to `features.encode` on the JSON observation (`tests/test_native.py` checks every
decision of many games, search states and whole `play_games` rollouts).
`Game(..., native=True)` skips the per-step JSON: `g.info` holds the scalars,
`g.encode(picks, deck, history)` returns an `Encoded`, `g.events()` the log rows
for `History.observe_rows` / `HandTracker.observe_raw`, `g.zone` / `g.public` the
card ids for labels and the card counter; `g.obs` is built only when read (for
scripted agents). `Search` gains `begin_id` / `step_id` / `info` / `encode` /
`events`. `play_games` runs natively whenever the library supports it
(`engine.supports_native`) and falls back to JSON with the shipped library.
`scripts/bench_native.py` times both paths (select, refresh, history and every
encoded pick, per observation): 196 µs on the JSON path against 21 µs native on an
M-series Mac (468 against 64 on an Explorer CPU node); a search step plus encode,
109 against 11 µs; and greedy `play_games` between two arm-1 checkpoints, 8.3
against 13.6 games/s on one thread, where the network's forward pass is now most
of the time.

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
uv run python scripts/record_games.py ppo:results/arm1-ptr-s0/final.pt heuristic_v5 --variety 400 --per-category 2
uv run python scripts/record_games.py ppo:results/arm1-ptr-s0/final.pt random --games 12 71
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

## Playing against a bot

```sh
uv run python scripts/play.py                       # opens http://127.0.0.1:8765/
uv run python scripts/play.py --bot heuristic_v5    # a different default bot
```

`scripts/play.py` serves `viewer/play.html` on localhost. Pick a bot (any arena agent, any
`results/*/final.pt`, or `search:<checkpoint>`), your seat and optionally a seed, then press
New game. Both sides play the bot's deck. `hand_scope.human.HumanGame` is the game logic,
usable without the page.

- **What you see** is what your seat can see: your hand, the bot's hand as face-down cards,
  both prize piles face down, both discard piles (click "Discard N"), and the public game log
  (the bot's draws and face-down moves stay hidden). When the game ends, the bot's hand and
  all prizes turn face up.
- **Playing.** Click a highlighted card on the board: a card with one move plays it, one with
  several opens a menu, and an Energy or evolution card from your hand then asks for the
  Pokémon. The list on the right has every option too (and the only way to pick from your deck
  or discard pile), naming the Pokémon each acts on and where it is ("Drakloak (Bench 1)").
  Keys 1–9 pick options, Enter confirms a multi-card choice, Esc cancels.
- **The bot's turn** plays back one move at a time (Bot speed: slow to instant; Space skips).
- **Flag** (F) a bad move, with a note: see Saved games below.
- **Undo** (U) goes back to your previous decision. It needs seeded games: the game restarts
  from its seed and replays every move before that decision, the bot's from its record.

The default bot, `search:results/arm1-ptr-s0/final.pt`, is the strongest one: `SearchAgent`
(the lookahead in `rl/search.py`) on arm 1, with round 3's best settings from
[`results/lookahead`](results/lookahead/README.md): 4 worlds dealt uniformly from the unseen
cards (it doesn't look at your hand), common random numbers, the policy's top 3 options and
the 2-standard-error gate. That beat the plain policy 58.9% of the time. It thinks for up to
about a second per main-phase move.

### Saved games

Every game is saved as it is played, to `human_games/` in the main checkout (a worktree's
own folder can be deleted with it; `--save-dir` to change, `--no-save` to turn off;
gitignored): one gzipped JSON file per game, rewritten after each of your moves, so a game
cut short by stopping the server is kept up to there. Undone moves are not kept.
`hand_scope.human.load(path)` reads one.

**Flagging moves.** "⚑ Flag the bot's last move" (or F), or the ⚑ on any move's first line in
the log, marks a move as bad, with an optional note ("benched Fez for no reason"). Any move
in the game can be picked in the form, yours too. Flags on moves an undo takes back are dropped.

Top level:

- `version` (1), `id`, `started`, `saved`, `bot` (the name picked), `bot_seed`, `human_seat`,
  `seed`, `deck`, `finished`, `result` (winning seat, 2 for a draw, null if unfinished),
  `human_result` (`win` / `loss` / `draw`), `turns`, `undos`.
- `bot_config`: how the bot was built. For `search:` bots `{kind: "search", checkpoint, mode, k,
  top, gate, coins, reply, seed, native, streams, belief}`; `native` and `streams` say whether
  the engine build let it share every random draw across a world's rollouts (round 3 of
  `results/lookahead`) or only the coin flips (`streams: false`, an older build). For `ppo:`
  bots `{kind: "ppo", checkpoint, greedy, seed, belief}`; for the others `{kind: "agent", name, seed}`.
- `decisions[k]`, decision k of the game:
  - `seat`, `actor` (`human` / `bot`), `obs` (that seat's observation, the engine JSON an agent
    gets: `agent(obs) -> picks`), `picks`, `turn`, `prompt`, `labels` (every option in words, from
    the actor's side), `move` (the picks in words).
  - `bot` (bot decisions of `ppo:` and `search:` bots; null for the scripted ones):
    - `policy`: the options ranked by the network's probability, `[{option, p}]` (first pick of a
      selection; option -1 is STOP), computed as `SearchAgent._ranked` ranks them. `value`: the
      value head's estimate for the bot, in [-1, 1]. Both null with `forced: true` when there was
      one legal choice and no network call.
    - `search` (`search:` bots): `outcome` is `searched`, `policy` (not a main-phase decision),
      `single_candidate`, `failed` (a dealt world the engine rejected) or `no_worlds`. When
      searched: `opts` (the candidate options, the policy's move first), `scores` (the
      [worlds, options] rollout scores; column j is `opts[j]`), `picked` (the column played),
      `picked_option`, and `kept` (the gate kept the policy's move over a better-scoring one).
- `flags`: `[{decision, actor, turn, move, note, flagged_at}]`, `decision` indexing `decisions`.
- `frames`: the full-information replay; frame k is the state at decision k (both hands,
  prizes, deck order), what `rl.belief.labels` reads.

With a seed, `Game(deck, deck, seed=seed)` and the picks replay the game exactly
(`tests/test_human.py` checks every observation).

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
- **Event history** (`--events N`, off by default). Each observation's `logs`
  carry the public events since the seat's previous observation. The engine
  already strips card ids from what the seat may not see, such as the
  opponent's draws and face-down moves. What it does reveal (searches, discard
  retrievals, plays) is the history that a card counter or a belief module can
  use. `features.History` keeps a seat's last N events. With `--events 32`
  they join the policy's sequence as tokens: event type, whose it is, the
  card(s), the from- and to-zone, the attack, and age. That made the policy
  weaker (`arm1-ev-s0` lost 43–57 to arm 1 without history, final vs final),
  and blanking the history moved it by only a few points. So new runs keep the
  policy state-only and give the history to the belief net (arm 3) or the
  card counter (arm 4) instead.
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

### Belief module (arms 2–5)

Results: [`results/belief-study`](results/belief-study/README.md). In short, no
arm ends reliably stronger than arm 1, not even one handed the opponent's true
hand and prizes.

```sh
uv run python scripts/train.py --run runs/arm2-s0 --seed 0 --iterations 2000 --belief aux --belief-coef 1.0
uv run python scripts/train.py --run runs/arm3-s0 --seed 0 --iterations 2000 --belief net --belief-coef 1.0
uv run python scripts/train.py --run runs/arm4-s0 --seed 0 --iterations 2000 --belief counter
uv run python scripts/train.py --run runs/arm5a-s0 --seed 0 --iterations 2000 --belief oracle
uv run python scripts/train.py --run runs/arm5b-s0 --seed 0 --iterations 2000 --belief oracle_value
```

- **Targets** (`rl/belief.py`). For each of the deck's 25 card types: is at
  least one copy in the opponent's hand, and is at least one among its prizes?
  That makes 50 binary facts. The deck is then fixed by elimination. Labels
  are read from the engine's full-information replay when a game ends: frame k
  is the state of the k-th decision. They are training targets only, and the
  observation stays public.
- **Modes.** Training uses binary cross-entropy. Total loss = PPO loss +
  `belief_coef` × BCE.
  - `--belief none` (arm 1) is the default, and older checkpoints load that way.
  - `--belief aux` (arm 2): a 2-layer MLP head on the shared `h`. Its
    prediction is discarded, so the loss can only act through what it teaches
    the shared encoder.
  - `--belief net` (arm 3): a separate, smaller belief net (`belief_d` 64,
    `belief_layers` 2) reads the state and the last `belief_events` (32) public
    events, trained only on the BCE. Its probabilities, detached, are projected
    into the policy net's global token, so the policy and value heads both read
    them. The policy loss never reaches the belief net.
  - `--belief counter` (arm 4): the same input slot gets the card counter with
    memory instead. No labels, no learning.
  - `--belief oracle` (arm 5a): the same slot gets the true facts, read from
    the engine at every decision (`Game.current_frame`). It's an upper bound,
    and it plays only through `play_games` (the arena's agents can't see the
    engine's hidden state; `scripts/analysis/h2h_pg.py` plays its head to
    heads).
  - `--belief oracle_value` (arm 5b): the true facts go to the value head only
    (an asymmetric actor-critic). The policy never sees them, so it plays
    anywhere; without an oracle, the value head gets zeros.
  - `--belief input`: an earlier take on arm 3 (the shared head's
    probabilities appended to the option tokens). Kept for its checkpoints.
- **Card counter** (`belief.counter_prior`). Deck list minus the opponent's
  public cards, with the unseen copies spread uniformly over hand, prizes and
  deck. `belief.HandTracker` adds memory from the event log: a card that goes
  face up into the opponent's hand stays known until it is seen leaving, and a
  face-down move out of the hand clears the set. Checked against the replays,
  it never claims a card the hand lacks. `SeatView` (`rl/play.py`) keeps a
  network seat's history, tracker and counter for self-play, the arena and the
  viewer.
- **Logged per iteration** (learned modes). `belief_loss`: the BCE, averaged
  over the first PPO epoch, so each minibatch is scored before it is trained
  on. `belief_prior_loss` and `belief_prior_hist_loss`: the counter's BCE on
  the same labels, without and with memory. The learned belief is useful once
  it gets below the counter with memory.

### Training on Explorer (Northeastern HPC)

The `courses-gpu` partition (course account `cs5180.202710`, 24 h jobs, 2 at
once) has idle P100 nodes with 28 cores. Seeded games there are bit-identical
to the Mac build (hashes of every observation over 20 games match).

- **Engine.** The system g++ is GCC 11, which lacks
  `-ftrivial-auto-var-init`, so build with the clang inside the `ziglang`
  package. Turn off its default UB-sanitizer traps (otherwise loading the
  library dies with "Illegal instruction") and use a portable CPU target:
  ```sh
  printf '#!/bin/sh\nexec uvx --from ziglang python -m ziglang c++ -fno-sanitize=undefined -march=x86_64_v3 "$@"\n' > ~/.local/bin/zigcxx
  chmod +x ~/.local/bin/zigcxx
  CXX=~/.local/bin/zigcxx CABT_SRC=... scripts/build_engine.sh
  ```
  The engine source is competition-use only: keep it in a private directory
  (`chmod 700`), never in a shared one.
- **PyTorch.** The P100 driver supports CUDA 12.3, and the locked torch build
  dropped Pascal GPUs. After `uv sync`, install a CUDA 12.1 build into the
  cluster venv only:
  `uv pip install --python .venv/bin/python torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121`.
- **Jobs.** `scripts/explorer/train.sh` runs one training run (fp32: the P100
  has no bf16) and resumes from `latest.pt` if the run exists:
  `sbatch -J arm3-s0 scripts/explorer/train.sh --belief net --belief-coef 1.0`.
  The worker count sets the games per iteration, so keep their product at 384:
  16 x 24 is the default, and on a whole 28-core node use
  `-c 28 ... --workers 24 --games-per-worker 16`.
- **Other partitions.** The `gpu` partition (any account, 8 h jobs, 4 at
  once; A100, H200, V100, T4) works with
  `-p gpu --gres=gpu:1 -t 8:00:00`. Chain a second job with
  `--dependency=afterany:<job>` to resume a run past 8 h. Exclude
  `c[2204-2207]`: on `c2205` our games ran about 10x too slowly. Twice, a job
  there was cancelled by root with no reason logged, so the run resumed from
  `latest.pt`. Evaluation jobs need no GPU, but 64-core requests on `short`
  can wait most of a day. A free `courses-gpu` node (28 cores) starts at once.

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
  human.py    a game against a bot by hand (scripts/play.py serves it)
  rl/         PPO self-play: features, model, belief targets, batched play, workers, ppo, train loop
scripts/      arena, train, competency, record_games, snapshot, engine build (+ engine_seed.cpp), benchmarks;
              explorer/ Slurm job; analysis/ belief-study checks (matrix, probes, move branches, oracle head to head)
tests/        engine, agent and RL tests; parity/ engine parity check
results/      finished runs: config, metrics, final weights, 2000-game checks; belief-study/ the arm comparison
viewer/       replay viewer and the play page (single HTML files)
```
