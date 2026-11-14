# Belief study: does modelling the opponent's hidden cards help?

The plan's question: does a belief module that predicts the opponent's hidden hand and prizes make the
PPO self-play agent stronger, or is a well-trained representation enough? This page collects the runs
and checks behind the answer.

**Answer, in this Dragapult mirror: no.** At the end of 2000 iterations, no belief arm is reliably stronger
than the plain baseline. A policy handed the opponent's true hand and prizes (arm 5a) isn't stronger either.
The learned belief modules do predict the hidden cards better than bookkeeping, but the policy hardly uses
the prediction. Belief information can speed up early learning, but only one seed in three shows it.

## Arms

All arms share the network (`d` 128, 3 layers), PPO settings, opponent pool, deck, 384 games per iteration,
and 2000 iterations. The policy net sees only the current state (`--events 0`). Belief targets are 50 facts:
for each of the deck's 25 card types, is at least one copy in the opponent's hand, and is at least one prized.

| Arm | Flag | Belief module | What the policy gets |
|---|---|---|---|
| 1 | `--belief none` | none | the state |
| 2 | `--belief aux --belief-coef 1.0` | MLP head on the shared encoder's output; auxiliary loss only | the state (the prediction is discarded) |
| 3 | `--belief net --belief-coef 1.0` | separate belief net over the state and the last 32 public events, trained only on the belief loss | the state, plus the 50 probabilities (detached) in the global token |
| 4 | `--belief counter` | card counter with memory (`belief.HandTracker`), no learning | the state, plus the counter's 50 probabilities in the global token |
| 5a | `--belief oracle` | the true facts, read from the engine | the state, plus the true facts in the global token (upper bound; plays only in this harness) |
| 5b | `--belief oracle_value` | the true facts, value head only | the state (asymmetric actor-critic: the critic gets the true facts) |

Seeds: 3 each for arms 1-4, 1 for arm 5a; arm 5b is still training (see below). Arm 1 seed 0 is
[`arm1-ptr-s0`](../arm1-ptr-s0/README.md); the other runs are in `results/<run>/`.

## Final strength

Each run's final checkpoint played every arm 1 seed's final, excluding itself: 2000 seeded,
seat-alternated games per pairing (`scripts/analysis/matrix.py`). The arm 1 mean is 50% by construction.
The ± is a 95% interval over the seeds (t, 2 degrees of freedom); per run, the game-level interval is
about ±1.3 points.

| Arm | Seed 0 | Seed 1 | Seed 2 | **Mean vs arm 1** | vs `heuristic_v5` (mean) |
|---|---|---|---|---|---|
| 1 | 49.4% | 51.5% | 49.2% | **50.0%** ± 3.2 | 87.1% |
| 2 | 49.6% | 52.7% | 52.2% | **51.5%** ± 4.1 | 88.1% |
| 3 | 51.5% | 48.7% | 51.6% | **50.6%** ± 4.1 | 87.8% |
| 4 | 46.8% | 48.6% | 47.5% | **47.7%** ± 2.3 | 86.0% |
| 5a | 48.6% | | | **48.6%** (one seed) | 85.9% |

- Arms 2 and 3 can't be told apart from the baseline. The plan's reading is **1 ≈ 2 ≈ 3**.
- Arm 4 is about 2 points *below* the baseline in all three seeds. Hand-coded counter input slightly hurts.
- Arm 5a, with perfect information about the hidden hand and prizes, isn't stronger. So a better belief
  module can't help here either. In this mirror, with the same 60 cards on both sides, the public board
  state seems to carry almost everything the policy can use.
- Every final wins 99.9-100% against random and loses under 0.1% of those games to deck-out.

## During training

The same pairing at iterations 600 and 1000 (1000 games per pairing; mean over the arm 1 seeds):

| Run | 600 | 1000 | 2000 |
|---|---|---|---|
| arm1-ptr-s0 / s1 / s2 | 48.3 / 42.4 / 59.3% | 56.2 / 47.3 / 46.5% | 49.4 / 51.5 / 49.2% |
| arm2-s0 / s1 / s2 | 52.5 / 45.2 / 45.8% | 56.7 / 46.9 / 47.8% | 49.6 / 52.7 / 52.2% |
| arm3-s0 / s1 / s2 | **72.3** / 48.3 / 44.0% | 55.8 / 54.3 / 50.3% | 51.5 / 48.7 / 51.6% |
| arm4-s0 / s1 / s2 | 46.8 / 47.6 / 52.3% | 51.0 / 54.6 / 50.0% | 46.8 / 48.6 / 47.5% |
| arm5a-s0 | **68.8%** | 55.1% | 48.6% |

- Mid-training differences are dominated by seed variance. Even the baseline's three seeds span 42-59% at
  iteration 600.
- Arm 3 seed 0 and arm 5a seed 0 (and arm 5b seed 0, below) had a large lead around iteration 600 that was
  gone by iteration 1000. Arm 3's seeds 1 and 2 didn't show it, so it is largely a seed-0 effect.
- At iteration 1000, all three arm 3 seeds are at or above 50% (mean 53.5% ± 7.1). That's a hint of faster
  learning, not a result.
- Matched comparisons against any single arm 1 seed are biased by where that seed is on its own curve:
  `arm1-ptr-s0` was weak around iteration 600 (deck-out phase) and fast around 1000. That's why this table
  averages over all three arm 1 seeds.
- Every arm goes through the deck-out phase of the earlier arm 1 runs, around iterations 300-700: the peak
  deck-out rate in the 200-game training evals is 2-9.5% across all runs. None of the arms avoids it.

## Belief quality

Binary cross-entropy of each predictor on the same labels (each run's own games, last 50 iterations).
Lower is better; a 50/50 guess scores 0.693, and the average rate of each fact about 0.44.

| Run | Learned | Counter with memory | Counter without memory |
|---|---|---|---|
| arm2-s0 / s1 / s2 (state only) | 0.382 / 0.377 / 0.379 | 0.396 / 0.390 / 0.394 | 0.409 / 0.405 / 0.407 |
| arm3-s0 / s1 / s2 (separate net, 32 events) | **0.371 / 0.376 / 0.377** | 0.393 / 0.398 / 0.397 | 0.408 / 0.411 / 0.411 |
| arm2-ev-s0 (shared head, 32 event tokens) | 0.374 | 0.396 | 0.408 |

- Every learned module ends below the card counter with memory. The counter is ahead early on, and the
  learned modules overtake it between iterations 250 and 500. Arm 3's separate net learns fastest.
- Most of the gain over a blind guess is bookkeeping (0.44 → about 0.39). Reading play adds about another
  0.02.
- The counter with memory (`belief.HandTracker`): a card the opponent moves face up into its hand stays
  known until it is seen leaving; a face-down move out of the hand clears the set. Checked against the
  replays' true hands, it never claimed a card the hand lacked (31,287 decisions of heuristic play, 45,743 of
  random play). Using it lowers the counter's BCE by 1.8% on `heuristic_v5` games and 3.2% on arm 1 games.

## Does the policy use the belief? (arm 3)

**Probes** (`scripts/analysis/probe.py`): `arm3-s0` against itself with the probed side's belief input
replaced, 2000 seeded games per probe.

| Belief input of the probed side | Iteration 600 | Iteration 2000 |
|---|---|---|
| unchanged (control) | 50.0% | 50.0% |
| constant (the net's average prediction) | 49.6% | 50.1% |
| card counter | 49.9% | 49.3% |
| **oracle (the true facts)** | 50.2% | 50.4% |
| shuffled (another position's prediction) | 49.5% | 49.1% |

The policy plays the same with any belief input, even the truth.

**Moves and values** (40 self-play games, about 7,700 decisions):

| | Iteration 600 | Iteration 2000 |
|---|---|---|
| greedy move changes when the input is constant / shuffled | 0.5% / 0.6% | 1.5% / 2.3% |
| value MSE against the result: real / constant / shuffled input | 0.670 / 0.684 / 0.692 | 0.640 / 0.689 / 0.698 |

The value head leans on the belief: without it, its predictions are 7-9% worse at the final checkpoint.
The policy barely does.

**What the changed moves are worth** (`scripts/analysis/branch.py`, final checkpoint, 1000 self-play
games). Every decision is also made with a constant belief input, and 3,144 of 209,416 (1.50%) come out
differently. For each of those, the seeded game is replayed to that decision, and both moves are played out
to the end by the unchanged agent on both seats. (Replaying the real move reproduced the game every time.)
The belief-informed move wins 53.4%, the constant-belief move 53.0%: **+0.4 ± 1.3 points**. Most of the
changes are sequencing within a turn, for example ability before or after attack. No prompt type differs
from zero. Neither do the decisions the critic rates as high-stakes: in the top quarter by its value gap,
the difference is −0.1 ± 2.9. The critic's preferred move matches the playout's in only 50.0% of the 454
branches where the outcome differs. Rows are in `branch_arm3-s0.json`.

## The oracle arms (5a, 5b)

Arm 5a's final checkpoint scores 48.1 / 48.0 / 49.6% against the three arm 1 seeds (2000 games each,
`scripts/analysis/h2h_pg.py`). Perfect knowledge of the opponent's hand and prizes is worth nothing at
convergence.

Arm 5b (the true facts in the value head only) is still training. It's at iteration 1400 of seed 0, and
seeds 1 and 2 are running; its results will be added here. So far, seed 0 against `arm1-ptr-s0` at matched
iterations (2000 games each) has scored 63.8% (400), 71.7% (600), 61.8% (800), 51.8% (1000), 53.4% (1200)
and 53.9% (1400). That's the same early rise and fade as arm 3 seed 0 and arm 5a seed 0. Its policy never
sees the true facts, so if seeds 1 and 2 show the same early rise, the early speed-up comes through the
critic.

## Event history in the policy

Before arms 3 and 4, history went into the policy itself: the last 32 public events as extra tokens
(`--events 32`). See [`arm1-ev-s0`](../arm1-ev-s0/README.md) and [`arm2-ev-s0`](../arm2-ev-s0/README.md):

- Arm 1 with history lost to arm 1 without it: 36.8% at matched iteration 1000, 43.0% final against final.
  Blanking its history moved it by only a few points (51-54%). The tokens diluted the state without being
  used.
- The belief loss on top (arm 2 with history) beat arm 1 with history at every matched iteration from
  1100 on (56-66%), but still lost to arm 1 without history (43-46%).
- So later arms keep the policy state-only and give the history to the belief module.

## Choosing λ

Pilots with the state-only shared head (memoryless counter as the bar), seed 0, 300 iterations each:

| λ (`--belief-coef`) | vs `heuristic_v5` at 300 (5-eval mean) | belief BCE at 300 (counter) |
|---|---|---|
| (arm 1) | 49.3% | |
| 0.1 | 46.1% | 0.423 (0.415) |
| 0.3 | 49.4% | 0.413 (0.409) |
| 1.0 | 47.5% | 0.407 (0.410) |

None of the weights cost win rate, and only at λ = 1.0 did the head beat the counter, so arms 2 and 3 use
1.0.

## Caveats

- **Platforms.** `arm1-ptr-s0`, `arm2-s0`, `arm5a-s0`, `arm1-ev-s0` and `arm2-ev-s0` trained on the Mac
  (MPS, bf16). The rest trained on Explorer GPUs in fp32 (P100, A100, T4); `arm5b-s0` switched from the Mac
  to a P100 at iteration 1190. Games are bit-identical between the two builds (every observation of 20 games
  hashes the same); only the update arithmetic differs. Each arm has seeds on both platforms.
- **Worker split.** Explorer runs mostly used 24 workers x 16 games, the Mac runs 16 x 24: the same 384
  games per iteration, but different random streams. `arm3-s0` switched at iteration 788, and its
  `config.json` doesn't record it.
- **Interruptions.** `arm3-s1` was cancelled twice by the cluster (no reason logged), and `arm3-s2` was
  moved once off a node whose CPUs ran games 10x too slowly. Each time the run resumed from `latest.pt`.
- **Single seeds.** Arm 5a has one seed, and arm 5b's three are still running.
- **The heuristic doesn't separate strong agents.** Every final scores 86-89% against it. The head-to-head
  matrix is the measure here.

## Reproducing

```sh
uv run python scripts/analysis/matrix.py 16 matrix.json arm1-ptr-s0 arm1-ptr-s1 arm1-ptr-s2 arm2-s0 ...   # needs runs/<run>/pool/
uv run python scripts/analysis/probe.py results/arm3-s0/final.pt 2000 32
uv run python scripts/analysis/branch.py results/arm3-s0/final.pt 1000 16 branch.json
uv run python scripts/analysis/h2h_pg.py results/arm5a-s0/final.pt results/arm1-ptr-s1/final.pt 2000 8
```

`matrix.json` holds every pairing's score, game count and deck-out rate.
