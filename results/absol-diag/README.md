# Absol Phase 1 diagnostics: value-head probe (arm 5) and next-action prediction

Deck: Absol (`HAND_SCOPE_DECK=absol`). Checkpoints: iteration 2000 of runs/absol `arm1.pt` and `arm5.pt`.

## 1. Does arm 5's value head use the oracle input? (`scripts/analysis/value_probe_oracle.py`)

Positions come from 2000 seeded arm 5 self-play games and 2000 arm 5 vs arm 1 games (sampled moves,
seat-alternated). Every decision with more than one choice is used, about 290k positions per set. The
value MSE is measured against the result from the mover's view (±1, no draws). The Brier score is
MSE / 4. Predicting 0 everywhere scores 1.0. 95% CIs bootstrap over games. "constant" is the facts'
mean and "shuffled" is another position's facts, both taken from 40 warm-up games outside the probe seeds.

| set | true | constant | shuffled | arm 1 | constant − true | shuffled − true |
|---|---|---|---|---|---|---|
| self-play | 0.684 [0.665, 0.704] | 0.703 | 0.714 | 0.713 | +0.019 [+0.016, +0.022] | +0.030 [+0.027, +0.033] |
| vs arm 1 | 0.717 [0.696, 0.737] | 0.736 | 0.747 | 0.753 | +0.019 [+0.017, +0.022] | +0.031 [+0.027, +0.034] |

By phase (self-play; the turn tertiles are ≤5, 6–11 and ≥12). constant − true: early +0.030
[+0.025, +0.035], mid +0.016 [+0.011, +0.020], late +0.009 [+0.005, +0.012]. The vs-arm-1 set gives
the same numbers. Arm 1's value head minus arm 5's with a constant input: +0.011 [+0.005, +0.017]
(self-play) and +0.017 [+0.010, +0.025] (vs arm 1). So arm 5's value head is better than arm 1's
even without the facts.

The value head does use the input, but modestly: a constant input costs 2.7% MSE and shuffled facts
4.3%. The Dragapult arm 3 figure was 7.7% (0.640 → 0.689). The cost is largest early in the game. The
policy barely uses the input (about 1% of greedy moves change, no win-rate change; see `probe_arm5.txt`
in the runs directory).

## 2. Next-action prediction (`scripts/analysis/next_action.py`)

The data is 2000 seeded arm 1 vs arm 1 games (sampled). There are 125,057 main-phase decisions with
at least two options, 7.9 options on average. The split is by game: 70/10/20 train/val/test, giving
25,176 test decisions. Each decision is predicted from the observer's view: the actor's encoding with
its own-hand, own-unseen, looking and selection-deck counts zeroed. The option list is kept.

The models are pointer-style MLP scorers (2×128) with a softmax over the options. They are identical
for every context and differ only in the context vector: (a) zeros, (b) the actor's true hand and prize
facts, (c) the observer's card counter with HandTracker, (s) shuffled facts (a noise control). Every
cell is the mean over 3 initialisation seeds. CIs are game-clustered bootstraps on the test decisions.

Reference points: uniform log-loss is 1.911. The actor's own policy on its full view (the true sampling
distribution, a ceiling) scores 0.409 [0.396, 0.422]. Arm 1's policy on the public view, zero-shot,
scores 0.454 [0.441, 0.468]. That puts a cap on what *all* private information is worth: about 0.045
nats per decision.

| scorer | (a) public | (b) + true facts | (c) + counter | (s) + shuffled |
|---|---|---|---|---|
| frozen arm 1 [h, option token]: log-loss | 0.4274 [0.4145, 0.4405] | 0.4300 | 0.4284 | 0.4313 |
| top-1 accuracy | 86.73% | 86.76% | 86.86% | 86.75% |
| Δ log-loss vs (a) | | +0.0026 [+0.0015, +0.0036] | +0.0009 [−0.0000, +0.0019] | +0.0039 [+0.0029, +0.0049] |
| Δ accuracy vs (a) | | +0.03 pt [−0.08, +0.13] | +0.12 pt [+0.03, +0.23] | +0.01 pt |
| raw one-hot features: log-loss | 0.8616 [0.8345, 0.8891] | 0.8585 | 0.8265 | 0.8930 |
| top-1 accuracy | 68.20% | 68.10% | 69.26% | 67.09% |
| Δ log-loss vs (a) | | −0.0031 [−0.0087, +0.0017] | −0.0350 [−0.0425, −0.0278] | +0.0314 [+0.0279, +0.0351] |

The true hand and prize facts do not make the opponent's next main-phase move more predictable. With
the frozen features they are slightly worse than zeros: the overfitting cost of 52 inputs, about the
size of the shuffled control's, minus at most about 0.001 nats of signal. The frozen public model is
already within 0.018 nats of the ceiling. The counter helps only the weak raw model, which suggests the
public deck bookkeeping it encodes is something the raw features lack, not hand information.

## 2b. Fair next-action prediction: no option list (`scripts/analysis/next_action_fair.py`)

The predictor never sees the actor's options or anything else only the actor sees. Its input is the
*observer's own* encoding at the actor's decision: the actor's observation with `yourIndex` flipped
to the observer, the observer's hand filled in from the engine, the actor's hand blanked, the looking
zone emptied, and a dummy selection with no options. On 143 positions this equals the encoding built
from the full-information frame.

Targets:
- **card:** the card type played from hand, or "no card from hand"; 27 classes.
- **category:** 10 coarse classes.
- **turn:** at the first main-phase decision of each turn (after the draw), the multi-hot set of card
  types that leave the hand that turn, played or attached; 26 labels.

Setup: 2000 seeded games per label policy. Arm 1 vs arm 1 (sampled) gives 128,079 decisions and
43,287 turns. heuristic_absol vs heuristic_absol gives 90,498 decisions and 23,131 turns. The split is
by game, 70/10/20. Each scorer is an MLP 2×128 over [features, context]. The predictions are an
ensemble of 3 init seeds, and the per-seed numbers are in the JSON. CIs are game-clustered bootstraps.
For `turn` the score is BCE plus micro average precision (200 resamples).

Test-set log-loss / accuracy (turn: BCE / AP). Columns: (a) public, (b) + true hand and prize facts,
(c) + counter, (s) + shuffled facts.

| labels | scorer | target | (a) | (b) | (c) | (s) |
|---|---|---|---|---|---|---|
| arm 1 | frozen | card | 1.391 / 58.3% | 0.489 / 81.8% | 1.236 / 62.4% | 1.441 / 57.1% |
| arm 1 | frozen | category | 1.180 / 55.4% | 0.549 / 80.0% | 1.086 / 59.4% | 1.233 / 53.6% |
| arm 1 | frozen | turn | 0.165 / 0.391 | 0.075 / 0.852 | 0.146 / 0.522 | 0.168 / 0.372 |
| arm 1 | raw | card | 1.321 / 59.2% | 0.497 / 81.8% | 1.229 / 62.3% | 1.333 / 58.9% |
| arm 1 | raw | category | 1.164 / 56.0% | 0.593 / 78.0% | 1.109 / 58.3% | 1.176 / 55.3% |
| arm 1 | raw | turn | 0.162 / 0.401 | 0.081 / 0.832 | 0.149 / 0.501 | 0.164 / 0.393 |
| heuristic | frozen | card | 1.225 / 61.2% | 0.335 / 88.1% | 1.093 / 65.0% | 1.287 / 59.4% |
| heuristic | frozen | category | 1.122 / 55.0% | 0.447 / 83.9% | 1.047 / 59.8% | 1.195 / 52.4% |
| heuristic | frozen | turn | 0.202 / 0.437 | 0.083 / 0.897 | 0.184 / 0.536 | 0.206 / 0.419 |
| heuristic | raw | card | 1.100 / 64.3% | 0.277 / 90.9% | 1.047 / 66.0% | 1.117 / 64.1% |
| heuristic | raw | category | 1.031 / 60.4% | 0.411 / 85.7% | 1.020 / 60.9% | 1.060 / 58.8% |
| heuristic | raw | turn | 0.199 / 0.452 | 0.089 / 0.884 | 0.188 / 0.520 | 0.201 / 0.443 |

The paired deltas with CIs, and the early (engine turn ≤ 4) vs later split, are in
`next_action_fair_{arm1,heuristic}.txt` / `.json`. Every b−a CI excludes 0 by a wide margin; for
example, frozen arm 1 card b−a is −0.902 [−0.920, −0.883]. The gain is similar early and later.

How much of a turn's play the starting hand could explain: 75.4% (arm 1) and 69.4% (heuristic) of
the cards leaving the hand in a turn already had a copy in hand at the turn's first main-phase
decision. The rest were drawn or searched during the turn.

Without the option list, the true hand carries a lot of signal about the opponent's next move. The
card counter recovers only a small part of it: about 15% of the card log-loss gap for arm 1. The
earlier null (2) was an artefact of the option list naming the playable hand.
