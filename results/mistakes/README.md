# The policy's human-flagged "mistakes": what are they worth?

A human player flagged the Dragapult lookahead bot's moves while playing it (`human_games/`, PR #17). Six
of the seven flags were decisions the search never sees: setup, switch-ins, promotions and damage-counter
targets. Several were confident habits: the policy benches Fezandipiti ex at setup with 99.9% probability.

`scripts/analysis/mistake_branch.py` tests four flagged kinds of decision on arm 1 (the pointer model, seeds 0
and 1). At the first such decision of each seeded game, it replays the game to that point and plays both the
policy's move and the human's alternative to the end, against the same agents. The opponent is either itself
or `heuristic_v5`, which gusts benched exes. `summary.txt` has the table (40 of 48 Explorer slices; about
5–6k games per seed and opponent; `scripts/explorer/mistake_array.sh`):

| decision | policy − alternative, seed 0 vs self / vs heuristic | seed 1 vs self / vs heuristic | games where the outcome differs |
|---|---|---|---|
| bench Fez / Meowth ex at setup | +0.5 / +0.4 | +0.1 / +0.5 | 1–4% |
| play Fez / Meowth ex in turns 1–2 | +2.0 / +1.2 | −0.7 / **+2.9 ± 1.7** | 10–29% |
| promote something other than Budew | +1.1 / −1.0 | +0.6 / +1.0 | 1–17% |
| first-choice damage target | **+1.4 ± 1.1** / +0.4 | +0.3 / −0.1 | 4–14% |

**None of the flagged moves costs measurable win rate** against these opponents, and some lean in the
policy's favour. Most rarely change the result at all: benching Fezandipiti ex at setup changes the outcome
of only 1–4% of games.

**So exploration (more epsilon) wouldn't help:** the alternatives aren't better.

**Opponent dependence:** the moves may be mistakes against a human who exploits them, but neither the self-play
opponents nor the heuristic punish them. That's the same pattern as the hand-information null.

**Policy confidence by prompt type** across arm 1's training (`scripts/analysis/confidence.py`; the mean
probability of the top option on fixed positions):

| prompt | it 0 | it 200 | it 600 | it 2000 |
|---|---|---|---|---|
| main phase | 0.16 | 0.75 | 0.78 | 0.73 |
| new Active | 0.29 | 0.78 | 0.87 | 0.87 |
| switch in | 0.27 | 0.75 | 0.81 | 0.90 |
| damage counters | 0.26 | 0.60 | 0.81 | 0.97 |

Sub-prompt habits become near-deterministic early, so the policy rarely tries the alternatives. Since the
alternatives aren't better here, that costs nothing measurable.
