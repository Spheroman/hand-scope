# Lookahead search: does knowing the opponent's hand help a searching agent?

The policy heads of arms 1–5 ignore their belief inputs (see `results/belief-study/`). Lookahead
is where a guess about the opponent's hand should pay: a search has to deal the hidden cards to
play the future out. `SearchAgent` (`src/hand_scope/rl/search.py`) searches each main-phase
decision with the engine's determinized search, and the guess modes give the value of
information directly:

| mode | the opponent's hidden hand and prizes in each world |
|---|---|
| true | the real ones (an upper bound; decks still shuffled) |
| uniform | the unseen cards dealt uniformly |
| counter | as uniform, but cards the public log put in their hand stay there (`HandTracker`) |
| belief | dealt with weights from arm 3's belief net |

Each searched decision deals K = 4 worlds. Every candidate option is played out for the rest of
the turn and the opponent's next turn, with the model's greedy policy for both players, and is
scored by the model's value head at the start of our next turn. All numbers are the searching
model against its own plain greedy policy, in seeded games with seats alternated
(`scripts/analysis/search_eval.py`). ± is a 95% interval.

## Round 1: plain search loses (400 games each, Explorer)

The search took the option with the best mean over the worlds.

| model, guess | win rate |
|---|---|
| arm 1, true | 46.5% ± 4.9 |
| arm 1, uniform | 42.8% ± 4.8 |
| arm 1, counter | 40.5% ± 4.8 |
| arm 1, belief | 40.5% ± 4.8 |
| arm 3, uniform | 36.2% ± 4.7 |
| arm 3, belief | 39.8% ± 4.8 |

The argmax over 5–10 noisy means picks the luckiest option, so even the real hand loses.

## Rounds 2 and 3: luck fixes (1000 games each)

* **top 3**: search only the policy's three best options.
* **gate**: keep the policy's move unless the best option beats it by more than 2 standard errors
  of the paired (same-world) difference.
* **common random numbers**:
  * Round 2: the coins only. Each world's flips are answered from one sequence, with the engine's manual coins.
  * Round 3: every random draw. On the native build, each rollout takes its shuffles, coins and random picks from its own copy of the world's stream (`HsStreamSet` / `HsStreamTake` / `HsSearchDeviceRand` in `scripts/engine_native.h`). The options of a world then see the same luck, and a lookahead is exactly repeatable.

| model, guess, fixes | round 2 (coins only) | round 3 (all draws) |
|---|---|---|
| arm 1, uniform, all | 57.6% ± 3.1 | 58.9% ± 3.1 |
| arm 1, true, all | 61.1% ± 3.0 | 59.1% ± 3.1 |
| arm 1, counter, all | 59.0% ± 3.0 | 58.7% ± 3.0 |
| arm 1, belief, all | 57.6% ± 3.1 (960) | 56.2% ± 3.0 |
| arm 1, uniform, top 3 + gate | 54.8% ± 3.1 | 59.4% ± 3.1 |
| arm 1, uniform, common numbers only | 39.1% ± 3.0 | 39.2% ± 3.0 |
| arm 3, uniform, all | — | 56.9% ± 3.1 |
| arm 3, belief, all | — | 59.9% ± 3.0 |

* **The gate and top 3 make search work: about +9 points over the policy.** Common random numbers on their own don't help, and they add nothing on top of the gate.
* **The value of information is about zero at one-turn depth.**
  * Arm 1: true vs uniform is +0.2 in round 3, and +1.9 ± about 3 pooled over rounds 2 and 3.
  * Arm 3 with its own belief is 3 points over uniform, within the noise.
* **A likely reason:** the opponent's turn is a single greedy line, so their hand only changes which reply gets played. A strong player's account (below) gives the deeper one.

## Why the hand may not matter in this mirror

Asked how much hand knowledge matters in the Dragapult mirror, a strong player answered that it matters less the more card selection a deck has. Dragapult has a lot: its hand turns over every turn, so the hand says little about next turn's options. Exceptions are the early game and the endgame, for example knowing what a Crispin searched before using Crushing Hammer and Special Red Card. The hand-written checks agree (`scripts/analysis/oracle_heuristic.py`, 20,000 games each):

* **No oracle rule beats heuristic_v5.** The rules tried cover damage counters, disruption, Crushing Hammer, and playing around Boss's Orders with Fezandipiti ex / Meowth ex.
* **The Boss's Orders rules almost never fire.** Holding the 2-prize exes back while none is in play changes 0.04–0.10 moves per game with the oracle, and wins 50.1% against a 50.1% control.
* **Never playing them costs 2.2 points.** That is what their abilities are worth.

`oracle_heuristic_fez_meowth.txt` has the grid; `scripts/analysis/boss_stats.py` has the Boss's Orders usage. About 14% of games end on a gusted knockout of Meowth ex or Fezandipiti ex.

## Speed

Search time per game, per worker:

| step | time |
|---|---|
| sequential rollouts, JSON | 148 s on an Explorer node |
| batched rollouts | 46 s |
| native encodings and streams, on an M-series Mac | ~5 s |

A 1000-game evaluation takes about 5 minutes on 16 workers.

## Next (in progress)

* **Decision quality** (`scripts/analysis/decision_quality.py`):
  * Each candidate option's true-world value comes from 48 rollouts.
  * Each guess mode is then scored by its regret, both with 48 worlds (the information's worth) and with the 4-world gated search.
* **Two-ply** (`SearchAgent(reply=3)`): branch over the opponent's three best replies and score the line by the worst for us.
* **A matchup where the hand matters:** see `scripts/analysis/mirror_candidates.py`.
