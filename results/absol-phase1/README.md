# Absol mirror, Phase 1: is there hand information worth learning?

Phase 1 of `docs/plan-search-distillation.md`. The Mega Absol Box mirror (`HAND_SCOPE_DECK=absol`) was chosen
because it has little card selection, and Claw of Darkness reveals the opponent's hand (`results/absol-mirror/`). The
question is whether the opponent's hidden hand is worth anything there, and whether our agents use it.

**Verdict: go.** The hand carries real value for a search, and strongly predicts the opponent's play. Public
estimates (the card counter) recover only 15–30% of it. Every PPO policy ignores it, even when given the true
hand directly into every option token.

## PPO arms (2000 iterations, seed 0, `matrix_all.txt`)

1000 games per pairing; ± is about 3 points.

| arm | vs heuristic_absol | mean vs the other arms |
|---|---|---|
| 1, no belief | 66.3% | 49.2% |
| 2, aux belief head | 75.4% | 51.1% |
| 3, belief net | 74.4% | 51.8% |
| 4, card counter | 74.4% | 51.6% |
| 5, oracle (true facts as input) | 69.0% | 46.2% |

- **Arms 1–4 are within noise of each other head to head** (47–50%).
- **The three belief arms beat the heuristic about 8–9 points more often than arm 1.**
- **Arm 5 loses to arms 2 (44.6%) and 3 (43.5%).**
- **Arm 5 ignores its oracle** (`probe_arm5.txt`, 2000 games per row). Constant, counter or shuffled facts change 0.8–1.6% of its greedy moves and no win rate, whether against itself or against the heuristic.
- **Caveat:** these are single seeds. In Dragapult, arm 1's own seeds spanned 42–59% against each other.

## Search with the true hand vs uniform guesses (`search_winrates.txt`)

Arm 1 searching (top 3, gate 2, common random numbers, K = 4) against its plain policy. The same 10,000 seeded
games per variant, with own-deck deals paired between the guess modes.

| | true hand | uniform | paired true − uniform |
|---|---|---|---|
| one-ply | 64.4% | 59.1% | **+5.4 ± 1.0** |
| two-ply (reply 3) | 63.8% | 59.4% | +4.4 ± 1.0 |

In Dragapult the same comparison was +0.2 (one-ply) and +2.0 ± 2 (two-ply).

## Decision quality (`decision_quality_summary.json`)

6,111 arm 1 positions. Regret is measured against each option's value from 48 independent true-world rollouts. `true2` is a replicate
true-hand search with other seeds: the noise floor. SEs are clustered by game.

| guess | regret gap vs true, 48 worlds | regret gap vs true, K = 4 |
|---|---|---|
| true2 (floor) | −0.0001 ± 0.0002 | −0.0001 ± 0.0003 |
| uniform | **+0.0070 ± 0.0006** | **+0.0076 ± 0.0007** |
| counter | +0.0047 ± 0.0004 | +0.0054 ± 0.0007 |

- **Regret by who picks:**

  | who picks | regret |
  |---|---|
  | the policy alone | 0.0365 |
  | K = 4 search, uniform guesses | 0.0198 |
  | K = 4 search, true hand | 0.0122 |

- **The counter recovers about 30% of the gap.**
- **In Dragapult** the gap was 0.0026 at 48 worlds, and not detectable at K = 4.

## Diagnostics (`results/absol-diag/`, `results/absol-opttok/`)

- **Value head of arm 5:** a constant oracle input raises value MSE by +0.019 [0.016, 0.022], about 2.7%. The effect is largest early in the game. So the value head uses the facts a little; the policy does not.
- **Next-action prediction from the observer's own view** (no access to the actor's options; arm 1 labels):

  | target | public | + true hand/prizes | + counter | + shuffled |
  |---|---|---|---|---|
  | next card played (27 classes), accuracy | 58.3% | **81.8%** | 62.4% | 57.1% |
  | action category (10), accuracy | 55.4% | **80.0%** | 59.4% | 53.6% |
  | next turn's plays, average precision | 0.39 | **0.85** | 0.52 | 0.37 |

  Heuristic labels and a raw-feature scorer give the same picture. 75% of the cards played in a turn were
  already in hand at its start. An earlier version that let the predictor see the actor's option list showed
  no gain: the options name the playable part of the hand.
- **Belief into every option token** (`--belief-to-options`, arm 5 with and without it, 1000 iterations, one seed): the flag doubles the share of moves a fake input changes (2–4% vs 1–2%). Neither run loses win rate to a constant, counter or shuffled input. The architecture isn't the bottleneck.

## Reading

- **The information is there, and it is valuable:**
  - in prediction: about +24 points of next-action accuracy;
  - in search: +5.4 points of win rate, and about 12 SE of regret.
- **Public estimates capture a fraction of it:** the counter recovers 15–30%.
- **Self-play PPO doesn't find the moves whose value depends on it:** not with learned beliefs, and not with the true hand, even with a direct path to every option.

Phase 2 tests whether a policy learns those moves from a search that sees the hand.

## Reproducing

```
export HAND_SCOPE_DECK=absol CABT_LIB=build/libcg.dylib
python scripts/analysis/absol_matrix.py 1000 14 OUT.json arm1=... arm5=... --baseline heuristic_absol
python scripts/analysis/decision_quality.py arm1.pt - 400 4 12 OUT.json
sbatch scripts/explorer/search_eval_array.sh   # then: python3 scripts/analysis/search_eval_paired.py
PROBE_OPP=heuristic_absol python scripts/analysis/probe_oracle.py arm5.pt 2000 16 same constant counter
```
