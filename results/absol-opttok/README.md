# Belief into the option tokens (plan Phase 1, diagnostic 3), Absol mirror

**Question.** The oracle arm (5a, `--belief oracle`) ignores its input: a constant input changes about 1% of its
greedy moves and no win rate. One explanation is the architecture. The belief is added only to the global
token. The value head reads that token directly, but the option logits are scored on option tokens and
see the belief only by attending to the global token. Does a direct path to the options make the
policy depend on the oracle?

**Change.** `ModelConfig.belief_to_options` (`--belief-to-options`, default off; only for `net`, `counter`
and `oracle`). The belief vector goes through its own `Linear(N_BELIEF, d)` and is added to every option
token before the encoder, alongside the existing global-token projection. With it, the belief sits in each
option's own residual stream, so every layer's per-token feed-forward can combine it with that
option's features, with no attention step in between, and the policy head reads the result. Old configs load with
the flag off and have the same state dict. A flag model whose new projection is zero gives the old outputs
exactly (`tests/test_belief.py`).

**Runs.** Both runs use `--pointer --belief oracle`, seed 0, and the defaults otherwise (16 workers x 24 games). They trained
for 1000 iterations on Explorer `courses-gpu` (P100), first to 500 and then resumed to 1000:
- `absol-arm5-opttok-s0`: with the flag.
- `absol-arm5-base-s0`: without it, a replicate of `absol-arm5-s0` (the original arm 5a run, in `~/hand-scope-absol`).

Self-play is not deterministic, so the two runs without the flag (`base` and the original) show how much
same-settings replicates differ.

## Eval vs `heuristic_absol` (200 games every 10 iterations, mean per 100-iteration block; `evals_heuristic.txt`)

| iterations | base (no flag) | opttok (flag) | original arm 5a (no flag) |
|---|---|---|---|
| 1-100 | 1.2% | 0.4% | 0.4% |
| 101-200 | 3.8% | 2.9% | 3.4% |
| 201-300 | 6.3% | 5.8% | 9.8% |
| 301-400 | 10.0% | 10.4% | 14.6% |
| 401-500 | 12.1% | 13.4% | 8.3% |
| 501-600 | 15.3% | 31.1% | 13.0% |
| 601-700 | 29.8% | 44.5% | 27.7% |
| 701-800 | 38.6% | 48.9% | 44.5% |
| 801-900 | 50.4% | 51.5% | 53.2% |
| 901-1000 | 59.6% | 53.3% | 54.5% |

The flag run took off about 100 iterations earlier (501-800), then fell back to the same level. The two
no-flag replicates also differ by up to 6 points in a block. One seed per arm cannot separate the flag run's lead from
seed noise. Against `random_absol` all three runs are at 97-100% from iteration 300 on (`evals_random.txt`).

## Oracle probe (`scripts/analysis/probe_oracle.py`, 2000 seeded games per mode, greedy)

The probed side is the same checkpoint with the true facts replaced. "Changed" is the share of its greedy
choices that differ from the true-input choice. Win rates are for the probed side, against the unchanged
checkpoint (50% = no effect) or against `heuristic_absol` (compare with `same`).

| checkpoint | changed: constant / counter / shuffled | vs self: constant / counter / shuffled | vs heuristic: same -> constant / counter / shuffled |
|---|---|---|---|
| base it 500 | 0.8% / 0.8% / 1.0% | 49.4 / 50.4 / 49.9 | 7.3 -> 7.4 / 7.4 / 7.2 |
| opttok it 500 | 3.2% / 2.7% / 4.0% | 52.1 / 51.0 / 49.5 | 16.0 -> 15.8 / 15.8 / 16.4 |
| original it 500 | 3.2% / 2.4% / 4.1% | 50.3 / 50.0 / 50.3 | 4.4 -> 4.8 / 4.9 / 4.7 |
| base it 1000 | 1.8% / 1.6% / 2.0% | 48.9 / 48.1 / 48.9 | 55.3 -> 55.6 / 54.7 / 55.0 |
| opttok it 1000 | 4.0% / 2.2% / 4.3% | 47.9 / 49.0 / 48.3 | 54.6 -> 55.0 / 53.8 / 54.5 |
| original it 1000 | 1.8% / 1.2% / 2.3% | 50.0 / 50.0 / 50.2 | 54.2 -> 53.4 / 53.4 / 53.9 |

The 95% Wilson half-width is about 2.2 points at n=2000. Full output is in the `probe_*.txt` files. The
"changed" shares vs heuristic (other positions) are in the text files and look the same.

## Verdict

The hypothesis does not hold, at least at 1000 iterations with one seed.
- **Changed moves.** With the flag, the policy changes about twice as many greedy moves under a fake input (2-4%) as the
  rerun without it (1-2%). That is within the spread between the two no-flag replicates: the original run
  changed 3-4% at iteration 500.
- **Win rate.** No replacement costs the flag model a measurable win rate, against the heuristic (within
  1 point) or against itself. The worst case, constant vs self, is 47.9% [45.7, 50.0], borderline; the
  no-flag rerun shows 48.1% for counter.
- **Training.** The policy still learns to play without the facts when they reach the option tokens directly.

The global-token bottleneck is not why arm 5a ignores the oracle. More likely, at this training
budget PPO does not find moves whose value depends on the opponent's hand, so the input has nothing to change.

A side note: both projections do train. Relative to their initial weights, `belief_opt` moved 0.38 and
`belief_in` 0.43, about as much as `opt_in` (0.30) did by iteration 500. So "ignored" means "no
effect on the argmax", not "dead weights".
