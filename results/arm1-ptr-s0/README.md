# Arm 1, pointer model, seed 0

PPO self-play, no belief module, with the position-free model from PR #4 (`--pointer`, now the default):
`scripts/train.py --run runs/arm1-ptr-s0 --seed 0 --iterations 2000`, default settings. `config.json` is the
same as [arm1-slot-s0](../legacy/arm1-slot-s0/README.md)'s except for the run name and `"pointer": true`, so the two runs differ
only in the model. This is the new arm 1 baseline.

- 2000 iterations, 75,045,747 recorded decisions, 768,000 training games.
- Nov 12 11:02 to 16:19 PST: 5.3 h on one M5 Pro MacBook (16 rollout workers, learner on MPS), with the
  source-built engine, so all games are seeded. No crashes, no resumes, `skipped_minibatches` 0 throughout.
  About 7 s per iteration early on, rising to about 9 s as games got longer (as in seeds 0 and 1). From about
  iteration 1720 to 1990 the Mac ran in low power mode (its 50 W charger couldn't keep up), at about 20 s per
  iteration; this changes only the timings.

## Files

- `final.pt`: weights after iteration 2000 (model only; a copy of `pool/it02000.pt`). Play it with
  `uv run python scripts/arena.py ppo:results/arm1-ptr-s0/final.pt heuristic_v5 random`.
- `metrics.jsonl`: one row per iteration plus one row per training eval (200 greedy games each against
  random and `heuristic_v5`, every 10 iterations, including `deckout/*` rates).
- `config.json`: training configuration.

## 2000-game checks

Pool snapshots played 2000 seeded, seat-alternated games (`scripts/competency.py`, base seed 0, the same games
as `scripts/arena.py`) against each opponent. Win rates have 95% Wilson intervals of about ±2 points. Deck-out
is the share of games lost with an empty deck against random; the check fails above 1%. Against
`heuristic_v5`, deck-out losses stayed at 0.0–0.4%. The seed 0 and seed 1 columns are the same check from
their READMEs. The last column is head-to-head against seed 0's final checkpoint
(`arena.py ppo:runs/arm1-ptr-s0/pool/itNNNNN.pt ppo:results/legacy/arm1-slot-s0/final.pt --games 2000`).

| Iteration | vs `heuristic_v5` | vs random | Deck-out vs random | Seed 0 vs `heuristic_v5` | Seed 1 vs `heuristic_v5` | vs seed 0 final |
|---|---|---|---|---|---|---|
| 100 | 23.9% | 99.7% | 0.1% | | 21.6% | |
| 200 | 41.8% | 99.7% | 0.2% | | 36.4% | |
| 300 | 47.2% | 97.5% | 2.5% (fail) | 50.7% | 42.3% | |
| 400 | 52.8% | 93.0% | 7.0% (fail) | 52.8% | 46.7% | |
| 500 | 55.5% | 94.5% | 5.5% (fail) | 53.3% | 51.8% | |
| 600 | 61.5% | 94.5% | 5.5% (fail) | 63.7% | 53.3% | |
| 700 | 64.5% | 99.2% | 0.8% | 71.0% | 63.1% | |
| 800 | 71.5% | 100.0% | 0.0% | 74.8% | 72.5% | |
| 900 | 77.8% | 100.0% | 0.0% | 75.1% | 72.9% | |
| 1000 | 81.5% | 99.8% | 0.1% | 77.1% | 76.1% | 40.3% |
| 1100 | 81.1% | 99.7% | 0.3% | 76.1% | 72.9% | 43.2% |
| 1200 | 81.3% | 99.9% | 0.1% | 79.3% | 77.0% | 45.7% |
| 1300 | 82.5% | 99.6% | 0.4% | 77.5% | 77.8% | 47.9% |
| 1400 | 82.8% | 99.9% | 0.1% | 79.9% | 80.0% | 50.7% |
| 1500 | 83.9% | 99.8% | 0.1% | 80.8% | 80.7% | 50.1% |
| 1600 | 84.8% | 99.9% | 0.1% | 79.7% | 79.2% | 51.4% |
| 1700 | 86.9% | 99.9% | 0.0% | 82.2% | 81.0% | 54.5% |
| 1800 | 85.5% | 99.9% | 0.1% | 81.8% | 81.8% | 57.9% |
| 1900 | 86.8% | 100.0% | 0.1% | 81.5% | 82.6% | 59.8% |
| 2000 | **87.2%** | **100.0%** | **0.0%** | 82.6% | 84.5% | **62.0%** |

## Final checkpoints head to head

2000 seeded, seat-alternated games per pairing (`arena.py` with all three finals):

| | Win rate | 95% interval |
|---|---|---|
| this run vs seed 0 final | **62.0%** | 59.9–64.1% |
| this run vs seed 1 final | **53.4%** | 51.3–55.6% |
| seed 0 final vs seed 1 final | 45.0% | 42.8–47.1% |

## Notes

- **Stronger than both slot-embedding finals, by a margin that depends on the seed.** It beats seed 1, the
  stronger old seed, 53–47 (interval clear of 50%), and seed 0 62–38. Seed 1 itself beats seed 0 55–45, so
  part of the 62% is seed 0 being the weaker old seed. With one pointer seed against two old ones, call this
  "at least as good, probably better", not a measured effect size.
- **Against the heuristic** it leads both old seeds at every check from iteration 900 on, by 2–6 points, and
  ends at 87.2% against 82.6% and 84.5%. The heuristic separates strong agents poorly, though: iteration 1000
  is already level with seed 0's final against it (81.5% vs 82.6%), yet loses to it 40–60 head to head.
  Head-to-head play is the better measure from here on.
- **Plan targets for arm 1** (at least 95% against random, at least 70% against the heuristic) are met from
  iteration 800, as in seed 1.
- **Deck-out weakness** came back at the same stage as in seeds 0 and 1 (iterations 300–600, while the policy
  sat near 50% against the heuristic), a little stronger (up to 7.0%), and cleared by iteration 700.
- **Play style, final checkpoint vs the old finals** (400 seeded games each against `heuristic_v5`, read from
  recorded games). It gives up fewer prizes (2.26 per game, against 2.58 and 2.38) and has shorter games
  (12.3 turns, against 13.4 and 12.7). It uses Munkidori's ability more (2.7 per game, against 2.1) and
  evolves fewer Dragapult ex (1.3 per game, against 1.7). Its damage-counter placements knock out their
  target more often than seed 0's (42% of resolvable targets, against 36%), though less often than seed 1's
  (46%).
- **Munkidori targeting** (the reason for PR #4) is fixed. 2000 seeded games per final against `heuristic_v5`;
  the Munkidori that received each {D} is found by comparing the board before and after the attach:

  | {D} attached to Munkidori | this run | seed 0 final | seed 1 final | `heuristic_v5` |
  |---|---|---|---|---|
  | onto a Munkidori without {D} | 87.1% | 80.8% | 79.2% | 100% |
  | onto one that has {D} while another has none (wrong Munkidori) | **0.1%** (3 of 2535) | 4.5% | 4.9% | 0% |
  | onto one that has {D}, every Munkidori already has {D} (spare) | 12.7% | 14.7% | 15.9% | 0% |

  Giving the energy to the wrong Munkidori, the error the slot-embedding model could make because the attach
  option named its target only by slot, is gone. What remains is a spare {D} when every Munkidori already has
  one. That could be a hedge against Crushing Hammer, but there is little sign of it. These turns are no rarer
  once the opponent's three Hammers are all in its discard (29% of such turns, n=51, against 36% with Hammers
  left). And against the heuristic it rarely pays: a Hammer took a {D} off a Munkidori after a spare was added
  in only 2 of 2000 games. In 47% of the spares, a {R} or {P} in hand could have gone to a Dreepy, Drakloak or
  Dragapult ex that was missing that type, so the attachment for the turn was probably worth more there. Only
  6% of the games with a spare see a Munkidori attack later. The policy was trained against itself, not the
  heuristic, so a hedge aimed at self-play opponents can't be ruled out.
