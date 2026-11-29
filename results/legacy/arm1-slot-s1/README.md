# Arm 1, seed 1

> **Superseded: not the arm 1 baseline.** This run uses the old slot-embedding model (`"pointer": false`,
> from before PR #4). The arm 1 baseline for every comparison in the belief study and later is
> [`arm1-ptr-s0`](../../arm1-ptr-s0/README.md) / `arm1-ptr-s1` / `arm1-ptr-s2`. Every newer arm uses the pointer model,
> so playing one against this run measures the pointer change (the pointer arm 1 beats it 62%), not the arm.
> Renamed from `results/arm1-sN` and moved to `results/legacy/` on 2026-11-20 (seed 2 was removed);
> `config.json` still records the original run name.

PPO self-play, no belief module (`scripts/train.py --run runs/arm1-s1 --seed 1 --iterations 2000`,
default settings; `config.json` matches [arm1-slot-s0](../arm1-slot-s0/README.md) except for the run name and seed).

- 2000 iterations, 78,715,983 recorded decisions, 768,000 training games.
- Nov 1 10:29 to 20:03 PST: about 5.2 h of training on one M5 Pro MacBook (16 rollout workers, learner on
  MPS), with the source-built engine, so all games are seeded. The rest of the 9.5 h is a manual pause
  (14:54 to 17:22, during iteration 1633, whose `update_s` includes it), the Mac asleep with its lid closed
  (18:16 to 19:57, around iteration 1955; not visible in the timings), and the crash below.
- **NaN crash at iteration 1359.** That iteration collected 40,961 = 10 × 4096 + 1 decisions. The last
  minibatch held one sample, its advantage std was NaN, and the update turned every weight into NaN. Fixed in
  da0e34d (one-sample minibatches are skipped; any non-finite loss skips its step, counted as
  `skipped_minibatches`, which stayed 0 for the rest of the run). The run was resumed from the clean
  `pool/it01350.pt` snapshot with a fresh Adam state, because snapshots don't store the optimizer. The
  metrics rows of the crashed iterations 1351–1360 were removed from `metrics.jsonl`.

## Files

- `final.pt`: weights after iteration 2000 (model only). Play it with
  `uv run python scripts/arena.py ppo:results/legacy/arm1-slot-s1/final.pt heuristic_v5 random`.
- `metrics.jsonl`: one row per iteration plus one row per training eval (200 greedy games each against
  random and `heuristic_v5`, every 10 iterations, including `deckout/*` rates).
- `config.json`: training configuration.

## 2000-game checks

Pool snapshots played 2000 seeded, seat-alternated games (`scripts/competency.py`, base seed 0, the same
games as `scripts/arena.py`) against each opponent. Win rates have 95% Wilson intervals of about ±2 points.
Deck-out is the share of games lost with an empty deck against random; the check fails above 1%. Against
`heuristic_v5`, deck-out losses stayed at 0.0–0.2%.

| Iteration | vs `heuristic_v5` | vs random | Deck-out vs random | Seed 0 vs `heuristic_v5` |
|---|---|---|---|---|
| 100 | 21.6% | 99.6% | 0.1% | |
| 200 | 36.4% | 99.5% | 0.4% | |
| 300 | 42.3% | 99.9% | 0.1% | 50.7% |
| 400 | 46.7% | 99.1% | 0.8% | 52.8% |
| 500 | 51.8% | 96.1% | 3.8% (fail) | 53.3% |
| 600 | 53.3% | 98.6% | 1.3% (fail) | 63.7% |
| 700 | 63.1% | 99.8% | 0.1% | 71.0% |
| 800 | 72.5% | 99.9% | 0.1% | 74.8% |
| 900 | 72.9% | 99.8% | 0.1% | 75.1% |
| 1000 | 76.1% | 99.4% | 0.5% | 77.1% |
| 1100 | 72.9% | 99.9% | 0.1% | 76.1% |
| 1200 | 77.0% | 99.4% | 0.5% | 79.3% |
| 1300 | 77.8% | 99.95% | 0.1% | 77.5% |
| 1400 | 80.0% | 99.9% | 0.1% | 79.9% |
| 1500 | 80.7% | 99.9% | 0.1% | 80.8% |
| 1600 | 79.2% | 99.8% | 0.1% | 79.7% |
| 1700 | 81.0% | 100.0% | 0.0% | 82.2% |
| 1800 | 81.8% | 99.9% | 0.1% | 81.8% |
| 1900 | 82.6% | 99.9% | 0.1% | 81.5% |
| 2000 | **84.5%** | **99.8%** | **0.1%** | 82.6% |

## Notes

- Plan targets for arm 1 (at least 95% against random, at least 70% against the heuristic) are met from
  iteration 800.
- Seed 1 followed seed 0's curve about 100 iterations behind until roughly iteration 800 (a long stretch near
  50% against the heuristic, then a quick rise), and from iteration 1300 on the two seeds are within noise
  of each other. Final checkpoints: 84.5% (CI ≈ 82.8–86.0%) against 82.6% for seed 0, intervals overlapping.
- The deck-out weakness came back at the same stage as in seed 0 (iterations 400–600, while the policy sat
  near 50% against the heuristic) and cleared once it got stronger. Two seeds showing it at the same point
  make it a property of the recipe: self-play games end on prizes long before decks run out, so the
  policy gets no signal to conserve its deck. A traced loss from iteration 1500 (game 169 of the check):
  the policy used every draw and search effect each turn (deck 46 → 0 in 11 turns) while dealing little
  damage, and decked out with 3 prizes taken against a random opponent that took none.
