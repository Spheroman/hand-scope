# arm5a-s0

Arm 5a: the true facts (opponent's hand and prizes) fed into the policy net's global token; an upper bound, plays only through play_games. Seed 0, 2000 iterations; part of the [belief study](../belief-study/README.md).

`scripts/train.py --run runs/arm5a-s0 --seed 0 --iterations 2000 --belief oracle`

- Trained on the M5 Pro MacBook (16 workers x 24 games, learner on MPS, bf16 autocast).
- 78,486,971 recorded decisions, 768,000 training games, 0 skipped minibatches.

## Checks

Seeded, seat-alternated games (`scripts/analysis/matrix.py`). Head to head against each arm 1 seed at the same iteration (1000 games at 600 and 1000, 2000 at 2000); finals against the heuristic and random (2000 games).

| Iteration | vs arm1-ptr-s0 | vs arm1-ptr-s1 | vs arm1-ptr-s2 | Mean |
|---|---|---|---|---|
| 600 | 70.5% | 75.1% | 60.8% | **68.8%** |
| 1000 | 52.0% | 57.1% | 56.1% | **55.1%** |
| 2000 | 48.1% | 48.0% | 49.6% | **48.6%** |

Final: 85.9% against `heuristic_v5`, 100.0% against random (0.00% of games lost by deck-out).

## Files

- `final.pt`: weights after iteration 2000 (`pool/it02000.pt`). Plays only through `play_games` (`scripts/analysis/h2h_pg.py`), which supplies the true facts.
- `metrics.jsonl`: one row per iteration plus one per training eval (200 greedy games against random and `heuristic_v5`, every 10 iterations).
- `config.json`: the training configuration.
