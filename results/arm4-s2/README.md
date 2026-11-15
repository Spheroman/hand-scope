# arm4-s2

Arm 4: card counter with memory (HandTracker) fed into the policy net's global token. Seed 2, 2000 iterations; part of the [belief study](../belief-study/README.md).

`scripts/train.py --run runs/arm4-s2 --seed 2 --iterations 2000 --belief counter`

- Trained on an Explorer `gpu`-partition T4 (`d1025`), fp32, 24 workers x 16 games.
- 77,037,270 recorded decisions, 768,000 training games, 0 skipped minibatches.

## Checks

Seeded, seat-alternated games (`scripts/analysis/matrix.py`). Head to head against each arm 1 seed at the same iteration (1000 games at 600 and 1000, 2000 at 2000); finals against the heuristic and random (2000 games).

| Iteration | vs arm1-ptr-s0 | vs arm1-ptr-s1 | vs arm1-ptr-s2 | Mean |
|---|---|---|---|---|
| 600 | 52.7% | 59.6% | 44.7% | **52.3%** |
| 1000 | 47.4% | 54.1% | 48.6% | **50.0%** |
| 2000 | 49.8% | 46.0% | 46.8% | **47.5%** |

Final: 85.5% against `heuristic_v5`, 100.0% against random (0.00% of games lost by deck-out).

## Files

- `final.pt`: weights after iteration 2000 (`pool/it02000.pt`). Play it with `uv run python scripts/arena.py ppo:results/arm4-s2/final.pt heuristic_v5`.
- `metrics.jsonl`: one row per iteration plus one per training eval (200 greedy games against random and `heuristic_v5`, every 10 iterations).
- `config.json`: the training configuration.
