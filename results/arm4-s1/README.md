# arm4-s1

Arm 4: card counter with memory (HandTracker) fed into the policy net's global token. Seed 1, 2000 iterations; part of the [belief study](../belief-study/README.md).

`scripts/train.py --run runs/arm4-s1 --seed 1 --iterations 2000 --belief counter`

- Trained on an Explorer `gpu`-partition A100 (`d1028`), fp32, 24 workers x 16 games.
- 76,536,342 recorded decisions, 768,000 training games, 0 skipped minibatches.

## Checks

Seeded, seat-alternated games (`scripts/analysis/matrix.py`). Head to head against each arm 1 seed at the same iteration (1000 games at 600 and 1000, 2000 at 2000); finals against the heuristic and random (2000 games).

| Iteration | vs arm1-ptr-s0 | vs arm1-ptr-s1 | vs arm1-ptr-s2 | Mean |
|---|---|---|---|---|
| 600 | 49.1% | 51.6% | 42.2% | **47.6%** |
| 1000 | 52.5% | 54.2% | 57.0% | **54.6%** |
| 2000 | 51.0% | 45.8% | 49.1% | **48.6%** |

Final: 86.8% against `heuristic_v5`, 99.9% against random (0.05% of games lost by deck-out).

## Files

- `final.pt`: weights after iteration 2000 (`pool/it02000.pt`). Play it with `uv run python scripts/arena.py ppo:results/arm4-s1/final.pt heuristic_v5`.
- `metrics.jsonl`: one row per iteration plus one per training eval (200 greedy games against random and `heuristic_v5`, every 10 iterations).
- `config.json`: the training configuration.
