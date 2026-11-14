# arm4-s0

Arm 4: card counter with memory (HandTracker) fed into the policy net's global token. Seed 0, 2000 iterations; part of the [belief study](../belief-study/README.md).

`scripts/train.py --run runs/arm4-s0 --seed 0 --iterations 2000 --belief counter`

- Trained on an Explorer `courses-gpu` P100 node (fp32: the P100 has no bf16), 16 workers x 24 games.
- 73,423,923 recorded decisions, 768,000 training games, 0 skipped minibatches.

## Checks

Seeded, seat-alternated games (`scripts/analysis/matrix.py`). Head to head against each arm 1 seed at the same iteration (1000 games at 600 and 1000, 2000 at 2000); finals against the heuristic and random (2000 games).

| Iteration | vs arm1-ptr-s0 | vs arm1-ptr-s1 | vs arm1-ptr-s2 | Mean |
|---|---|---|---|---|
| 600 | 47.9% | 53.8% | 38.8% | **46.8%** |
| 1000 | 45.9% | 52.7% | 54.4% | **51.0%** |
| 2000 | 47.0% | 45.7% | 47.7% | **46.8%** |

Final: 85.9% against `heuristic_v5`, 100.0% against random (0.05% of games lost by deck-out).

## Files

- `final.pt`: weights after iteration 2000 (`pool/it02000.pt`). Play it with `uv run python scripts/arena.py ppo:results/arm4-s0/final.pt heuristic_v5`.
- `metrics.jsonl`: one row per iteration plus one per training eval (200 greedy games against random and `heuristic_v5`, every 10 iterations).
- `config.json`: the training configuration.
