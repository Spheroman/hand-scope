# arm2-s2

Arm 2: belief head on the shared encoder, auxiliary loss only. Seed 2, 2000 iterations; part of the [belief study](../belief-study/README.md).

`scripts/train.py --run runs/arm2-s2 --seed 2 --iterations 2000 --belief aux --belief-coef 1.0`

- Trained on an Explorer `courses-gpu` P100 node (fp32: the P100 has no bf16), 24 workers x 16 games per iteration.
- 79,087,438 recorded decisions, 768,000 training games, 0 skipped minibatches.

- Belief BCE over the last 50 iterations: learned 0.379, card counter with memory 0.394, without memory 0.407.

## Checks

Seeded, seat-alternated games (`scripts/analysis/matrix.py`). Head to head against each arm 1 seed at the same iteration (1000 games at 600 and 1000, 2000 at 2000); finals against the heuristic and random (2000 games).

| Iteration | vs arm1-ptr-s0 | vs arm1-ptr-s1 | vs arm1-ptr-s2 | Mean |
|---|---|---|---|---|
| 600 | 44.5% | 51.9% | 40.9% | **45.8%** |
| 1000 | 42.2% | 50.9% | 50.4% | **47.8%** |
| 2000 | 52.4% | 51.5% | 52.7% | **52.2%** |

Final: 88.5% against `heuristic_v5`, 99.9% against random (0.05% of games lost by deck-out).

## Files

- `final.pt`: weights after iteration 2000 (`pool/it02000.pt`). Play it with `uv run python scripts/arena.py ppo:results/arm2-s2/final.pt heuristic_v5`.
- `metrics.jsonl`: one row per iteration plus one per training eval (200 greedy games against random and `heuristic_v5`, every 10 iterations).
- `config.json`: the training configuration.
