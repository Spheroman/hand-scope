# arm2-s0

Arm 2: belief head on the shared encoder, auxiliary loss only. Seed 0, 2000 iterations; part of the [belief study](../belief-study/README.md).

`scripts/train.py --run runs/arm2-s0 --seed 0 --iterations 2000 --belief aux --belief-coef 1.0`

- Trained on the M5 Pro MacBook (16 workers x 24 games, learner on MPS, bf16 autocast).
- 79,506,895 recorded decisions, 768,000 training games, 0 skipped minibatches.

- Belief BCE over the last 50 iterations: learned 0.382, card counter with memory 0.396, without memory 0.409.

## Checks

Seeded, seat-alternated games (`scripts/analysis/matrix.py`). Head to head against each arm 1 seed at the same iteration (1000 games at 600 and 1000, 2000 at 2000); finals against the heuristic and random (2000 games).

| Iteration | vs arm1-ptr-s0 | vs arm1-ptr-s1 | vs arm1-ptr-s2 | Mean |
|---|---|---|---|---|
| 600 | 51.9% | 60.3% | 45.3% | **52.5%** |
| 1000 | 53.0% | 60.1% | 57.0% | **56.7%** |
| 2000 | 52.6% | 48.0% | 48.1% | **49.6%** |

Final: 88.2% against `heuristic_v5`, 99.9% against random (0.05% of games lost by deck-out).

## Files

- `final.pt`: weights after iteration 2000 (`pool/it02000.pt`). Play it with `uv run python scripts/arena.py ppo:results/arm2-s0/final.pt heuristic_v5`.
- `metrics.jsonl`: one row per iteration plus one per training eval (200 greedy games against random and `heuristic_v5`, every 10 iterations).
- `config.json`: the training configuration.
