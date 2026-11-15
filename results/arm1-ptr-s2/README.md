# arm1-ptr-s2

Arm 1 (baseline): no belief module, state only. Seed 2, 2000 iterations; part of the [belief study](../belief-study/README.md).

`scripts/train.py --run runs/arm1-ptr-s2 --seed 2 --iterations 2000 `

- Trained on an Explorer `courses-gpu` P100 node (fp32: the P100 has no bf16), 24 workers x 16 games per iteration.
- 75,270,074 recorded decisions, 768,000 training games, 0 skipped minibatches.

## Checks

Seeded, seat-alternated games (`scripts/analysis/matrix.py`). Head to head against each arm 1 seed at the same iteration (1000 games at 600 and 1000, 2000 at 2000); finals against the heuristic and random (2000 games).

| Iteration | vs arm1-ptr-s0 | vs arm1-ptr-s1 | vs arm1-ptr-s2 | Mean |
|---|---|---|---|---|
| 600 | 57.1% | 61.6% | - | **59.3%** |
| 1000 | 44.3% | 48.7% | - | **46.5%** |
| 2000 | 49.8% | 48.5% | - | **49.2%** |

Final: 87.8% against `heuristic_v5`, 99.9% against random (0.05% of games lost by deck-out).

## Files

- `final.pt`: weights after iteration 2000 (`pool/it02000.pt`). Play it with `uv run python scripts/arena.py ppo:results/arm1-ptr-s2/final.pt heuristic_v5`.
- `metrics.jsonl`: one row per iteration plus one per training eval (200 greedy games against random and `heuristic_v5`, every 10 iterations).
- `config.json`: the training configuration.
