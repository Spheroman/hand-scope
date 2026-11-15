# arm1-ptr-s1

Arm 1 (baseline): no belief module, state only. Seed 1, 2000 iterations; part of the [belief study](../belief-study/README.md).

`scripts/train.py --run runs/arm1-ptr-s1 --seed 1 --iterations 2000 `

- Trained on an Explorer `courses-gpu` P100 node (fp32: the P100 has no bf16), 24 workers x 16 games per iteration (384 games, as on the Mac).
- 77,211,442 recorded decisions, 768,000 training games, 0 skipped minibatches.

## Checks

Seeded, seat-alternated games (`scripts/analysis/matrix.py`). Head to head against each arm 1 seed at the same iteration (1000 games at 600 and 1000, 2000 at 2000); finals against the heuristic and random (2000 games).

| Iteration | vs arm1-ptr-s0 | vs arm1-ptr-s1 | vs arm1-ptr-s2 | Mean |
|---|---|---|---|---|
| 600 | 46.4% | - | 38.4% | **42.4%** |
| 1000 | 43.3% | - | 51.3% | **47.3%** |
| 2000 | 51.5% | - | 51.4% | **51.5%** |

Final: 86.0% against `heuristic_v5`, 100.0% against random (0.00% of games lost by deck-out).

## Files

- `final.pt`: weights after iteration 2000 (`pool/it02000.pt`). Play it with `uv run python scripts/arena.py ppo:results/arm1-ptr-s1/final.pt heuristic_v5`.
- `metrics.jsonl`: one row per iteration plus one per training eval (200 greedy games against random and `heuristic_v5`, every 10 iterations).
- `config.json`: the training configuration.
