# arm3-s1

Arm 3: separate belief net reading the last 32 public events; its probabilities, detached, go into the policy net's global token. Seed 1, 2000 iterations; part of the [belief study](../belief-study/README.md).

`scripts/train.py --run runs/arm3-s1 --seed 1 --iterations 2000 --belief net --belief-coef 1.0`

- Trained on the Explorer `gpu` partition, fp32, 24 workers x 16 games. The cluster cancelled it twice (`CANCELLED by 0`, no reason logged): on `c2205` at iteration 68 and on `d1022` at iteration 494; each time it resumed from `latest.pt`. Iterations 495-2000 ran on a T4 (`d1025`).
- 77,405,150 recorded decisions, 768,000 training games, 0 skipped minibatches.

- Belief BCE over the last 50 iterations: learned 0.376, card counter with memory 0.398, without memory 0.411.

## Checks

Seeded, seat-alternated games (`scripts/analysis/matrix.py`). Head to head against each arm 1 seed at the same iteration (1000 games at 600 and 1000, 2000 at 2000); finals against the heuristic and random (2000 games).

| Iteration | vs arm1-ptr-s0 | vs arm1-ptr-s1 | vs arm1-ptr-s2 | Mean |
|---|---|---|---|---|
| 600 | 49.8% | 53.8% | 41.4% | **48.3%** |
| 1000 | 48.8% | 56.9% | 57.3% | **54.3%** |
| 2000 | 51.4% | 46.9% | 47.9% | **48.7%** |

Final: 87.2% against `heuristic_v5`, 100.0% against random (0.00% of games lost by deck-out).

## Files

- `final.pt`: weights after iteration 2000 (`pool/it02000.pt`). Play it with `uv run python scripts/arena.py ppo:results/arm3-s1/final.pt heuristic_v5`.
- `metrics.jsonl`: one row per iteration plus one per training eval (200 greedy games against random and `heuristic_v5`, every 10 iterations).
- `config.json`: the training configuration.
