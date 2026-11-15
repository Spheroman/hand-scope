# arm3-s2

Arm 3: separate belief net reading the last 32 public events; its probabilities, detached, go into the policy net's global token. Seed 2, 2000 iterations; part of the [belief study](../belief-study/README.md).

`scripts/train.py --run runs/arm3-s2 --seed 2 --iterations 2000 --belief net --belief-coef 1.0`

- Trained on the Explorer `gpu` partition, fp32, 24 workers x 16 games: 23 iterations on `c2205` (cancelled by us: its CPUs ran games 10x too slowly), then resumed on an A100 (`d1028`).
- 76,764,810 recorded decisions, 768,000 training games, 0 skipped minibatches.

- Belief BCE over the last 50 iterations: learned 0.377, card counter with memory 0.397, without memory 0.411.

## Checks

Seeded, seat-alternated games (`scripts/analysis/matrix.py`). Head to head against each arm 1 seed at the same iteration (1000 games at 600 and 1000, 2000 at 2000); finals against the heuristic and random (2000 games).

| Iteration | vs arm1-ptr-s0 | vs arm1-ptr-s1 | vs arm1-ptr-s2 | Mean |
|---|---|---|---|---|
| 600 | 44.6% | 50.4% | 37.0% | **44.0%** |
| 1000 | 47.4% | 50.4% | 53.0% | **50.3%** |
| 2000 | 53.3% | 51.3% | 50.2% | **51.6%** |

Final: 87.4% against `heuristic_v5`, 99.9% against random (0.05% of games lost by deck-out).

## Files

- `final.pt`: weights after iteration 2000 (`pool/it02000.pt`). Play it with `uv run python scripts/arena.py ppo:results/arm3-s2/final.pt heuristic_v5`.
- `metrics.jsonl`: one row per iteration plus one per training eval (200 greedy games against random and `heuristic_v5`, every 10 iterations).
- `config.json`: the training configuration.
