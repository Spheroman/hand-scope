# arm3-s0

Arm 3: separate belief net reading the last 32 public events; its probabilities, detached, go into the policy net's global token. Seed 0, 2000 iterations; part of the [belief study](../belief-study/README.md).

`scripts/train.py --run runs/arm3-s0 --seed 0 --iterations 2000 --belief net --belief-coef 1.0`

- Trained on an Explorer `courses-gpu` P100 node (fp32: the P100 has no bf16): 16 workers x 24 games (20 cores) to iteration 788, then resumed on a whole 28-core node as 24 workers x 16 games (`config.json` still says 16 x 24). Same 384 games per iteration throughout.
- 78,567,778 recorded decisions, 768,000 training games, 0 skipped minibatches.

- Belief BCE over the last 50 iterations: learned 0.371, card counter with memory 0.393, without memory 0.408.

## Checks

Seeded, seat-alternated games (`scripts/analysis/matrix.py`). Head to head against each arm 1 seed at the same iteration (1000 games at 600 and 1000, 2000 at 2000); finals against the heuristic and random (2000 games).

| Iteration | vs arm1-ptr-s0 | vs arm1-ptr-s1 | vs arm1-ptr-s2 | Mean |
|---|---|---|---|---|
| 600 | 73.3% | 77.1% | 66.4% | **72.3%** |
| 1000 | 52.6% | 57.6% | 57.1% | **55.8%** |
| 2000 | 52.1% | 50.1% | 52.2% | **51.5%** |

Final: 88.8% against `heuristic_v5`, 100.0% against random (0.00% of games lost by deck-out).

## Files

- `final.pt`: weights after iteration 2000 (`pool/it02000.pt`). Play it with `uv run python scripts/arena.py ppo:results/arm3-s0/final.pt heuristic_v5`.
- `metrics.jsonl`: one row per iteration plus one per training eval (200 greedy games against random and `heuristic_v5`, every 10 iterations).
- `config.json`: the training configuration.
