# arm1-ev-s0

Arm 1 with the public event history in the policy: the last 32 events as extra transformer tokens
(`--events 32`), no belief module. Seed 0, 2000 iterations, on the M5 Pro MacBook (16 workers x 24 games,
MPS, bf16). Part of the [belief study](../belief-study/README.md), where it explains why the later arms
keep the policy state-only.

`scripts/train.py --run runs/arm1-ev-s0 --seed 0 --iterations 2000 --events 32`

- 73,554,335 recorded decisions, 768,000 training games, 0 skipped minibatches. About 12-15 s per
  iteration (state-only runs: about 7-10 s): 32 more tokens per decision.
- Head to head against arm 1 without history (`arm1-ptr-s0`), 2000 games each: **36.8%** at matched
  iteration 1000, 36.8% at 1500, **43.0%** final against final.
- It barely uses the history: the same checkpoint with its history blanked scores 51.0% (iteration
  1300) and 53.9% (final) against itself unblanked (1000 games each).
- Final training evals: 85.0% against `heuristic_v5`, 100% against random.

`final.pt`, `metrics.jsonl` and `config.json` as in the other runs.
