# arm2-ev-s0

Arm 2 with the public event history in the policy (`--events 32`): the shared encoder reads the state
and the last 32 events, and a belief head on its output is trained as an auxiliary loss
(`--belief aux --belief-coef 1.0`). Seed 0, 2000 iterations, on the M5 Pro MacBook (16 workers x 24
games, MPS, bf16). Part of the [belief study](../belief-study/README.md).

`scripts/train.py --run runs/arm2-ev-s0 --seed 0 --iterations 2000 --events 32 --belief aux --belief-coef 1.0`

- 74,611,015 recorded decisions, 768,000 training games, 0 skipped minibatches.
- Belief BCE over the last 50 iterations: learned 0.374, card counter with memory 0.396, without memory
  0.408.
- Head to head against `arm1-ev-s0` (the same observation, no belief loss) at matched iterations, 2000
  games each: 56.4% (1100), 61.4% (1200), 56.5% (1400), 57.8% (1600), 66.0% (1800), **56.2%** (2000).
- Against arm 1 without history (`arm1-ptr-s0`) at matched iterations: 43.6% (1100), 45.7% (1200),
  44.8% (1400), 46.4% (1600), 43.1% (1800), **45.5%** (2000).
- Blanking its history moves it by only a few points (52.3% against itself at iteration 1300), so the
  gain over `arm1-ev-s0` isn't the belief loss teaching it to read the history.

`final.pt`, `metrics.jsonl` and `config.json` as in the other runs.
