# Absol checkpoints at 20,000 iterations

The policies behind the 20k results in `../README.md`. Each file is a pool snapshot at exactly 20,000 iterations: weights plus model config, no optimizer state. Seed 2's arm 3 is still training.

| file | arm | belief input |
|---|---|---|
| `arm1-s{0,1,2}-it20000.pt` | 1 | none |
| `arm3-s{0,1}-it20000.pt` | 3 | its own belief net (`--belief net`) |
| `arm5-s{0,1,2}-it20000.pt` | 5 | the true hand and prizes (`--belief oracle`; needs the engine's hidden state, so it plays only inside this harness) |

**The strongest is `arm3-s1-it20000.pt`.** It beats every other checkpoint here 69–76% (`../cross_seed_arm3s1_20k.txt`).

**Loading:** set `HAND_SCOPE_DECK=absol`, then:

```python
from hand_scope.rl import model as M
m = M.load("results/absol-long/models/arm3-s1-it20000.pt")
```

**Playing:**

```
HAND_SCOPE_DECK=absol uv run python scripts/play.py --bot ppo:results/absol-long/models/arm3-s1-it20000.pt
```
