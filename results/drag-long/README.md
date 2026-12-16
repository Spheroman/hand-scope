# Dragapult mirror: longer training (toward 10,000 iterations)

The Dragapult counterpart of `results/absol-long/`: arms 1 (`arm1-ptr-s0`), 3, 4 and 5a (oracle input), seed 0,
continued toward 10k. Seeded, seat-alternated, greedy games, 2000 per pairing (± about 2.2 points).
Baseline `heuristic_v5`.

| | 4000 (`checks_it4000.txt`) | 8000 (`checks_it8000.txt`) | 10,000 (`checks_it10000.txt`) |
|---|---|---|---|
| arm 5a vs arm 1 | 50.6% | 52.6% | **51.0%** |
| arm 5a vs arm 1, probe's game set (true hand / counter / no information) | — | 51.2 / 50.0 / 50.1% | 50.0 / 49.6 / 49.1% |
| arm 1 / arm 5a vs `heuristic_v5` | 92.0 / 91.0% | 93.7 / 93.2% | 92.8 / 94.0% |

Arm 5a's reliance on the true hand (`probe_oracle.py` against itself; points lost, moves changed):

| input replaced by | 4000 | 8000 | 10,000 | Absol arm 5 at 10,000 (seed 0 / seed 1) |
|---|---|---|---|---|
| the facts' average | −1.6 (2.2%) | −3.0 (3.3%) | **+0.2 (4.1%)** | −6.5 / −6.7 |
| another position's facts | −2.0 (2.9%) | −4.2 (4.3%) | −3.6 (5.4%) | −10.4 / −10.4 |
| card counter | −0.9 (1.5%) | −0.2 (2.2%) | −0.1 (2.7%) | −2.8 / −3.4 |

- **At 10k the oracle doesn't help in Dragapult: a clean null.** Arm 5a and arm 1 are level (51.0%, 50.0% on a second game set). Absol's arm 5 is 7–9 points ahead at 10k in both seeds.
- **The hand changes arm 5a's move 4% of the time, at no cost.** With no information at all it plays as well (+0.2). Only actively wrong information hurts it (−3.6).
- **Reliance stays well below Absol's.** That fits the search result: a search with the real hand gains about 0 in Dragapult and +5.4 in Absol.
- **Public information is worth nothing here.** With the counter, arm 5a is level with arm 1 (50.0%).

## Models

`models/arm1-s0-it10000.pt`: Dragapult arm 1, seed 0 at 10k (the checkpoint behind the 10k rows above;
used by `results/agency/`). Loads with `HAND_SCOPE_DECK=dragapult`.
