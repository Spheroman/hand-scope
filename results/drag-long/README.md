# Dragapult mirror: longer training (toward 10,000 iterations)

The Dragapult counterpart of `results/absol-long/`: arms 1 (`arm1-ptr-s0`), 3, 4 and 5a (oracle input), seed 0,
continued toward 10k. Seeded, seat-alternated, greedy games, 2000 per pairing (± about 2.2 points).
Baseline `heuristic_v5`.

| | 4000 (`checks_it4000.txt`) | 8000 (`checks_it8000.txt`) |
|---|---|---|
| arm 5a vs arm 1 | 50.6% | 52.6% |
| arm 5a vs arm 1, probe's game set (true hand / counter / no information) | — | 51.2 / 50.0 / 50.1% |
| arm 1 / arm 5a vs `heuristic_v5` | 92.0 / 91.0% | 93.7 / 93.2% |

Arm 5a's reliance on the true hand (`probe_oracle.py` against itself; points lost, moves changed):

| input replaced by | 4000 | 8000 | Absol arm 5, seed 0 at 8000 |
|---|---|---|---|
| the facts' average | −1.6 (2.2%) | −3.0 (3.3%) | −5.7 (7.3%) |
| another position's facts | −2.0 (2.9%) | −4.2 (4.3%) | −9.4 (9.4%) |
| card counter | −0.9 (1.5%) | −0.2 (2.2%) | −2.2 (4.6%) |

- **The oracle still barely helps in Dragapult.** At 8000 arm 5a is 1–3 points over arm 1, at the edge of noise. Absol's arm 5 was 7 points ahead at the same point.
- **Reliance grows, but stays about half of Absol's.** That fits the search result: a search with the real hand gains about 0 in Dragapult and +5.4 in Absol.
- **Public information is worth nothing here.** With the counter, arm 5a is level with arm 1 (50.0%).
