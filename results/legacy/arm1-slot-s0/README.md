# Arm 1, seed 0

> **Superseded: not the arm 1 baseline.** This run uses the old slot-embedding model (`"pointer": false`,
> from before PR #4). The arm 1 baseline for every comparison in the belief study and later is
> [`arm1-ptr-s0`](../../arm1-ptr-s0/README.md) / `arm1-ptr-s1` / `arm1-ptr-s2`. Every newer arm uses the pointer model,
> so playing one against this run measures the pointer change (the pointer arm 1 beats it 62%), not the arm.
> Renamed from `results/arm1-sN` and moved to `results/legacy/` on 2026-11-20 (seed 2 was removed);
> `config.json` still records the original run name.

PPO self-play, no belief module (`scripts/train.py --run runs/arm1-s0 --seed 0 --iterations 2000`,
default settings; `config.json` is the exact configuration).

- 2000 iterations, 74,954,189 recorded decisions, 768,000 training games.
- Oct 31 22:26 PDT to Nov 1 02:40 PST: 5 h 14 min (clocks went back an hour that night), about 5.1 h of
  it training, on one M5 Pro MacBook (16 rollout workers, learner on MPS), with the source-built engine,
  so all games are seeded.
- The run crashed at iteration 141 (MPS out of memory from the allocator cache; fixed in 406caef) and
  was resumed from `latest.pt`. Training evals have no `deckout/*` fields; those were added in 483f39f.

## Files

- `final.pt`: weights after iteration 2000 (model only). Play it with
  `uv run python scripts/arena.py ppo:results/legacy/arm1-slot-s0/final.pt heuristic_v5 random`.
- `metrics.jsonl`: one row per iteration (losses, KL, entropy, throughput, win rate against the
  snapshot pool) plus one row per training eval (200 greedy games each against random and
  `heuristic_v5`, every 10 iterations).
- `config.json`: training configuration.

## 2000-game checks

Pool snapshots played 2000 seeded, seat-alternated games (as in `scripts/arena.py` /
`scripts/competency.py`, base seed 0) against each opponent. Win rates have 95% Wilson
intervals of about ±2 points. Deck-out is the share of games lost with an empty deck against random;
the competency check fails above 1%. Against `heuristic_v5`, deck-out losses stayed at 0.0–0.2%.

| Iteration | vs `heuristic_v5` | vs random | Deck-out vs random |
|---|---|---|---|
| 250 | 48.8% | | |
| 300 | 50.7% | | |
| 330 | 49.8% | | |
| 400 | 52.8% | 99.9% (1000 games) | |
| 430 | 50.8% (1000 games) | 92.4% (1000 games) | 7.6% (fail) |
| 500 | 53.3% | 93.2% | |
| 600 | 63.7% | 99.9% | |
| 700 | 71.0% | 99.7% | |
| 800 | 74.8% | 99.0% | 1.3% (1000 games, fail) |
| 900 | 75.1% | 99.5% | 0.5% |
| 1000 | 77.1% | 99.4% | 0.5% |
| 1100 | 76.1% | 99.7% | 0.3% |
| 1200 | 79.3% | 99.5% | 0.5% |
| 1300 | 77.5% | 99.6% | 0.4% |
| 1400 | 79.9% | 98.8% | 1.1% (fail) |
| 1500 | 80.8% | 99.9% | 0.1% |
| 1600 | 79.7% | 99.7% | 0.3% |
| 1700 | 82.2% | 99.9% | 0.1% |
| 1800 | 81.8% | 99.8% | 0.2% |
| 1900 | 81.5% | 99.8% | 0.1% |
| 2000 | **82.6%** | **99.8%** | **0.2%** |

## Notes

- Plan targets for arm 1 (at least 95% against random, at least 70% against the heuristic) are met from
  iteration 700, with the whole interval above 70% from iteration 800.
- Against the heuristic the policy sat near 50% from about iteration 230 to 400, rose quickly to about
  75% by iteration 800, then gained slowly to about 82% (flat within noise from 1700 on).
- Deck-out weakness: around iterations 430–500 the policy lost up to 7.6% of games against random by
  drawing its own deck empty, without being outplayed. Self-play games end on prizes before decks run
  out, so long games get little training signal. It cleared without intervention as the policy got
  stronger, with a brief relapse at iteration 1400. Seed 1 showed the same pattern at the same stage.
