"""Competency checks for an agent: pass/fail, exit code 1 on any failure.

    uv run python scripts/competency.py ppo:runs/arm1-s0/latest.pt
    uv run python scripts/competency.py heuristic_v5 --games 2000

Deck-out: the share of games lost with an empty deck, against random and the
newest heuristic snapshot, must stay at or below --max-deck-out. Games are
seeded and seated like scripts/arena.py.
"""

from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor


def main() -> int:
    from hand_scope.baselines import PPO_PREFIX, registry
    from hand_scope.competency import play_range
    from hand_scope.engine import supports_seed
    from hand_scope.stats import wilson

    known = registry()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("agent", help=f"one of {', '.join(known)}, or {PPO_PREFIX}<checkpoint path>")
    p.add_argument("--games", type=int, default=1000, help="games per opponent")
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-deck-out", type=float, default=0.01, help="largest passing share of deck-out losses")
    args = p.parse_args()
    if args.agent not in known and not (args.agent.startswith(PPO_PREFIX) and os.path.exists(args.agent.removeprefix(PPO_PREFIX))):
        p.error(f"unknown agent {args.agent!r}")

    base_seed = args.seed if supports_seed() else None
    opponents = ["random", [n for n in known if n.startswith("heuristic_v")][-1]]
    chunk = max(2, -(-args.games // (args.workers * 4)) // 2 * 2)
    failed = False
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {opp: [pool.submit(play_range, args.agent, opp, s, min(chunk, args.games - s), base_seed)
                         for s in range(0, args.games, chunk)] for opp in opponents}
        for opp, fs in futures.items():
            games = [g for f in fs for g in f.result()]
            n = len(games)
            wr = sum(g.score for g in games) / n
            deck_out = sum(g.decked_out for g in games) / n
            lo, hi = wilson(deck_out, n)
            ok = deck_out <= args.max_deck_out
            failed |= not ok
            print(f"{'PASS' if ok else 'FAIL'}  deck-out vs {opp:<14} {deck_out:6.1%} of games [{lo:.1%}, {hi:.1%}]"
                  f"  (limit {args.max_deck_out:.1%}; win rate {wr:.1%}, n={n})")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
