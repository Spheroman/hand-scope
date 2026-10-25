"""Round-robin between registered agents, in parallel, with seats alternated.

    uv run python scripts/arena.py heuristic heuristic_v1 random --games 2000

Each pairing plays --games games; half with each agent in seat 0. The engine
shuffles with std::random_device, so games are not reproducible from seeds and
the confidence interval is the thing to read.
"""

from __future__ import annotations

import argparse
import itertools
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor

from hand_scope.decks import DRAGAPULT_DECK


def _play_chunk(a: str, b: str, start: int, count: int) -> tuple[float, int]:
    """Play games start..start+count between a and b. Returns (a's score, games)."""
    from hand_scope.baselines import registry
    from hand_scope.engine import Game

    agents = registry()
    score = 0.0
    for i in range(start, start + count):
        pa = agents[a](DRAGAPULT_DECK, seed=2 * i)
        pb = agents[b](DRAGAPULT_DECK, seed=2 * i + 1)
        a_seat = i % 2
        seats = (pa, pb) if a_seat == 0 else (pb, pa)
        with Game(DRAGAPULT_DECK, DRAGAPULT_DECK) as g:
            while not g.done:
                g.select(seats[g.to_move](g.obs))
            score += 0.5 if g.result == 2 else float(g.result == a_seat)
    return score, count


def wilson(p: float, n: int, z: float = 1.96) -> tuple[float, float]:
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return centre - half, centre + half


def main() -> None:
    from hand_scope.baselines import registry

    known = registry()
    p = argparse.ArgumentParser()
    p.add_argument("agents", nargs="+", choices=list(known))
    p.add_argument("--games", type=int, default=2000, help="games per pairing")
    p.add_argument("--workers", type=int, default=os.cpu_count())
    args = p.parse_args()

    pairs = list(itertools.combinations(args.agents, 2))
    chunk = max(2, -(-args.games // (args.workers * 4)) // 2 * 2)
    t = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {
            (a, b): [pool.submit(_play_chunk, a, b, s, min(chunk, args.games - s)) for s in range(0, args.games, chunk)]
            for a, b in pairs
        }
        results = {}
        for pair, fs in futures.items():
            score, n = map(sum, zip(*(f.result() for f in fs)))
            results[pair] = (score / n, n)
    elapsed = time.perf_counter() - t

    total = sum(n for _, n in results.values())
    print(f"{total} games in {elapsed:.1f}s ({total / elapsed:.0f} games/s, {args.workers} workers)\n")
    for (a, b), (wr, n) in results.items():
        lo, hi = wilson(wr, n)
        verdict = "" if lo <= 0.5 <= hi else ("  <- a better" if lo > 0.5 else "  <- b better")
        print(f"{a:>16} vs {b:<16} {wr:6.1%}  [{lo:.1%}, {hi:.1%}]  n={n}{verdict}")


if __name__ == "__main__":
    main()
