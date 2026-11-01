"""Round-robin between registered agents, in parallel, with seats alternated.

    uv run python scripts/arena.py heuristic heuristic_v5 random --games 2000

Each pairing plays --games games. With a source-built engine (CABT_LIB pointing
at build/libcg.*) games are seeded: game i uses seed --seed + i // 2, so every
deal is played twice with the seats swapped, and any game can be replayed
exactly with `--replay i`. On the shipped engine games are not reproducible and
only the confidence interval means anything.

Trained checkpoints play as `ppo:<path>` (greedy).

Each agent plays its own deck (snapshots carry the deck they were built on);
pairings whose decks differ are refused unless --allow-mixed-decks.
"""

from __future__ import annotations

import argparse
import itertools
import os
import time
from concurrent.futures import ProcessPoolExecutor


def game_seed(base: int | None, i: int) -> int | None:
    return None if base is None else base + i // 2


def play_game(a: str, b: str, i: int, base_seed: int | None) -> tuple[float, int]:
    """Game i of the a-vs-b pairing. Returns (a's score, a's seat)."""
    from hand_scope.baselines import resolve
    from hand_scope.engine import Game

    (fa, da), (fb, db) = resolve(a), resolve(b)
    pa = fa(da, seed=2 * i)
    pb = fb(db, seed=2 * i + 1)
    a_seat = i % 2
    seats, seat_decks = ((pa, pb), (da, db)) if a_seat == 0 else ((pb, pa), (db, da))
    with Game(*seat_decks, seed=game_seed(base_seed, i)) as g:
        while not g.done:
            g.select(seats[g.to_move](g.obs))
        return (0.5 if g.result == 2 else float(g.result == a_seat)), a_seat


def _play_chunk(a: str, b: str, start: int, count: int, base_seed: int | None) -> tuple[float, int]:
    return sum(play_game(a, b, i, base_seed)[0] for i in range(start, start + count)), count


def main() -> None:
    from hand_scope.baselines import PPO_PREFIX, registry, resolve
    from hand_scope.engine import supports_seed
    from hand_scope.stats import wilson

    known = registry()
    p = argparse.ArgumentParser()
    p.add_argument("agents", nargs="+", metavar="AGENT",
                   help=f"one of {', '.join(known)}, or {PPO_PREFIX}<checkpoint path>")
    p.add_argument("--games", type=int, default=2000, help="games per pairing")
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--seed", type=int, default=0, help="base seed (source-built engine only)")
    p.add_argument("--unseeded", action="store_true", help="draw shuffles from std::random_device")
    p.add_argument("--allow-mixed-decks", action="store_true")
    p.add_argument("--replay", type=int, metavar="I", help="replay game I of the first pairing and print the result")
    args = p.parse_args()

    seeded = not args.unseeded and supports_seed()
    base_seed = args.seed if seeded else None
    if not args.unseeded and not seeded:
        print("note: shipped engine, games are unseeded (build the engine and set CABT_LIB to seed them)")

    for name in args.agents:
        if name not in known and not (name.startswith(PPO_PREFIX) and os.path.exists(name.removeprefix(PPO_PREFIX))):
            p.error(f"unknown agent {name!r}")
    dk = {name: resolve(name)[1] for name in args.agents}
    pairs = list(itertools.combinations(args.agents, 2))
    for a, b in pairs:
        if dk[a] != dk[b] and not args.allow_mixed_decks:
            p.error(f"{a} and {b} were built on different decks; pass --allow-mixed-decks to compare anyway")

    if args.replay is not None:
        a, b = pairs[0]
        score, seat = play_game(a, b, args.replay, base_seed)
        print(f"game {args.replay} (seed {game_seed(base_seed, args.replay)}): {a} in seat {seat} scored {score}")
        return

    chunk = max(2, -(-args.games // (args.workers * 4)) // 2 * 2)
    t = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {
            (a, b): [pool.submit(_play_chunk, a, b, s, min(chunk, args.games - s), base_seed)
                     for s in range(0, args.games, chunk)]
            for a, b in pairs
        }
        results = {}
        for pair, fs in futures.items():
            score, n = map(sum, zip(*(f.result() for f in fs)))
            results[pair] = (score / n, n)
    elapsed = time.perf_counter() - t

    total = sum(n for _, n in results.values())
    how = f"seeded from {base_seed}" if seeded else "unseeded"
    print(f"{total} games in {elapsed:.1f}s ({total / elapsed:.0f} games/s, {args.workers} workers, {how})\n")
    for (a, b), (wr, n) in results.items():
        lo, hi = wilson(wr, n)
        verdict = "" if lo <= 0.5 <= hi else ("  <- a better" if lo > 0.5 else "  <- b better")
        print(f"{a:>16} vs {b:<16} {wr:6.1%}  [{lo:.1%}, {hi:.1%}]  n={n}{verdict}")


if __name__ == "__main__":
    main()
