"""Check that two builds of the cabt engine play identical games.

Both builds draw all randomness from std::random_device, which rd_shim
interposes with a seeded stream. A game played on engine A is replayed with
the same seed and the same choices on engine B, and every observation is
compared.

    uv run python tests/parity/parity.py --a <shipped libcg> --b build/libcg.dylib

macOS only (uses DYLD_INSERT_LIBRARIES). The script builds the shim and
re-executes itself with it loaded.
"""

from __future__ import annotations

import argparse
import collections
import ctypes
import functools
import json
import os
import random
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def ensure_shim() -> None:
    shim = ROOT / "build" / "rd_shim.dylib"
    if os.environ.get("DYLD_INSERT_LIBRARIES") == str(shim):
        return
    shim.parent.mkdir(exist_ok=True)
    subprocess.run(
        ["clang++", "-std=c++20", "-O2", "-shared", str(HERE / "rd_shim.cpp"), "-o", str(shim)], check=True
    )
    env = dict(os.environ, DYLD_INSERT_LIBRARIES=str(shim))
    os.execve(sys.executable, [sys.executable, *sys.argv], env)


ensure_shim()

from hand_scope.decks import SAMPLE_DECK  # noqa: E402
from hand_scope.engine import EngineError, Game, lib  # noqa: E402

shim = ctypes.CDLL(os.environ["DYLD_INSERT_LIBRARIES"])
shim.rd_shim_seed.argtypes = [ctypes.c_uint64]


def card_pool(engine, max_id: int) -> set[int]:
    """IDs accepted by BattleStart (errorType 1 means unknown card)."""
    pool = set()
    base = SAMPLE_DECK[:]
    for cid in range(1, max_id + 1):
        deck = base[:-1] + [cid]  # replace one energy; basics stay in the deck
        try:
            Game(deck, SAMPLE_DECK, engine=engine).close()
            pool.add(cid)
        except EngineError as e:
            if "type 1" not in str(e):
                pool.add(cid)  # known card, rejected for another rule
    return pool


def random_deck(rng: random.Random, cards: list[dict]) -> list[int]:
    """A legal-ish 60-card deck: random non-energy cards plus basic energy."""
    basics = [c for c in cards if c["cardType"] == 0 and c.get("basic")]
    others = [c for c in cards if c["cardType"] != 5]  # 5: BasicEnergy
    evolves = collections.defaultdict(list)
    for c in cards:
        if c.get("evolvesFrom"):
            evolves[c["evolvesFrom"]].append(c)
    deck: list[int] = []
    for c in rng.sample(basics, 4):
        deck += [c["cardId"]] * rng.randint(2, 4)
        line = evolves.get(c["name"], [])
        if line:  # add an evolution line so evolving gets exercised
            s1 = rng.choice(line)
            deck += [s1["cardId"]] * 2
            if evolves.get(s1["name"]):
                deck += [rng.choice(evolves[s1["name"]])["cardId"]] * 2
    ace = False
    for c in rng.sample(others, 40):
        if c.get("aceSpec"):
            if ace:
                continue
            ace = True
            n = 1
        else:
            n = rng.randint(1, 4)
        deck += [c["cardId"]] * n
        if len(deck) >= 40:
            break
    deck = deck[:40]
    deck += [rng.randint(1, 8)] * (60 - len(deck))
    return deck


def decks_for_game(i: int, cards: list[dict]) -> tuple[list[int], list[int]]:
    rng = random.Random(1000 + i)
    if i % 10 == 0:
        return SAMPLE_DECK, SAMPLE_DECK
    d0, d1 = random_deck(rng, cards), random_deck(rng, cards)
    if i % 10 == 5:  # mirror of the matchup we train on
        by_name = {c["name"]: c["cardId"] for c in cards}
        dragapult = [by_name["Dreepy"]] * 4 + [by_name["Drakloak"]] * 3 + [by_name["Dragapult ex"]] * 3
        d0, d1 = dragapult + d0[10:], dragapult + d1[10:]
    return d0, d1


def play(engine, decks, seed: int, actions: list[list[int]] | None, reverse: bool = False):
    """Play with a seeded shim. If `actions` is None choose randomly and record."""
    shim.rd_shim_seed(seed)
    rng = random.Random(seed)
    frames = []
    record = actions is None
    actions = [] if record else actions
    g = Game(*decks, reverse=reverse, engine=engine)
    try:
        frames.append((g.obs, g.search_input))
        i = 0
        while not g.done:
            if record:
                s = g.obs["select"]
                choice = rng.sample(range(len(s["option"])), s["maxCount"])
                actions.append(choice)
            elif i >= len(actions):
                break
            else:
                choice = actions[i]
            try:
                g.select(choice)
            except EngineError as e:
                frames.append(({"error": str(e)}, b""))
                break
            frames.append((g.obs, g.search_input))
            i += 1
        replay = g.replay()
    finally:
        g.close()
    return actions, frames, replay


def first_diff(a, b, path="") -> str | None:
    if type(a) is not type(b):
        return f"{path}: {a!r:.120} != {b!r:.120}"
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                return f"{path}.{k}: missing on {'A' if k not in a else 'B'}"
            d = first_diff(a[k], b[k], f"{path}.{k}")
            if d:
                return d
        return None
    if isinstance(a, list):
        if len(a) != len(b):
            return f"{path}: len {len(a)} != {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            d = first_diff(x, y, f"{path}[{i}]")
            if d:
                return d
        return None
    return None if a == b else f"{path}: {a!r:.120} != {b!r:.120}"


def compare(ea, eb, decks, seed, reverse: bool = False):
    """Return (status, detail). status: same | obs | serial | replay."""
    actions, fa, ra = play(ea, decks, seed, None, reverse)
    _, fb, rb = play(eb, decks, seed, actions, reverse)
    for step, ((oa, sa), (ob, sb)) in enumerate(zip(fa, fb)):
        d = first_diff(oa, ob)
        if d:
            return "obs", f"step {step}/{len(fa) - 1}: {d}"
    if len(fa) != len(fb):
        return "obs", f"length {len(fa)} != {len(fb)}"
    serial = sum(sa != sb for (_, sa), (_, sb) in zip(fa, fb))
    d = first_diff(ra, rb)
    if d:
        return "replay", d
    if serial:
        return "serial", f"{serial} steps differ only in search_begin_input"
    return "same", f"{len(fa) - 1} steps"


_worker: dict = {}


def _init_worker(a: str, b: str, cards: list[dict]) -> None:
    # Workers inherit DYLD_INSERT_LIBRARIES, so the shim is loaded; seeds are per process.
    _worker.update(ea=lib(a), eb=lib(b), cards=cards)


def _parity_game(i: int) -> tuple[int, str | None, str | None]:
    """(game index, status, detail); status None means the deck was illegal."""
    try:
        status, detail = compare(_worker["ea"], _worker["eb"], decks_for_game(i, _worker["cards"]), 1000 + i, reverse=i % 2 == 1)
    except EngineError:
        return i, None, None
    return i, status, detail


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--a", required=True, help="reference engine (e.g. the shipped libcg)")
    p.add_argument("--b", required=True, help="candidate engine (e.g. source build)")
    p.add_argument("--games", type=int, default=300)
    p.add_argument("--max-id", type=int, default=2000)
    p.add_argument("--workers", type=int, default=os.cpu_count(), help="parallel processes for the game comparison")
    args = p.parse_args()

    ea, eb = lib(args.a), lib(args.b)

    pa, pb = card_pool(ea, args.max_id), card_pool(eb, args.max_id)
    print(f"card pool: A={len(pa)} B={len(pb)} only-A={sorted(pa - pb)[:20]} only-B={sorted(pb - pa)[:20]}")

    eb.AllCard.restype = ctypes.c_char_p
    cards = [c for c in json.loads(eb.AllCard()) if c["cardId"] in pa & pb]

    decks_for = functools.partial(decks_for_game, cards=cards)

    # The shim must make each engine reproduce itself, and a different seed
    # must be detected, or nothing below means anything.
    for name, e in (("A", ea), ("B", eb)):
        checked = 0
        for i in range(1, 50):
            try:
                status, detail = compare(e, e, decks_for(i), 1000 + i)
            except EngineError:
                continue
            if status != "same":
                sys.exit(f"self-determinism {name} failed: {status} ({detail})")
            checked += 1
            if checked == 5:
                break
        actions, fa, _ = play(e, decks_for(1), 1, None)
        _, fb, _ = play(e, decks_for(1), 2, actions)
        if len(fa) == len(fb) and all(first_diff(x[0], y[0]) is None for x, y in zip(fa, fb)):
            sys.exit(f"negative control {name} failed: different seeds gave the same game")
        print(f"self-determinism {name}: ok ({checked} games), negative control ok")

    results = collections.Counter()
    examples: dict[str, list[str]] = collections.defaultdict(list)
    skipped = 0
    with ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=(args.a, args.b, cards)) as pool:
        outcomes = sorted(pool.map(_parity_game, range(args.games), chunksize=8))
    for i, status, detail in outcomes:
        if status is None:
            skipped += 1  # deck rejected by deck rules
            continue
        results[status] += 1
        if status != "same" and len(examples[status]) < 5:
            examples[status].append(f"game {i}: {detail}")
    print(f"games: {dict(results)}  skipped (illegal deck): {skipped}")
    for status, ex in examples.items():
        print(f"-- {status} examples")
        for line in ex:
            print("  ", line)


if __name__ == "__main__":
    main()
