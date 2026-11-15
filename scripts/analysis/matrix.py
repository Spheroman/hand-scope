"""Cross-seed evaluation: every run's checkpoints against all three arm 1 seeds, plus finals against the
heuristic and random. Seeded and seat-alternated like scripts/arena.py (game i: seed i // 2, the run in
seat i % 2). Uses play_games, so oracle models work too.

    uv run python scripts/analysis/matrix.py WORKERS OUT.json RUN [RUN ...]

Reads checkpoints from runs/<run>/pool/itNNNNN.pt (iterations 600, 1000 and 2000); arm 1 seeds
play only the other two. results/belief-study/matrix.json is the output for the study's runs.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

REFS = ["arm1-ptr-s0", "arm1-ptr-s1", "arm1-ptr-s2"]
ITERS = {600: 1000, 1000: 1000, 2000: 2000}  # iteration -> games
CHUNK = 100


@lru_cache(maxsize=64)
def _model(path):
    from hand_scope.rl import model as M
    return M.load(path)


def _ck(run, it):
    return f"runs/{run}/pool/it{it:05d}.pt"


def chunk(task):
    import torch
    torch.set_num_threads(1)
    from hand_scope.baselines import decks, registry
    from hand_scope.rl.play import GameSpec, Neural, Scripted, play_games
    key, a, b, lo, hi = task
    idx = list(range(lo, hi))
    models = {"a": _model(a)}
    if b.startswith("runs/"):
        models["b"] = _model(b)
        opp = lambda i: Neural("b")
    else:
        factory, deck = registry()[b], decks()[b]
        opp = lambda i: Scripted(factory(deck, seed=2 * i + 1))
    specs = [GameSpec((Neural("a"), opp(i)) if i % 2 == 0 else (opp(i), Neural("a")), seed=i // 2) for i in idx]
    res = play_games(specs, models, greedy=lambda k: k == "a" or k == "b")
    score = sum(0.5 if r.result == 2 else float(r.result == i % 2) for i, r in zip(idx, res))
    deckout = sum(r.result == 1 - i % 2 and r.deck_counts[i % 2] == 0 for i, r in zip(idx, res))
    return key, score, len(idx), deckout


if __name__ == "__main__":
    w, out, runs = int(sys.argv[1]), sys.argv[2], sys.argv[3:]
    tasks = []
    for run in runs:
        for it, n in ITERS.items():
            for ref in REFS:
                if ref == run:
                    continue
                key = f"{run}|{it}|{ref}"
                tasks += [(key, _ck(run, it), _ck(ref, it), lo, min(lo + CHUNK, n)) for lo in range(0, n, CHUNK)]
        for opp in ("heuristic_v5", "random"):
            key = f"{run}|2000|{opp}"
            tasks += [(key, _ck(run, 2000), opp, lo, lo + CHUNK) for lo in range(0, 2000, CHUNK)]
    agg = {}
    with ProcessPoolExecutor(w) as ex:
        for key, s, n, d in ex.map(chunk, tasks, chunksize=1):
            a = agg.setdefault(key, [0.0, 0, 0])
            a[0] += s; a[1] += n; a[2] += d
    rows = [dict(run=k.split("|")[0], iteration=int(k.split("|")[1]), opponent=k.split("|")[2],
                 score=v[0] / v[1], games=v[1], deckout=v[2] / v[1]) for k, v in agg.items()]
    json.dump(rows, open(out, "w"), indent=1)
    print(f"{len(rows)} matchups, {sum(r['games'] for r in rows)} games")
