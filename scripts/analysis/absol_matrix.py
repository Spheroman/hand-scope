"""Round robin between trained checkpoints on the process's deck (HAND_SCOPE_DECK), plus each one
against a scripted baseline. Seeded and seat-alternated: game i is seed SEED0 + i // 2, the first
named side in seat i % 2. Greedy play through play_games (oracle models included).

    HAND_SCOPE_DECK=absol uv run python scripts/analysis/absol_matrix.py GAMES WORKERS OUT.json \
        name=path.pt [name=path.pt ...] [--baseline heuristic_absol]
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

SEED0 = 300_000


def work(a, b, idx):
    """Score of side `a` over games `idx`. A side is a checkpoint path or "scripted:<name>"."""
    import torch
    torch.set_num_threads(1)
    from hand_scope.baselines import resolve
    from hand_scope.rl import model as M
    from hand_scope.rl.play import GameSpec, Neural, Scripted, play_games
    models = {}

    def side(x, seed):
        if x.startswith("scripted:"):
            factory, deck = resolve(x.removeprefix("scripted:"))
            return Scripted(factory(deck, seed=seed))
        models.setdefault(x, M.load(x))
        return Neural(x)

    specs = []
    for i in idx:
        sa, sb = side(a, 2 * i), side(b, 2 * i + 1)
        specs.append(GameSpec((sa, sb) if i % 2 == 0 else (sb, sa), seed=SEED0 + i // 2))
    res = play_games(specs, models, greedy=True)
    return sum(0.5 if r.result == 2 else float(r.result == i % 2) for i, r in zip(idx, res))


def match(ex, a, b, n, w):
    return sum(ex.map(work, [a] * w, [b] * w, [list(range(k, n, w)) for k in range(w)])) / n


if __name__ == "__main__":
    from hand_scope.stats import wilson
    n, w, dst = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    args = sys.argv[4:]
    baseline = None
    if "--baseline" in args:
        i = args.index("--baseline")
        baseline = args[i + 1]
        args = args[:i] + args[i + 2:]
    sides = dict(a.split("=", 1) for a in args)
    out = {"games": n, "pairs": {}, "baseline": {}}
    with ProcessPoolExecutor(w) as ex:
        if baseline:
            for name, path in sides.items():
                p = match(ex, path, "scripted:" + baseline, n, w)
                out["baseline"][name] = p
                lo, hi = wilson(p, n)
                print(f"{name:8} vs {baseline}: {p:.1%} [{lo:.1%}, {hi:.1%}]", flush=True)
        for x, y in combinations(sides, 2):
            p = match(ex, sides[x], sides[y], n, w)
            out["pairs"][f"{x}|{y}"] = p
            lo, hi = wilson(p, n)
            print(f"{x:8} vs {y:8}: {p:.1%} [{lo:.1%}, {hi:.1%}]", flush=True)
    names = list(sides)
    score = {a: [] for a in names}
    for k, p in out["pairs"].items():
        x, y = k.split("|")
        score[x].append(p)
        score[y].append(1 - p)
    out["mean_vs_others"] = {a: sum(v) / len(v) for a, v in score.items() if v}
    json.dump(out, open(dst, "w"), indent=1)
    print("mean vs the other arms:", {a: f"{v:.1%}" for a, v in out["mean_vs_others"].items()})
