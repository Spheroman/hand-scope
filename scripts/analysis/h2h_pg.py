"""Head to head between two checkpoints through play_games (works for oracle models), seeded and
seat-alternated like scripts/arena.py: game i is seed i // 2, checkpoint A in seat i % 2.

    uv run python scripts/analysis/h2h_pg.py A.pt B.pt GAMES WORKERS
"""
import sys
from concurrent.futures import ProcessPoolExecutor


def work(a, b, idx):
    import torch
    torch.set_num_threads(1)
    from hand_scope.rl import model as M
    from hand_scope.rl.play import GameSpec, Neural, play_games
    models = {"a": M.load(a), "b": M.load(b)}
    specs = [GameSpec((Neural("a"), Neural("b")) if i % 2 == 0 else (Neural("b"), Neural("a")), seed=i // 2) for i in idx]
    res = play_games(specs, models, greedy=True)
    return sum(0.5 if r.result == 2 else float(r.result == i % 2) for i, r in zip(idx, res))


if __name__ == "__main__":
    from hand_scope.stats import wilson
    a, b, n, w = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    with ProcessPoolExecutor(w) as ex:
        s = sum(ex.map(work, [a] * w, [b] * w, [list(range(k, n, w)) for k in range(w)]))
    lo, hi = wilson(s / n, n)
    print(f"{a} vs {b}  {s / n:.1%}  [{lo:.1%}, {hi:.1%}]  n={n}")
