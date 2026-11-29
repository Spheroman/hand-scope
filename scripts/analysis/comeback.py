"""Does a checkpoint come back from behind? Comeback rate across training checkpoints.

Each checkpoint plays a fixed scripted opponent (default heuristic_absol) in seeded, seat-alternated
games, greedy. From the prizes left at each of the checkpoint's decisions, a game's deficit is
(own prizes left - opponent's prizes left), so a deficit of 2 means the opponent has taken 2 more
prizes. Reported per checkpoint:
  - the overall win rate;
  - the share of games where it ever fell >= 2 / >= 3 prizes behind;
  - the comeback rate: the win rate in those games;
  - the win rate in games where it was ever >= 2 prizes ahead (does it hold leads?).

    HAND_SCOPE_DECK=absol uv run python scripts/analysis/comeback.py GAMES WORKERS OUT.json name=ckpt.pt [...] [--opponent heuristic_absol]
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor


def work(path, opponent, idx):
    import torch
    torch.set_num_threads(1)
    from hand_scope.baselines import resolve
    from hand_scope.rl import model as M
    from hand_scope.rl.play import GameSpec, Neural, Scripted, play_games
    factory, deck = resolve(opponent)
    specs = []
    for i in idx:
        me, opp = Neural("m", record=True), Scripted(factory(deck, seed=2 * i + 1))
        specs.append(GameSpec((me, opp) if i % 2 == 0 else (opp, me), seed=400_000 + i // 2))
    res = play_games(specs, {"m": M.load(path)}, greedy=True)
    rows = []
    for i, r in zip(idx, res):
        seat = i % 2
        tr = r.trajs[seat]
        deficits = [own - opp for own, opp in tr.prizes if own or opp]  # skip pre-setup steps
        score = 0.5 if r.result == 2 else float(r.result == seat)
        rows.append({"score": score, "max_deficit": max(deficits, default=0), "max_lead": -min(deficits, default=0)})
    return rows


def summarize(rows):
    import numpy as np
    n = len(rows)
    win = np.array([r["score"] for r in rows])
    out = {"games": n, "win": float(win.mean())}
    for k in (2, 3):
        m = np.array([r["max_deficit"] >= k for r in rows])
        out[f"behind{k}_share"] = float(m.mean())
        out[f"comeback{k}"] = float(win[m].mean()) if m.any() else None
        out[f"behind{k}_games"] = int(m.sum())
    lead = np.array([r["max_lead"] >= 2 for r in rows])
    out["ahead2_hold"] = float(win[lead].mean()) if lead.any() else None
    return out


if __name__ == "__main__":
    from hand_scope.stats import wilson
    n, w, dst = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    args = sys.argv[4:]
    opponent = "heuristic_absol"
    if "--opponent" in args:
        i = args.index("--opponent")
        opponent = args[i + 1]
        args = args[:i] + args[i + 2:]
    out = {}
    with ProcessPoolExecutor(w) as ex:
        for spec in args:
            name, path = spec.split("=", 1)
            rows = [r for part in ex.map(work, [path] * w, [opponent] * w, [list(range(k, n, w)) for k in range(w)]) for r in part]
            s = summarize(rows)
            out[name] = s
            ci = lambda p, k: "[%.0f-%.0f]" % tuple(100 * x for x in wilson(p, k)) if p is not None and k else ""
            print(f"{name:10} win {s['win']:.1%} | behind>=2 in {s['behind2_share']:.0%} of games, comeback {s['comeback2']:.1%} "
                  f"{ci(s['comeback2'], s['behind2_games'])} (n={s['behind2_games']}) | behind>=3 in {s['behind3_share']:.0%}, "
                  f"comeback {s['comeback3']:.1%} {ci(s['comeback3'], s['behind3_games'])} (n={s['behind3_games']}) | "
                  f"holds a 2+ lead {s['ahead2_hold']:.1%}", flush=True)
    json.dump(out, open(dst, "w"), indent=1)
