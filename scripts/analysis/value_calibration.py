"""Is the value head calibrated? Self-play estimates against actual outcomes.

A checkpoint plays itself (greedy, seeded), so each game is a fair coin between two copies. At every
main-phase decision the acting player's value head gives its win estimate p = (V + 1) / 2. Reported:
  - the mean estimate against the actual win rate of the acting player (50% by symmetry, draws 0.5);
  - a calibration table: estimates binned, with the actual win rate in each bin;
  - the two players' estimates at their first main-phase decisions added up (100% if consistent);
  - the same by game phase.
An optimistic head (trained against a pool it usually beats) gives mean estimates above 50% and
first-decision sums above 100%.

    HAND_SCOPE_DECK=absol uv run python scripts/analysis/value_calibration.py CHECKPOINT.pt GAMES WORKERS OUT.json
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

SEED0 = 8_800_000
SEL_MAIN = 0


def work(path, idx):
    import torch
    torch.set_num_threads(1)
    from hand_scope.decks import DECK as D
    from hand_scope.engine import Game
    from hand_scope.rl import model as M
    from hand_scope.rl.features import Flat
    from hand_scope.rl.model import to_torch
    from hand_scope.rl.play import SeatView
    m = M.load(path)
    rows, firsts = [], []
    for gi in idx:
        views = [SeatView(m), SeatView(m)]
        recs, first = [], [None, None]
        with Game(D, D, seed=SEED0 + gi) as g:
            while not g.done:
                obs = g.obs
                if obs.get("select") is None:
                    g.select(D)
                    continue
                seat = g.to_move
                views[seat].observe(obs)
                frame = g.current_frame() if views[seat].oracle else None
                picks, sel = [], None
                while True:
                    kind, enc = views[seat].pending(obs, picks, D, D, frame)
                    if kind == "submit":
                        sel = list(enc)
                        break
                    if kind == "forced":
                        picks.append(enc)
                        continue
                    with torch.no_grad():
                        logits, value, _ = m(to_torch(Flat.stack([enc]).padded()))
                    if not picks and obs["select"]["type"] == SEL_MAIN and obs["current"]["turn"] > 0:
                        p = (float(value[0]) + 1) / 2
                        recs.append((seat, p, obs["current"]["turn"]))
                        if first[seat] is None:
                            first[seat] = p
                    c = enc.choices[int(logits[0][: len(enc.choices)].argmax())]
                    if c < 0:
                        sel = picks
                        break
                    picks.append(c)
                g.select(sel)
            res = g.result
        for seat, p, turn in recs:
            won = 0.5 if res == 2 else float(res == seat)
            rows.append({"p": p, "won": won, "turn": turn})
        if None not in first:
            firsts.append(first[0] + first[1])
    return rows, firsts


if __name__ == "__main__":
    path, n, w, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    with ProcessPoolExecutor(w) as ex:
        parts = list(ex.map(work, [path] * w, [list(range(k, n, w)) for k in range(w)]))
    rows = [r for p in parts for r in p[0]]
    firsts = np.array([s for p in parts for s in p[1]])
    p = np.array([r["p"] for r in rows]); won = np.array([r["won"] for r in rows]); turn = np.array([r["turn"] for r in rows])
    print(f"{path}: {len(rows)} main-phase decisions in {n} self-play games")
    print(f"  mean estimate {p.mean():.1%}   actual win rate {won.mean():.1%}   (difference {p.mean() - won.mean():+.1%})")
    print(f"  both players' first-decision estimates added up: mean {firsts.mean():.1%} (consistent: 100%), "
          f"middle 50% {np.percentile(firsts, 25):.1%}-{np.percentile(firsts, 75):.1%}")
    print("  calibration (estimate bin -> actual win rate):")
    table = []
    for lo in np.arange(0, 1, 0.1):
        s = (p >= lo) & (p < lo + 0.1 + (1e-9 if lo >= 0.9 else 0))
        if s.sum() >= 50:
            table.append({"bin": [float(lo), float(lo + 0.1)], "n": int(s.sum()), "mean_p": float(p[s].mean()), "actual": float(won[s].mean())})
            print(f"    {lo:.0%}-{lo + 0.1:.0%}  n={s.sum():6d}  mean estimate {p[s].mean():5.1%}  actual {won[s].mean():5.1%}")
    print("  by game phase:")
    for lo, hi in ((1, 4), (5, 8), (9, 12), (13, 99)):
        s = (turn >= lo) & (turn <= hi)
        if s.any():
            print(f"    turns {lo:2d}-{hi:<2d} n={s.sum():6d}  mean estimate {p[s].mean():5.1%}  actual {won[s].mean():5.1%}")
    json.dump({"checkpoint": path, "games": n, "decisions": len(rows), "mean_estimate": float(p.mean()),
               "actual": float(won.mean()), "first_sum_mean": float(firsts.mean()), "calibration": table}, open(out, "w"), indent=1)
