"""Score students on harvested positions (`hand_scope.rl.farm`): do they find the better move?

For each checkpoint, every labelled position of the split is replayed and encoded as that model
sees it (its own history and belief input). Its greedy pick is then compared with the position's two
playout-scored moves, the generator's true-facts pick and its no-information pick:
  acc       picks the better move (clear positions only, the default)
  true      picks the generator's true-facts move
  none      picks the no-information move
  other     picks neither (no playout score for it)
  regret    mean over positions where it picks one of the two: the better move's playout score minus
            its pick's, halved to win-rate units
Confidence intervals bootstrap over games.

    HAND_SCOPE_DECK=absol uv run python scripts/farm/score.py --harvest h1.jsonl h2.jsonl \
        --split test arm1=runs/.../arm1-it4000.pt s5=runs/student-oracle/latest.pt ...
"""
from __future__ import annotations

import argparse
import json

import numpy as np


def _picks(model, encs, chunk=256):
    import torch
    from hand_scope.rl.features import Flat
    from hand_scope.rl.model import to_torch
    out = []
    with torch.no_grad():
        for i in range(0, len(encs), chunk):
            part = encs[i:i + chunk]
            logits = model(to_torch(Flat.stack(part).padded()))[0]
            for e, row in zip(part, logits):
                out.append(e.choices[int(row[: len(e.choices)].argmax())])
    return out


def score(model, games):
    from hand_scope.rl import farm
    encs, _, rows = farm.replay_positions(model, games)
    picks = _picks(model, encs)
    recs = []
    for p, r in zip(picks, rows):
        m_true, m_none = r["mean"]
        best = max(m_true, m_none)
        val = m_true if p == r["true"] else m_none if p == r["none"] else None
        recs.append({"seed": r["seed"], "acc": float(p == r["better"]), "true": float(p == r["true"]),
                     "none": float(p == r["none"]), "other": float(val is None),
                     "regret": None if val is None else (best - val) / 2})
    return recs


def boot(recs, key, n=2000, rng=np.random.default_rng(0)):
    by = {}
    for r in recs:
        if r[key] is not None:
            by.setdefault(r["seed"], []).append(r[key])
    if not by:
        return float("nan"), (float("nan"), float("nan"))
    groups = list(by.values())
    mean = float(np.mean([v for g in groups for v in g]))
    stats = []
    for _ in range(n):
        pick = rng.integers(len(groups), size=len(groups))
        vals = [v for i in pick for v in groups[i]]
        stats.append(np.mean(vals))
    return mean, (float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--harvest", nargs="+", required=True)
    ap.add_argument("--split", default="test", choices=("test", "train", "all"))
    ap.add_argument("--all-positions", action="store_true", help="include positions the playouts didn't separate")
    ap.add_argument("--out", default=None, help="write the summary as JSON")
    ap.add_argument("models", nargs="+", help="name=checkpoint.pt")
    args = ap.parse_args()
    from hand_scope.rl import farm, model as M
    games = farm.labelled(farm.read_harvest(args.harvest), args.split, clear_only=not args.all_positions)
    n_pos = sum(len(g["positions"]) for g in games)
    print(f"{args.split} split: {n_pos} positions from {len(games)} games")
    summary = {}
    for spec in args.models:
        name, path = spec.split("=", 1)
        recs = score(M.load(path), games)
        row = {k: boot(recs, k) for k in ("acc", "true", "none", "other", "regret")}
        summary[name] = {"n": len(recs), **{k: {"mean": v[0], "ci": v[1]} for k, v in row.items()}}
        print(f"{name:12} n={len(recs):5d}  acc {row['acc'][0]:.1%} [{row['acc'][1][0]:.1%}, {row['acc'][1][1]:.1%}]  "
              f"true {row['true'][0]:.1%}  none {row['none'][0]:.1%}  other {row['other'][0]:.1%}  "
              f"regret {row['regret'][0]:.2%} [{row['regret'][1][0]:.2%}, {row['regret'][1][1]:.2%}]")
    if args.out:
        json.dump({"split": args.split, "positions": n_pos, "games": len(games), "models": summary}, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
