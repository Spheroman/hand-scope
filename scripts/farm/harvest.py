"""Harvest positions where the opponent's hand matters, for training students (`hand_scope.rl.farm`).

An oracle-input generator (arm 5, `--belief oracle`) plays seeded, seat-alternated games against an
opponent, greedy, with the true facts. At each of its main-phase decisions with two or more options,
its pick is also computed with no information (the facts' average over warm-up games). Where the two
picks differ, a playout referee scores both moves: K paired worlds that keep the opponent's real hand
and prizes (only deck orders are dealt afresh), each move played out to the end of the game by the
referee's greedy policy for both players (`FullPlayout`, arm 1 by default), with common random
numbers. The paired difference of the results, true pick minus no-information pick, gives the label:
  clear   |mean| > z * standard error
  better  the move with the higher mean (when clear)
The generator plays its true-facts move either way, and the game goes on.

    HAND_SCOPE_DECK=absol uv run python scripts/farm/harvest.py \
        --generator arm5.pt --opponent arm1.pt --referee arm1.pt \
        --games 2000 --workers 16 --out harvest.jsonl [--lo 0 --hi 500] [--k 32] [--z 2.0]

`--opponent self` plays the generator against itself (both seats with the true facts; only the
generator seat is harvested). With --lo/--hi it plays games [lo, hi) of the run (one task of a job
array, `scripts/explorer/harvest_array.sh`); the files concatenate.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

SEED0 = 4_200_000          # game seeds: SEED0 + i // 2 (seats alternate within a pair)
WARMUP_SEED0 = 9_100_000   # warm-up games for the facts' average
SEL_MAIN = 0


def _full_playout_class():
    from hand_scope.rl.search import SearchAgent

    class FullPlayout(SearchAgent):
        """SearchAgent whose lines run to the end of the game (or `cap` selections, then the value head)."""
        cap = 4000

        @staticmethod
        def _horizon(obs):
            return 10**9

        def _check(self, r, me, turn):
            result, t, you = self._state(r)
            if result >= 0:
                r.state = "done"
                r.score = 0.0 if result == 2 else (1.0 if result == me else -1.0)
            elif r.steps >= self.cap:
                r.state = "leaf"

    return FullPlayout


def _greedy_pick(model, view, obs, frame, deck, vec=None):
    """The model's first pick at this decision (index into options), or None if not a choice."""
    import torch
    from hand_scope.rl.features import Flat
    from hand_scope.rl.model import to_torch
    kind, enc = view.pending(obs, [], deck, deck, frame)
    if kind != "choose":
        return None, kind, enc
    b = Flat.stack([enc]).padded()
    if vec is not None:
        b["belief_input"] = vec[None].astype(np.float32)
    with torch.no_grad():
        logits = model(to_torch(b))[0][0][: len(enc.choices)]
    return enc.choices[int(logits.argmax())], kind, enc


def _choose(model, view, obs, frame, deck):
    """The model's full selection (all picks of a multi-pick prompt), greedy."""
    import torch
    from hand_scope.rl.features import Flat
    from hand_scope.rl.model import to_torch
    picks = []
    while True:
        kind, enc = view.pending(obs, picks, deck, deck, frame)
        if kind == "submit":
            return list(enc)
        if kind == "forced":
            picks.append(enc)
            continue
        with torch.no_grad():
            c = enc.choices[int(model(to_torch(Flat.stack([enc]).padded()))[0].argmax(-1))]
        if c < 0:
            return picks
        picks.append(c)


def _mean_facts(gen, deck, n=8):
    """The generator's facts averaged over its decisions in `n` warm-up self-play games."""
    from hand_scope.engine import Game
    from hand_scope.rl import belief as B
    from hand_scope.rl.play import SeatView
    rows = []
    for gi in range(n):
        views = [SeatView(gen), SeatView(gen)]
        with Game(deck, deck, seed=WARMUP_SEED0 + gi) as g:
            while not g.done:
                obs = g.obs
                if obs.get("select") is None:
                    g.select(deck); continue
                me = g.to_move
                views[me].observe(obs)
                frame = g.current_frame()
                rows.append(B.labels(frame, obs["current"]["yourIndex"]))
                g.select(_choose(gen, views[me], obs, frame, deck))
    return np.mean(rows, 0).astype(np.float32)


def work(args, idx):
    import torch
    torch.set_num_threads(1)
    from hand_scope.decks import DECK as D
    from hand_scope.engine import Game
    from hand_scope.rl import model as M
    from hand_scope.rl.play import SeatView, policy_agent

    gen = M.load(args.generator)
    if gen.cfg.belief != "oracle":
        raise ValueError(f"the generator must be an oracle-input model (--belief oracle), not {gen.cfg.belief!r}")
    ref = M.load(args.referee)
    self_play = args.opponent == "self"
    opp_model = gen if self_play else M.load(args.opponent)
    mean = _mean_facts(gen, D, args.warmup)
    Playout = _full_playout_class()
    out, t0 = [], time.time()
    for gi in idx:
        seed, gen_seat = SEED0 + gi // 2, gi % 2
        gv = SeatView(gen)
        ov = SeatView(opp_model) if self_play else None
        opp = None if self_play else policy_agent(opp_model, D)
        referee = Playout(ref, mode="true", k=args.k, seed=seed * 7 + gen_seat, coins=True)
        sels, positions = [], []
        with Game(D, D, seed=seed) as g:
            while not g.done:
                obs = g.obs
                if obs.get("select") is None:
                    sel = D
                elif g.to_move != gen_seat:
                    if self_play:
                        ov.observe(obs)
                        sel = _choose(opp_model, ov, obs, g.current_frame(), D)
                    else:
                        sel = opp(obs)
                else:
                    gv.observe(obs)
                    frame = g.current_frame()
                    s = obs["select"]
                    if s["type"] == SEL_MAIN and len(s["option"]) >= 2 and obs["current"]["turn"] > 0:
                        p_true, _, _ = _greedy_pick(gen, gv, obs, frame, D)
                        p_none, _, _ = _greedy_pick(gen, gv, obs, frame, D, vec=mean)
                        if p_true is not None and p_none is not None and p_true >= 0 and p_none >= 0 and p_true != p_none:
                            pos = {"step": len(sels), "turn": obs["current"]["turn"], "true": p_true, "none": p_none}
                            try:
                                res = referee.option_scores(g, opts=[p_true, p_none], k=args.k)
                            except Exception as e:  # a world the engine rejects
                                referee.search.clear()
                                res, pos["error"] = None, repr(e)[:200]
                            if res is not None:
                                sc = np.asarray(res[1])
                                d = sc[:, 0] - sc[:, 1]
                                se = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("inf")
                                clear = bool(abs(d.mean()) > args.z * se + 1e-9)
                                pos.update(mean=[float(sc[:, 0].mean()), float(sc[:, 1].mean())], diff=float(d.mean()),
                                           se=se, clear=clear, better=(p_true if d.mean() > 0 else p_none) if clear else None)
                            else:
                                pos.update(clear=False, better=None)
                            positions.append(pos)
                    sel = _choose(gen, gv, obs, frame, D)
                sels.append(list(sel))
                g.select(list(sel))
            result = g.result
        referee.close()
        out.append({"seed": seed, "gen_seat": gen_seat, "result": result, "selections": sels, "positions": positions})
        if args.verbose:
            print(f"game {gi}: {len(positions)} candidates, {sum(p['clear'] for p in positions)} clear, "
                  f"{time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    return out


def summarize(games: list[dict]) -> str:
    pos = [p for g in games for p in g["positions"]]
    clear = [p for p in pos if p["clear"]]
    wins = np.mean([g["result"] == g["gen_seat"] for g in games]) if games else float("nan")
    lines = [f"games {len(games)} (generator wins {wins:.1%}); candidate positions {len(pos)} "
             f"({len(pos) / max(len(games), 1):.1f} per game); clear {len(clear)} ({len(clear) / max(len(pos), 1):.1%})"]
    if clear:
        true_better = np.mean([p["better"] == p["true"] for p in clear])
        gap = np.mean([abs(p["diff"]) for p in clear])
        lines.append(f"  clear positions: the true-facts move is better at {true_better:.1%}; "
                     f"mean |win-rate gap| {gap / 2:.1%} (scores in [-1, 1], halved)")
    errs = sum("error" in p for p in pos)
    if errs:
        lines.append(f"  playout errors: {errs}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--generator", required=True, help="oracle-input checkpoint (arm 5)")
    ap.add_argument("--opponent", required=True, help="checkpoint, or 'self'")
    ap.add_argument("--referee", required=True, help="playout policy checkpoint (arm 1)")
    ap.add_argument("--games", type=int, required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", required=True)
    ap.add_argument("--lo", type=int, default=0)
    ap.add_argument("--hi", type=int, default=None)
    ap.add_argument("--k", type=int, default=32, help="paired playout worlds per position")
    ap.add_argument("--z", type=float, default=2.0, help="clear: |paired mean difference| > z standard errors")
    ap.add_argument("--warmup", type=int, default=8, help="warm-up self-play games for the facts' average")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    games = list(range(args.lo, min(args.hi or args.games, args.games)))
    w = max(1, min(args.workers, len(games)))
    with ProcessPoolExecutor(w) as ex:
        parts = list(ex.map(work, [args] * w, [games[k::w] for k in range(w)]))
    done = sorted((g for p in parts for g in p), key=lambda g: (g["seed"], g["gen_seat"]))
    with open(args.out, "w") as f:
        for g in done:
            f.write(json.dumps(g) + "\n")
    print(summarize(done))


if __name__ == "__main__":
    main()
