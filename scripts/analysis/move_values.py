"""Which moves change the game? The value head's estimate before and after each main-phase move.

A checkpoint plays itself (greedy, seeded). At every main-phase decision the acting player's value
head gives V (its win estimate, in [-1, 1]); after the move, the next decision's V is read from the
same player's side (negated if the opponent is to move). The move's value is the change, halved to
win-rate points. Moves are grouped by kind:
  play <card>          a card from hand (trainer, Pokémon, tool, stadium)
  attach <energy>      an energy attachment
  ability <Pokémon>    an ability
  attack <attacker>    an attack (by the Active Pokémon's name)
  retreat / end turn
Each group reports how often the move is chosen, its mean change, and the share of times it moves
the estimate by 10+ points either way. Sub-prompts after a move (targets, searches) belong to it:
the "after" value is read at the next main-phase decision or the opponent's first decision.

    HAND_SCOPE_DECK=absol uv run python scripts/analysis/move_values.py CHECKPOINT.pt GAMES WORKERS OUT.json
"""
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

SEED0 = 7_700_000
SEL_MAIN = 0
# MOVE_VALUES_SAME_PLAYER=1: read every "after" value from the mover's own next main-phase decision
# (its next turn, for a move that ends the turn), so the value head's self-optimism cancels; moves
# that end the turn then also carry the opponent's turn. The game's result closes each seat's last move.
import os
SAME_PLAYER = os.environ.get("MOVE_VALUES_SAME_PLAYER") == "1"


def _label(obs, opt, names):
    cur = obs["current"]
    me, P = cur["yourIndex"], cur["players"]

    def card(area, i):
        zone = {2: "hand", 3: "discard", 4: "active", 5: "bench"}.get(area)
        z = (P[me].get(zone) or []) if zone else []
        c = z[i] if i is not None and i < len(z) else None
        return names.get(c["id"], str(c["id"])) if c else "?"

    t = opt.get("type")
    if t == 7:
        return "play " + card(2, opt.get("index"))
    if t == 8:
        return "attach " + card(2, opt.get("index"))
    if t == 10:
        return "ability " + card(opt.get("area"), opt.get("index"))
    if t == 12:
        return "retreat"
    if t == 13:
        return "attack " + card(4, 0)
    if t == 14:
        return "end turn"
    return f"other (type {t})"


def work(path, idx):
    import torch
    torch.set_num_threads(1)
    from hand_scope.decks import ABSOL_CARD_IDS, DECK as D
    from hand_scope.engine import Game
    from hand_scope.rl import model as M
    from hand_scope.rl.features import Flat
    from hand_scope.rl.model import to_torch
    from hand_scope.rl.play import SeatView
    names = {v: k for k, v in ABSOL_CARD_IDS.items()}
    m = M.load(path)
    rows = []
    for gi in idx:
        views = [SeatView(m), SeatView(m)]
        pending = None  # (seat, v_before, label, turn) of the last main-phase move
        pend = [None, None]  # same-player mode: each seat's last move, (v_before, label, turn)
        with Game(D, D, seed=SEED0 + gi) as g:
            while not g.done:
                obs = g.obs
                if obs.get("select") is None:
                    g.select(D)
                    continue
                seat = g.to_move
                views[seat].observe(obs)
                frame = g.current_frame() if views[seat].oracle else None
                picks, v_now, first = [], None, None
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
                    if v_now is None:
                        v_now = float(value[0])
                    c = enc.choices[int(logits[0][: len(enc.choices)].argmax())]
                    if first is None:
                        first = c
                    if c < 0:
                        sel = picks
                        break
                    picks.append(c)
                main = obs["select"]["type"] == SEL_MAIN and len(obs["select"]["option"]) >= 1
                if SAME_PLAYER:
                    # Close each seat's last move at that seat's own next main-phase decision.
                    if main and v_now is not None and pend[seat] is not None:
                        v0, lab, turn = pend[seat]
                        rows.append({"label": lab, "delta": (v_now - v0) / 2, "turn": turn, "before": (v0 + 1) / 2, "seat": seat})
                        pend[seat] = None
                    if main and v_now is not None and first is not None and first >= 0:
                        pend[seat] = (v_now, _label(obs, obs["select"]["option"][first], names), obs["current"]["turn"])
                    g.select(sel)
                    continue
                # Close the previous main-phase move at the next main decision or the opponent's first one.
                if pending is not None and v_now is not None and (main or seat != pending[0]):
                    p_seat, v0, lab, turn = pending
                    v1 = v_now if seat == p_seat else -v_now
                    rows.append({"label": lab, "delta": (v1 - v0) / 2, "turn": turn, "before": (v0 + 1) / 2})
                    pending = None
                if main and v_now is not None and first is not None and first >= 0:
                    pending = (seat, v_now, _label(obs, obs["select"]["option"][first], names), obs["current"]["turn"])
                g.select(sel)
            if SAME_PLAYER:  # each seat's last move: the result is its "after" value
                for s, pe in enumerate(pend):
                    if pe is not None:
                        v0, lab, turn = pe
                        v1 = 0.0 if g.result == 2 else (1.0 if g.result == s else -1.0)
                        rows.append({"label": lab, "delta": (v1 - v0) / 2, "turn": turn, "before": (v0 + 1) / 2, "seat": s})
            elif pending is not None:  # the game ended on that move: the result is the "after" value
                p_seat, v0, lab, turn = pending
                v1 = 0.0 if g.result == 2 else (1.0 if g.result == p_seat else -1.0)
                rows.append({"label": lab, "delta": (v1 - v0) / 2, "turn": turn, "before": (v0 + 1) / 2})
    return rows


def summarize(rows, min_n=30):
    by = defaultdict(list)
    for r in rows:
        by[r["label"]].append(r["delta"])
    n_all = len(rows)
    out = []
    for lab, d in by.items():
        d = np.array(d)
        if len(d) < min_n:
            continue
        out.append({"move": lab, "n": len(d), "share": len(d) / n_all, "mean": float(d.mean()),
                    "mean_abs": float(np.abs(d).mean()), "big": float(np.mean(np.abs(d) >= 0.10))})
    return sorted(out, key=lambda r: -r["mean_abs"])


if __name__ == "__main__":
    path, n, w, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    with ProcessPoolExecutor(w) as ex:
        rows = [r for part in ex.map(work, [path] * w, [list(range(k, n, w)) for k in range(w)]) for r in part]
    table = summarize(rows)
    print(f"{len(rows)} main-phase moves from {n} games")
    print(f"{'move':38} {'times':>6} {'share':>6} {'mean change':>12} {'mean |change|':>14} {'|change| >= 10':>15}")
    for r in table:
        print(f"{r['move'][:38]:38} {r['n']:6d} {r['share']:6.1%} {r['mean']:+12.1%} {r['mean_abs']:14.1%} {r['big']:15.1%}")
    json.dump({"games": n, "moves": len(rows), "table": table}, open(out, "w"), indent=1)
