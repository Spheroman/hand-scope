"""Card selection vs agency, turn by turn, within one deck.

For each of a player's own turns (turn >= 1, decisions made by the turn player only): the number of
cards that entered the hand during the turn (draw and search effects, not the start-of-turn draw)
and the bits of choice in that turn (as in agency.py). Prints their correlation, the slope in bits
per extra card, and mean bits by number of new cards (8 = 8 or more).

    HAND_SCOPE_DECK=absol CABT_LIB=build/libcg.dylib uv run python scripts/analysis/agency_selection.py \\
        ppo:results/absol-long/models/arm1-s0-it20000.pt 500
"""
import sys, math, collections
sys.path.insert(0, "scripts/analysis")
from agency import choices
from hand_scope.baselines import resolve
from hand_scope.engine import Game
spec, games = sys.argv[1], int(sys.argv[2])
factory, deck = resolve(spec)
rows = []  # (new cards into hand during the turn, bits, decisions)
for sd in range(games):
    ag = (factory(deck, seed=sd), factory(deck, seed=sd + 1))
    T = {}
    with Game(deck, deck, seed=sd) as g:
        k = 0
        while not g.done and k < 20000:
            o = g.obs; c, s = o["current"], o["select"]; me, t = c["yourIndex"], c["turn"]
            fp = c["firstPlayer"]
            tp = fp if t % 2 == 1 else 1 - fp
            if s is not None and t >= 1 and fp >= 0 and me == tp:
                hand = {x["serial"] for x in c["players"][me].get("hand") or []}
                a = T.setdefault((me, t), {"start": hand, "seen": set(hand), "bits": 0.0, "dec": 0})
                a["seen"] |= hand
                a["bits"] += math.log2(choices(len(s["option"]), s.get("minCount", 1), s.get("maxCount", 1))); a["dec"] += 1
            g.select(ag[me](o)); k += 1
    for a in T.values():
        rows.append((len(a["seen"] - a["start"]), a["bits"], a["dec"]))
def corr(x, y):
    mx, my = sum(x)/len(x), sum(y)/len(y)
    sxy = sum((a-mx)*(b-my) for a, b in zip(x, y)); sx = sum((a-mx)**2 for a in x); sy = sum((b-my)**2 for b in y)
    return sxy / math.sqrt(sx*sy), sxy / sx
nx = [r[0] for r in rows]; b = [r[1] for r in rows]; d = [r[2] for r in rows]
r, slope = corr(nx, b)
print(spec, "turns", len(rows), "mean new cards in turn %.2f" % (sum(nx)/len(nx)), "corr(new,bits) %.2f slope %.2f bits/card" % (r, slope), "corr(new,dec) %.2f" % corr(nx, d)[0])
by = collections.defaultdict(list)
for n, bb, _ in rows: by[min(n, 8)].append(bb)
print("  new cards -> mean bits:", " ".join(f"{k}:{sum(v)/len(v):.1f}(n={len(v)})" for k, v in sorted(by.items())))
