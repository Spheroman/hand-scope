"""What are the policy's suspected mistakes worth, against itself and against an opponent that punishes?

The decision types come from a human player's flags on the lookahead bot (Dragapult mirror):

  setup_ex      setup: benching Fezandipiti ex / Meowth ex at the start
                (alternative: the same bench without the ex)
  early_ex      own turns 1-2: playing Fezandipiti ex / Meowth ex from hand
                (alternative: the policy's best other option)
  promote_budew choose a new Active with Budew available, when the policy promotes something else
                (alternative: Budew, which has free retreat)
  damage_target placing damage counters, when the policy's top two targets are both plausible
                (p2 >= 0.05; alternative: its second choice)

Seeded games are played with the greedy policy in one seat (`self`: in both seats; `heuristic`:
against heuristic_v5, which gusts benched exes). At the first decision of each type in a game, the
game is replayed to that decision (same seed and earlier choices) and both moves are played out to
the end, with the same agents. The paired outcome difference (policy's move minus the alternative,
for the deciding seat) is the move's actual worth. Engine randomness after the branch comes from the
game's own seeded stream, so the two branches share it where they stay in step.

    uv run python scripts/analysis/mistake_branch.py MODEL.pt GAMES WORKERS OUT.json [OPPONENT LO HI]

With OPPONENT (self / heuristic) and a game range [LO, HI), it plays only that slice and writes its
rows to OUT (one task of a job array); `summarize_files` combines slices.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

FEZ, MEOWTH, BUDEW = 140, 1071, 235
EXES = (FEZ, MEOWTH)
SEL_CARD, SEL_MAIN = 1, 0
CTX_SETUP_BENCH, CTX_NEW_ACTIVE, CTX_DAMAGE = 2, 4, (13, 14)
AREA_KEY = {2: "hand", 3: "discard", 4: "active", 5: "bench"}
KINDS = ("setup_ex", "early_ex", "promote_budew", "damage_target")


def _card(obs, o):
    pi = o.get("playerIndex", obs["current"]["yourIndex"])
    zone = obs["current"]["players"][pi].get(AREA_KEY.get(o.get("area"), ""), None) or []
    i = o.get("index", 0)
    return zone[i]["id"] if i < len(zone) and zone[i] else None


class Policy:
    """Greedy policy over raw observations, plus its ranked first-pick probabilities."""

    def __init__(self, model, deck):
        from hand_scope.rl.play import policy_agent
        self.m, self.deck, self.agent = model, deck, policy_agent(model, deck)

    def __call__(self, obs):
        return self.agent(obs)

    def ranked(self, obs):
        import torch
        from hand_scope.rl.features import Flat
        from hand_scope.rl.model import to_torch
        from hand_scope.rl.play import _pending
        kind, enc = _pending(obs, [], self.deck)
        if kind != "choose":
            return []
        with torch.no_grad():
            logits = self.m(to_torch(Flat.stack([enc]).padded()))[0][0]
        p = torch.softmax(logits[: len(enc.choices)], -1).numpy()
        return sorted(((enc.choices[i], float(p[i])) for i in range(len(enc.choices))), key=lambda x: -x[1])


def _target(obs, choice, pol, seen):
    """(kind, alternative selection, p(choice), p(alternative)) if this decision is a target."""
    s, cur = obs["select"], obs["current"]
    me, t, ctx = cur["yourIndex"], cur["turn"], s.get("context")
    opts = s["option"]
    if "setup_ex" not in seen and s["type"] == SEL_CARD and ctx == CTX_SETUP_BENCH:
        if any(_card(obs, opts[c]) in EXES for c in choice):
            alt = [c for c in choice if _card(obs, opts[c]) not in EXES]
            if len(alt) >= s["minCount"]:
                return "setup_ex", alt, None, None
    if "early_ex" not in seen and s["type"] == SEL_MAIN and 1 <= t <= 4 and len(choice) == 1:
        o = opts[choice[0]]
        if o.get("type") == 7 and _card(obs, {"area": 2, "index": o.get("index", 0), "playerIndex": me}) in EXES:
            rk = pol.ranked(obs)
            p = dict(rk)
            for c, pc in rk:
                oc = opts[c] if c >= 0 else None
                if c >= 0 and not (oc.get("type") == 7 and _card(obs, {"area": 2, "index": oc.get("index", 0), "playerIndex": me}) in EXES):
                    return "early_ex", [c], p.get(choice[0]), pc
    if "promote_budew" not in seen and s["type"] == SEL_CARD and ctx == CTX_NEW_ACTIVE and len(choice) == 1:
        ids = [_card(obs, o) for o in opts]
        if BUDEW in ids and ids[choice[0]] != BUDEW:
            p = dict(pol.ranked(obs))
            b = ids.index(BUDEW)
            return "promote_budew", [b], p.get(choice[0]), p.get(b)
    if "damage_target" not in seen and s["type"] == SEL_CARD and ctx in CTX_DAMAGE and len(choice) == 1 and len(opts) >= 2:
        rk = pol.ranked(obs)
        if len(rk) >= 2 and rk[0][0] == choice[0] and rk[1][1] >= 0.05 and rk[1][0] >= 0:
            return "damage_target", [rk[1][0]], rk[0][1], rk[1][1]
    return None


def _play(deck, seed, agents, script, branch=None):
    """Replay `script` (seat, selection) from the seed, optionally replace the next decision with
    `branch`, then play to the end with `agents`. Scripted seats are also asked (and must agree)
    during the replay, so stateful agents stay in step."""
    from hand_scope.engine import Game
    with Game(deck, deck, seed=seed) as g:
        for seat, sel in script:
            assert g.to_move == seat
            if agents[seat].stateful:
                assert agents[seat](g.obs) == sel, "replay went out of step"
            g.select(sel)
        if branch is not None:
            if agents[g.to_move].stateful:
                agents[g.to_move](g.obs)  # keep its state as if it had decided here
            g.select(branch)
        while not g.done:
            g.select(agents[g.to_move](g.obs))
        return g.result


class Seat:
    def __init__(self, fn, stateful):
        self.fn, self.stateful = fn, stateful

    def __call__(self, obs):
        return self.fn(obs)


def work(path, opponent, games):
    import torch
    torch.set_num_threads(1)
    from hand_scope.baselines import resolve
    from hand_scope.decks import DRAGAPULT_DECK as D
    from hand_scope.engine import Game
    from hand_scope.rl import model as M
    pol = Policy(M.load(path), D)
    rows = []
    for gi in games:
        seed = 500_000 + gi
        me = gi % 2  # the policy's seat against the heuristic

        def agents():
            if opponent == "self":
                return [Seat(pol, False), Seat(pol, False)]
            f, deck = resolve("heuristic_v5")
            h = Seat(f(deck, seed=gi), True)
            return [Seat(pol, False), h] if me == 0 else [h, Seat(pol, False)]

        ag = agents()
        script, targets, seen = [], [], set()
        with Game(D, D, seed=seed) as g:
            while not g.done:
                obs, seat = g.obs, g.to_move
                choice = ag[seat](obs)
                if opponent == "self" or seat == me:
                    tg = _target(obs, choice, pol, seen)
                    if tg:
                        seen.add(tg[0])
                        targets.append((len(script), seat, choice) + tg)
                script.append((seat, list(choice)))
                g.select(choice)
        for k, seat, choice, kind, alt, pc, pa in targets:
            r_policy = _play(D, seed, agents(), script[:k], choice)
            r_alt = _play(D, seed, agents(), script[:k], alt)
            sc = lambda r: 0.5 if r == 2 else float(r == seat)
            rows.append({"game": gi, "kind": kind, "turn": None, "p_choice": pc, "p_alt": pa,
                         "policy": sc(r_policy), "alt": sc(r_alt)})
    return rows


def summarize(rows):
    out = {}
    for kind in KINDS:
        r = [x for x in rows if x["kind"] == kind]
        if not r:
            continue
        d = np.array([x["policy"] - x["alt"] for x in r])
        se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
        pc = [x["p_choice"] for x in r if x["p_choice"] is not None]
        pa = [x["p_alt"] for x in r if x["p_alt"] is not None]
        out[kind] = {"n": len(r), "policy_minus_alt": float(d.mean()), "ci95": float(1.96 * se),
                     "policy_win": float(np.mean([x["policy"] for x in r])), "alt_win": float(np.mean([x["alt"] for x in r])),
                     "branches_differ": float(np.mean(d != 0)),
                     "mean_p_choice": float(np.mean(pc)) if pc else None, "mean_p_alt": float(np.mean(pa)) if pa else None}
    return out


def summarize_files(paths):
    """Combine slice files: {opponent: summary}."""
    rows = {}
    for p in paths:
        d = json.load(open(p))
        rows.setdefault(d["opponent"], []).extend(d["rows"])
    return {opp: summarize(r) for opp, r in rows.items()}


if __name__ == "__main__":
    path, n, w, dst = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    if len(sys.argv) > 5:
        opp, lo, hi = sys.argv[5], int(sys.argv[6]), int(sys.argv[7])
        games = list(range(lo, min(hi, n)))
        with ProcessPoolExecutor(w) as ex:
            parts = list(ex.map(work, [path] * w, [opp] * w, [games[k::w] for k in range(w)]))
        json.dump({"model": path, "opponent": opp, "games": [lo, hi], "rows": [r for p in parts for r in p]}, open(dst, "w"))
        sys.exit(0)
    res = {}
    with ProcessPoolExecutor(w) as ex:
        for opp in ("self", "heuristic"):
            parts = list(ex.map(work, [path] * w, [opp] * w, [list(range(k, n, w)) for k in range(w)]))
            rows = [r for p in parts for r in p]
            res[opp] = {"summary": summarize(rows), "rows": rows}
            print(f"== vs {opp}", flush=True)
            for kind, s in res[opp]["summary"].items():
                print(f"  {kind:14} n={s['n']:4}  policy move {s['policy_win']:.1%} vs alternative {s['alt_win']:.1%}"
                      f"  diff {s['policy_minus_alt']:+.1%} +-{s['ci95']:.1%}  (outcome differs in {s['branches_differ']:.0%};"
                      f" p(choice) {s['mean_p_choice'] or float('nan'):.2f}, p(alt) {s['mean_p_alt'] or float('nan'):.2f})", flush=True)
    json.dump(res, open(dst, "w"))
