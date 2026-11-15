"""What is knowing the opponent's hand worth to a hand-written agent?

`heuristic_v5` plus up to three rules that read the opponent's true hand (from the engine's
full-information frame) at the decisions where hidden cards should matter. Every other decision is
heuristic_v5's own. Each variant plays plain heuristic_v5 over seeded, seat-alternated games.

  A  damage counters: heuristic_v5 always chips benched Dreepy / Drakloak "to deny evolutions";
     with the oracle it denies only when the opponent holds the evolution (Drakloak / Dragapult ex),
     otherwise it puts the counters where a KO is closest.
  B  hand disruption (Unfair Stamp, Judge, Special Red Card): skipped when the opponent's hand holds
     nothing it is meant to deny (no Boss's Orders, Drakloak or Dragapult ex, or Energy its
     Dragapult line is missing); played as heuristic_v5 would otherwise.
  C  Crushing Hammer: among the opponent's Energy, discard a type its hand can't replace first.
  D  play around Boss's Orders: don't play Fezandipiti ex or Meowth ex from hand when the opponent
     holds Boss's Orders and has 2 or fewer prizes left (a gusted KO on that 2-prizer wins it).
  N  the same caution without the oracle: whenever the opponent has 2 or fewer prizes left.
  P2 / P4 / PA  conservative, no oracle: don't play Fezandipiti ex / Meowth ex while neither is in
     play, when the opponent has <= 2 / <= 4 prizes left / ever.
  B2 / B4  the same, only when the opponent also holds Boss's Orders (oracle).
Variants are given as space-separated rule sets; a set like "B4" or "A+C" combines rules.

    uv run python scripts/analysis/oracle_heuristic.py GAMES WORKERS [variants...]   # e.g. A B C ABC
"""
import copy
import sys
from concurrent.futures import ProcessPoolExecutor

H = None  # the heuristic_v5 module, loaded in each worker


def _load():
    global H
    if H is None:
        from hand_scope.baselines import heuristic_v5
        H = heuristic_v5
    return H


def _opp_hand(frame, me):
    return [c["id"] for c in frame["current"]["players"][1 - me]["hand"] if c]


def _hand_matters(hand, opp):
    h = set(hand)
    if h & {H.BOSS_ORDERS, H.DRAGAPULT_EX, H.DRAKLOAK}:
        return True
    missing = set()
    for p in H._board(opp):
        if p["id"] in H.DRAGAPULT_LINE:
            missing |= H.PHANTOM_DIVE_COST - set(p.get("energies", []))
    return bool(h & missing)


CHANGED = {k: 0 for k in ("A", "B", "C", "D", "N", "P2", "P4", "PA", "B2", "B4", "decisions")}


def rule_set(rules: str) -> set[str]:
    """'ABC' -> {A, B, C}; 'B4+A' -> {B4, A}; 'P2' -> {P2}."""
    if not rules:
        return set()
    if "+" in rules or rules in CHANGED:
        return set(rules.split("+"))
    return set(rules)


def oracle_agent(rules, seed):
    _load()
    rules = rule_set(rules)
    base = H.heuristic_agent(H.DRAGAPULT_DECK, seed=seed)

    def act(obs, frame):
        s = obs["select"]
        if s is None:
            return base(obs)
        me_i = obs["current"]["yourIndex"]
        players = obs["current"]["players"]
        options = s["option"]
        hand = _opp_hand(frame, me_i)
        opp = players[1 - me_i]
        CHANGED["decisions"] += 1

        # A: damage counters on the opponent's Pokemon
        if "A" in rules and s["type"] == H.SEL_CARD and s.get("context") in (H.CTX_DAMAGE_COUNTER, H.CTX_DAMAGE_COUNTER_ANY) \
                and not all(o.get("playerIndex") == me_i for o in options):
            remaining = max(s.get("remainDamageCounter", 0), 1)

            def rank(i):
                o = options[i]
                if o.get("playerIndex") == me_i:
                    return (-1, 0.0, 0.0)
                p = H._get_pokemon_at(players[o.get("playerIndex", 1 - me_i)], o.get("area"), o.get("index", 0))
                if p is None or p["hp"] <= 0:
                    return (-1, 0.0, 0.0)
                needed = (p["hp"] + 9) // 10
                value = H._prizes_for(p) + (0.5 if p["id"] in H.DRAGAPULT_LINE else 0.0)
                if needed <= remaining:
                    return (2, value, -needed)
                deny = 1 if (p["id"] == H.DREEPY and H.DRAKLOAK in hand) or (p["id"] == H.DRAKLOAK and H.DRAGAPULT_EX in hand) else 0
                return (1, deny, -needed)

            pick = [max(range(len(options)), key=rank)]
            CHANGED["A"] += pick != base(obs)
            return pick

        # C: Crushing Hammer's energy choice (the options are the opponent's Energy)
        if "C" in rules and s["type"] == H.SEL_ENERGY and all(o.get("playerIndex") == 1 - me_i for o in options):
            def rank(i):
                o = options[i]
                p = H._get_pokemon_at(opp, o.get("area"), o.get("index", 0))
                if p is None:
                    return (0, 0, 0)
                energies = p.get("energies", [])
                e = energies[o.get("energyIndex", 0)] if o.get("energyIndex", 0) < len(energies) else None
                breaks_dive = e in H.PHANTOM_DIVE_COST and energies.count(e) == 1
                irreplaceable = e is not None and e not in hand
                return (H._attack_level(p), breaks_dive and irreplaceable, breaks_dive)

            pick = sorted(range(len(options)), key=rank, reverse=True)[: max(s["minCount"], 1)]
            CHANGED["C"] += pick != base(obs)
            return pick

        choice = base(obs)

        # D / N: don't bench a 2-prize ex into a game-winning Boss's Orders KO
        for rule in ("D", "N"):
            if rule in rules and s["type"] == H.SEL_MAIN and len(choice) == 1:
                o = options[choice[0]]
                if o["type"] == H.OPT_PLAY and H._hand_ids(obs)[o["index"]] in (H.FEZANDIPITI_EX, H.MEOWTH_EX) \
                        and len(opp.get("prize") or []) <= 2 and (rule == "N" or H.BOSS_ORDERS in hand):
                    keep = [i for i in range(len(options)) if i != choice[0]]
                    obs2 = copy.copy(obs)
                    obs2["select"] = dict(s, option=[options[i] for i in keep])
                    CHANGED[rule] += 1
                    return [keep[base(obs2)[0]]]

        # P* / B*: conservative with 2-prize ex while none is in play
        for rule, limit, oracle in (("P2", 2, False), ("P4", 4, False), ("PA", 6, False), ("B2", 2, True), ("B4", 4, True)):
            if rule in rules and s["type"] == H.SEL_MAIN and len(choice) == 1:
                o = options[choice[0]]
                mine = players[me_i]
                in_play = any(p["id"] in (H.FEZANDIPITI_EX, H.MEOWTH_EX) for p in H._board(mine))
                if o["type"] == H.OPT_PLAY and H._hand_ids(obs)[o["index"]] in (H.FEZANDIPITI_EX, H.MEOWTH_EX) \
                        and not in_play and len(opp.get("prize") or []) <= limit and (not oracle or H.BOSS_ORDERS in hand):
                    keep = [i for i in range(len(options)) if i != choice[0]]
                    obs2 = copy.copy(obs)
                    obs2["select"] = dict(s, option=[options[i] for i in keep])
                    CHANGED[rule] += 1
                    return [keep[base(obs2)[0]]]

        # B: veto a disruption play into a hand that holds nothing that matters
        if "B" in rules and s["type"] == H.SEL_MAIN and len(choice) == 1:
            o = options[choice[0]]
            if o["type"] == H.OPT_PLAY and H._hand_ids(obs)[o["index"]] in (H.UNFAIR_STAMP, H.JUDGE, H.SPECIAL_RED_CARD) \
                    and not _hand_matters(hand, opp):
                keep = [i for i in range(len(options)) if i != choice[0]]
                obs2 = copy.copy(obs)
                obs2["select"] = dict(s, option=[options[i] for i in keep])
                CHANGED["B"] += 1
                return [keep[base(obs2)[0]]]
        return choice

    return act


def work(rules, idx):
    _load()
    for k in CHANGED:
        CHANGED[k] = 0
    from hand_scope.engine import Game
    score, stats = 0.0, 0
    for i in idx:
        plain = H.heuristic_agent(H.DRAGAPULT_DECK, seed=2 * i + 1)
        oracle = oracle_agent(rules, seed=2 * i)
        seat = i % 2
        with Game(H.DRAGAPULT_DECK, H.DRAGAPULT_DECK, seed=60_000 + i // 2) as g:
            while not g.done:
                if g.to_move == seat:
                    g.select(oracle(g.obs, g.current_frame()))
                else:
                    g.select(plain(g.obs))
            r = g.result
        score += 0.5 if r == 2 else float(r == seat)
    return score, dict(CHANGED)


if __name__ == "__main__":
    from hand_scope.stats import wilson
    n, w = int(sys.argv[1]), int(sys.argv[2])
    variants = sys.argv[3:] or ["none", "A", "B", "C", "ABC"]
    with ProcessPoolExecutor(w) as ex:
        for v in variants:
            rules = "" if v == "none" else v
            res = list(ex.map(work, [rules] * w, [list(range(k, n, w)) for k in range(w)]))
            s = sum(r[0] for r in res)
            ch = {k: sum(r[1][k] for r in res) for k in res[0][1]}
            lo, hi = wilson(s / n, n)
            fired = ", ".join(f"{k} changed {ch[k]} ({ch[k] / n:.2f}/game)" for k in sorted(rule_set(rules)) if k in ch)
            print(f"rules {v:5} vs heuristic_v5: {s / n:6.1%}  [{lo:.1%}, {hi:.1%}]  n={n}  {fired}", flush=True)
