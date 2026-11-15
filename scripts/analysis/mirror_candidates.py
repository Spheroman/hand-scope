"""Candidate mirror decks for "hidden-hand knowledge matters": engine check and card-selection stats.

For each candidate list (and the Dragapult list, as the reference) this builds a Game with the deck
on both sides, plays GAMES mirror games per agent (`random`: uniform over options; `eager`: a
deck-agnostic agent that plays every card / attachment / evolution / ability it can, then attacks,
and only ends the turn when nothing else is left; for Dragapult also the heuristic_v5 baseline),
and reports per player-turn:

  drawn      cards drawn (Draw log entries), the turn's draw included
  tutored    cards moved into the hand from another zone (search, discard recovery, ...)
  gained     drawn + tutored
  types      distinct card types among `gained`
  turnover   share of the hand at the start of the turn that was not in hand at the start of
             the player's previous turn
  known      share of the opponent's hand the acting player can name from the public log
             (`belief.HandTracker`: cards moved into the hand face up, e.g. searched with a
             reveal or put back after a hand reveal)

Lists follow tournament results on Limitless (see the comments); card ids are the engine's.

    uv run python scripts/analysis/mirror_candidates.py [GAMES] [WORKERS]
"""
from __future__ import annotations

import collections
import random
import sys
from concurrent.futures import ProcessPoolExecutor

# (card id, count, name). Ids from the engine's card definitions.
GRIMMSNARL = [  # Grayson Lang, Regional Louisville 2026-10-10 (78th), "Grimmsnarl Froslass"
    (112, 4, "Munkidori"), (646, 3, "Marnie's Impidimp"), (647, 3, "Marnie's Morgrem"),
    (648, 2, "Marnie's Grimmsnarl ex"), (860, 3, "Snorunt"), (104, 2, "Froslass"),
    (255, 1, "Maractus"), (343, 1, "Shaymin"), (122, 1, "Tatsugiri"), (858, 1, "Psyduck"),
    (235, 1, "Budew"),
    (1227, 4, "Lillie's Determination"), (1428, 3, "Gwynn"), (1182, 3, "Boss's Orders"),
    (1219, 2, "Team Rocket's Petrel"),
    (1152, 4, "Poké Pad"), (1097, 3, "Night Stretcher"), (1086, 2, "Buddy-Buddy Poffin"),
    (1080, 1, "Unfair Stamp"), (1413, 1, "Special Red Card"), (1079, 1, "Rare Candy"),
    (1116, 1, "Energy Switch"), (1174, 1, "Air Balloon"),
    (1259, 3, "Spikemuth Gym"), (1256, 1, "Team Rocket's Watchtower"),
    (7, 8, "Basic {D} Energy"),
]
MEGA_ABSOL = [  # Rob van de Vijver, Regional Nice 2026-10-17 (7th), "Absol / Audino"
    (112, 4, "Munkidori"), (1006, 2, "Mega Audino ex"), (687, 2, "Mega Absol ex"), (858, 1, "Psyduck"),
    (117, 1, "Cornerstone Mask Ogerpon ex"), (141, 1, "Pecharunt ex"), (689, 1, "Yveltal"),
    (184, 1, "Latias ex"),
    (1182, 4, "Boss's Orders"), (1219, 4, "Team Rocket's Petrel"), (1227, 3, "Lillie's Determination"),
    (1205, 1, "Cyrano"), (1204, 1, "Lisia's Appeal"), (1197, 1, "Xerosic's Machinations"),
    (1134, 4, "Team Rocket's Transceiver"), (1122, 4, "Pokégear 3.0"), (1413, 3, "Special Red Card"),
    (1116, 3, "Energy Switch"), (1147, 2, "Jumbo Ice Cream"), (1097, 2, "Night Stretcher"),
    (1126, 1, "Precious Trolley"), (1119, 1, "Energy Search"),
    (1256, 2, "Team Rocket's Watchtower"),
    (7, 8, "Basic {D} Energy"), (5, 2, "Basic {P} Energy"), (6, 1, "Basic {F} Energy"),
]
CRUSTLE = [  # Miloslav Posledni, Regional Gdansk 2026-10-31 (4th); Pokémon Center Lady is not
    # in the engine pool: -1 Pokémon Center Lady, +1 Potion.
    (756, 4, "Mega Kangaskhan ex"), (344, 3, "Dwebble"), (345, 3, "Crustle"),
    (1182, 4, "Boss's Orders"), (1219, 4, "Team Rocket's Petrel"), (1227, 3, "Lillie's Determination"),
    (1198, 3, "Crispin"), (1186, 2, "Eri"), (1225, 2, "Hilda"), (1197, 1, "Xerosic's Machinations"),
    (1147, 4, "Jumbo Ice Cream"), (1122, 3, "Pokégear 3.0"), (1086, 2, "Buddy-Buddy Poffin"),
    (1123, 1, "Switch"), (1121, 1, "Ultra Ball"), (1159, 1, "Hero's Cape"), (1117, 1, "Potion"),
    (1267, 1, "Lumiose City"), (1245, 1, "Festival Grounds"), (1430, 1, "Prism Tower"),
    (11, 4, "Mist Energy"), (18, 4, "Grow Grass Energy"), (14, 2, "Spiky Energy"),
    (5, 1, "Basic {P} Energy"), (7, 1, "Basic {D} Energy"), (6, 1, "Basic {F} Energy"),
    (2, 1, "Basic {R} Energy"), (1, 1, "Basic {G} Energy"),
]
MEGA_LUCARIO = [  # Charlie F., Regional Gdansk JR 2026-10-31 (3rd); Mew ex is not in the engine
    # pool: -1 Mew ex, +1 Fezandipiti ex.
    (333, 3, "Riolu"), (678, 3, "Mega Lucario ex"), (676, 3, "Solrock"), (675, 2, "Lunatone"),
    (65, 2, "Dunsparce"), (66, 2, "Dudunsparce"), (306, 1, "Dudunsparce ex"), (140, 1, "Fezandipiti ex"),
    (1227, 4, "Lillie's Determination"), (1182, 3, "Boss's Orders"), (1213, 3, "Judge"),
    (1152, 4, "Poké Pad"), (1142, 4, "Fighting Gong"), (1141, 4, "Premium Power Pro"),
    (1121, 3, "Ultra Ball"), (1086, 3, "Buddy-Buddy Poffin"), (1123, 2, "Switch"), (1159, 1, "Hero's Cape"),
    (1252, 2, "Gravity Mountain"),
    (6, 8, "Basic {F} Energy"), (20, 2, "Rock Fighting Energy"),
]
ROCKET_MEWTWO = [  # Evan Fu, Regional Baltimore 2026-09-19 (36th)
    (400, 4, "Team Rocket's Tarountula"), (401, 4, "Team Rocket's Spidops"), (431, 2, "Team Rocket's Mewtwo ex"),
    (414, 2, "Team Rocket's Articuno"), (434, 2, "Team Rocket's Mimikyu"), (272, 1, "Lillie's Clefairy ex"),
    (1216, 4, "Team Rocket's Ariana"), (1227, 3, "Lillie's Determination"), (1218, 3, "Team Rocket's Giovanni"),
    (1220, 2, "Team Rocket's Proton"),
    (1134, 4, "Team Rocket's Transceiver"), (1121, 4, "Ultra Ball"), (1097, 3, "Night Stretcher"),
    (1094, 1, "Bug Catching Set"), (1119, 1, "Energy Search"), (1116, 1, "Energy Switch"),
    (1122, 1, "Pokégear 3.0"), (1092, 1, "Secret Box"), (1156, 2, "Lucky Helmet"), (1175, 1, "Brave Bangle"),
    (1430, 2, "Prism Tower"), (1257, 1, "Team Rocket's Factory"),
    (1, 6, "Basic {G} Energy"), (15, 4, "Team Rocket's Energy"), (5, 1, "Basic {P} Energy"),
]


def expand(spec):
    deck = [cid for cid, n, _ in spec for _ in range(n)]
    assert len(deck) == 60, (len(deck), spec[0])
    return deck


def decks():
    from hand_scope.decks import DRAGAPULT_DECK
    return {"dragapult": DRAGAPULT_DECK, "grimmsnarl": expand(GRIMMSNARL), "mega_absol": expand(MEGA_ABSOL),
            "crustle": expand(CRUSTLE), "mega_lucario": expand(MEGA_LUCARIO), "rocket_mewtwo": expand(ROCKET_MEWTWO)}


OPT_PLAY, OPT_ATTACH, OPT_EVOLVE, OPT_ABILITY, OPT_ATTACK, OPT_END = 7, 8, 9, 10, 13, 14


def make_agent(kind, deck, rng):
    if kind == "heuristic":  # the Dragapult-specific baseline, as a reference for competent play
        from hand_scope.baselines import heuristic_v5 as H
        return H.heuristic_agent(deck, seed=rng.randrange(2**31))

    def act(obs):
        s = obs["select"]
        if s is None:
            return deck
        opts = s["option"]
        n = min(s["maxCount"], len(opts))
        if kind == "eager" and s["type"] == 0:  # main phase
            dev = [i for i, o in enumerate(opts) if o["type"] in (OPT_PLAY, OPT_ATTACH, OPT_EVOLVE, OPT_ABILITY)]
            if dev:
                return [rng.choice(dev)]
            att = [i for i, o in enumerate(opts) if o["type"] == OPT_ATTACK]
            if att:
                return [rng.choice(att)]
            end = [i for i, o in enumerate(opts) if o["type"] == OPT_END]
            if end:
                return end[:1]
        if kind == "eager":  # take as many as allowed: more cards searched / attached
            n = s["maxCount"] if s["maxCount"] <= len(opts) else len(opts)
        return rng.sample(range(len(opts)), n)
    return act


def play(args):
    name, deck, kind, seeds = args
    from hand_scope.engine import EngineError, Game
    from hand_scope.rl.belief import HandTracker
    st = collections.defaultdict(list)
    res = collections.Counter()
    for sd in seeds:
        rng = random.Random(sd)
        agents = (make_agent(kind, deck, rng), make_agent(kind, deck, rng))
        try:
            g = Game(deck, deck)
        except EngineError as e:
            res["rejected: " + str(e)] += 1
            continue
        trackers = (HandTracker(), HandTracker())
        cur = [None, None]        # per-turn accumulators, opened by the player's TurnStart entry
        start_hand = [None, None]  # hand serials at the first decision of the previous own turn
        fresh = [False, False]     # a new turn began since the player's last decision
        steps = 0
        with g:
            while not g.done and steps < 5000:
                obs = g.obs
                c = obs["current"]
                me = c["yourIndex"]
                trackers[me].observe(obs)
                for e in obs.get("logs") or ():
                    if e.get("playerIndex") != me:
                        continue
                    t = e["type"]
                    if t == 2:  # TurnStart
                        if cur[me] is not None:
                            _flush(st, cur[me])
                        cur[me] = {"drawn": 0, "tutored": 0, "types": set()}
                        fresh[me] = True
                    elif cur[me] is not None and (t == 4 or (t == 6 and e.get("toArea") == 2 and e.get("fromArea") != 2)):
                        cur[me]["drawn" if t == 4 else "tutored"] += 1
                        if e.get("cardId") is not None:
                            cur[me]["types"].add(e["cardId"])
                hand = {x["serial"] for x in c["players"][me].get("hand") or []}
                if fresh[me]:
                    if start_hand[me] is not None and hand:
                        st["turnover"].append(sum(s_ not in start_hand[me] for s_ in hand) / len(hand))
                    start_hand[me] = hand
                    fresh[me] = False
                oh = c["players"][1 - me]["handCount"]
                if oh:
                    st["known"].append(min(1.0, sum(trackers[me].known.values()) / oh))
                g.select(agents[me](obs))
                steps += 1
            for a in cur:
                if a is not None:
                    _flush(st, a)
            res["timeout" if not g.done else ("draw" if g.result == 2 else "finished")] += 1
            st["turns"].append(c["turn"])
    return name, kind, dict(st), res


def _flush(st, a):
    st["drawn"].append(a["drawn"])
    st["tutored"].append(a["tutored"])
    st["gained"].append(a["drawn"] + a["tutored"])
    st["types"].append(len(a["types"]))


def main():
    games = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    chunk = max(1, games // workers)
    jobs = []
    for name, deck in decks().items():
        for kind in ("random", "eager") + (("heuristic",) if name == "dragapult" else ()):
            for k in range(0, games, chunk):
                jobs.append((name, deck, kind, list(range(k, min(games, k + chunk)))))
    agg = collections.defaultdict(lambda: collections.defaultdict(list))
    res = collections.defaultdict(collections.Counter)
    with ProcessPoolExecutor(workers) as ex:
        for name, kind, st, r in ex.map(play, jobs):
            for k, v in st.items():
                agg[(name, kind)][k] += v
            res[(name, kind)] += r
    cols = ("turns", "drawn", "gained", "tutored", "types", "turnover", "known")
    print(f"{'deck':14} {'agent':7} {'games':>18} " + " ".join(f"{c:>8}" for c in cols))
    for (name, kind), st in agg.items():
        mean = {c: (sum(st[c]) / len(st[c]) if st[c] else float("nan")) for c in cols}
        r = res[(name, kind)]
        print(f"{name:14} {kind:7} {dict(r)!s:>18} " + " ".join(f"{mean[c]:8.2f}" for c in cols))


if __name__ == "__main__":
    main()
