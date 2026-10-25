# Frozen snapshot of hand_scope/agents.py — do not edit.
# Deck frozen retroactively with Dunsparce ID 305, the deck this snapshot was built on.
# heuristic_v2: gated/targeted Boss's Orders, KO-first Phantom Dive spread, targeted Crushing Hammer, supporter priorities

"""Baseline agents.

Agents use the Kaggle signature `agent(obs) -> list[int]`, where `obs` is the
observation dict, so the same function works with `hand_scope.Game` and with
a Kaggle submission. When `obs["select"]` is None the agent must return its
deck.
"""

from __future__ import annotations

import random
from collections.abc import Callable

DRAGAPULT_DECK: list[int] = [119, 119, 119, 119, 120, 120, 120, 120, 121, 121, 121, 112, 112, 235, 235, 305, 66, 1071, 140, 1227, 1227, 1227, 1227, 1182, 1182, 1182, 1198, 1198, 1240, 1213, 1086, 1086, 1086, 1086, 1152, 1152, 1152, 1152, 1120, 1120, 1120, 1121, 1121, 1121, 1097, 1097, 1097, 1080, 1413, 1260, 1260, 2, 2, 2, 5, 5, 5, 7, 7, 7]  # frozen with this snapshot

Agent = Callable[[dict], list[int]]

# ---------------------------------------------------------------------------
# Option / select type constants (from the cabt API docs)
# ---------------------------------------------------------------------------

# OptionType
OPT_PLAY = 7
OPT_ATTACH = 8
OPT_EVOLVE = 9
OPT_ABILITY = 10
OPT_RETREAT = 12
OPT_ATTACK = 13
OPT_END = 14

# SelectType
SEL_MAIN = 0
SEL_CARD = 1
SEL_ENERGY = 4
SEL_YES_NO = 9

# SelectContext
CTX_MAIN = 0
CTX_SETUP_ACTIVE = 1
CTX_SETUP_BENCH = 2
CTX_SWITCH = 3
CTX_TO_ACTIVE = 4
CTX_TO_BENCH = 5
CTX_TO_HAND = 7
CTX_DISCARD = 8
CTX_TO_DECK = 9
CTX_DAMAGE_COUNTER = 13
CTX_DAMAGE_COUNTER_ANY = 14
# Crispin-style effects: pick the energy from the deck (ATTACH_TO), then the
# Pokemon to receive it (ATTACH_FROM, with the energy in `contextCard`).
CTX_ATTACH_FROM = 21
CTX_ATTACH_TO = 22

# OptionType for yes/no
OPT_YES = 1
OPT_NO = 2

# AreaType
AREA_HAND = 2
AREA_ACTIVE = 4
AREA_BENCH = 5

# Main-phase priority that ranks below END (20), i.e. never chosen.
NEVER = 21

# Energy types in `energies` share values with the basic energy card IDs.
FIRE = 2
PSYCHIC = 5
DARKNESS = 7

# Dragapult ex attacks: Jet Headbutt {C} and Phantom Dive {R}{P}.
JET_HEADBUTT = 153
PHANTOM_DIVE = 154
PHANTOM_DIVE_COST = frozenset({FIRE, PSYCHIC})

# Card IDs for hand-disruption cards
UNFAIR_STAMP = 1080
SPECIAL_RED_CARD = 1413
JUDGE = 1213
CRUSHING_HAMMER = 1120
BOSS_ORDERS = 1182
BUDDY_BUDDY_POFFIN = 1086
ULTRA_BALL = 1121
NIGHT_STRETCHER = 1097
POKE_PAD = 1152
LILLIES_DETERMINATION = 1227
CRISPIN = 1198
ROSAS_ENCOURAGEMENT = 1240
RISKY_RUINS = 1260

# Pokemon IDs
DREEPY = 119
DRAKLOAK = 120
DRAGAPULT_EX = 121
MUNKIDORI = 112
BUDEW = 235
DUNSPARCE = 305
DUDUNSPARCE = 66
MEOWTH_EX = 1071
FEZANDIPITI_EX = 140


def _card_id(opt: dict) -> int | None:
    return opt.get("id") or opt.get("cardId")


def _find_option(options: list[dict], **match: object) -> int | None:
    for i, opt in enumerate(options):
        if all(opt.get(k) == v for k, v in match.items()):
            return i
    return None


def _find_options(options: list[dict], **match: object) -> list[int]:
    return [
        i for i, opt in enumerate(options)
        if all(opt.get(k) == v for k, v in match.items())
    ]


# ---------------------------------------------------------------------------
# Random agent
# ---------------------------------------------------------------------------

def random_agent(deck: list[int] = DRAGAPULT_DECK, seed: int | None = None) -> Agent:
    rng = random.Random(seed)

    def act(obs: dict) -> list[int]:
        s = obs["select"]
        if s is None:
            return deck
        n = min(s["maxCount"], len(s["option"]))
        return rng.sample(range(len(s["option"])), n)

    return act


# ---------------------------------------------------------------------------
# Heuristic agent
# ---------------------------------------------------------------------------

def _hand_ids(obs: dict) -> list[int]:
    me = obs["current"]["yourIndex"]
    return [c["id"] for c in obs["current"]["players"][me].get("hand", [])]


def _my_player(obs: dict) -> dict:
    return obs["current"]["players"][obs["current"]["yourIndex"]]


def _opp_player(obs: dict) -> dict:
    return obs["current"]["players"][1 - obs["current"]["yourIndex"]]


def _bench_count(player: dict) -> int:
    return len(player.get("bench", []))


def _active(player: dict) -> dict | None:
    a = player.get("active", [])
    return a[0] if a else None


def _active_id(player: dict) -> int | None:
    a = _active(player)
    return a["id"] if a else None


def _active_hp_frac(player: dict) -> float:
    a = _active(player)
    if not a:
        return 1.0
    return a["hp"] / a["maxHp"] if a["maxHp"] > 0 else 1.0


def _get_attach_target(opt: dict, player: dict) -> dict | None:
    area = opt.get("inPlayArea")
    idx = opt.get("inPlayIndex", 0)
    if area == AREA_ACTIVE:
        a = player.get("active", [])
        return a[0] if a else None
    if area == AREA_BENCH:
        bench = player.get("bench", [])
        return bench[idx] if idx < len(bench) else None
    return None


DRAGAPULT_LINE = (DREEPY, DRAKLOAK, DRAGAPULT_EX)


def _missing_dive_energy(pkmn: dict) -> set[int]:
    return set(PHANTOM_DIVE_COST) - set(pkmn.get("energies", []))


def _dive_readiness(pkmn: dict) -> tuple[int, int]:
    """Sort key for promotion: Phantom Dive energy present, then total energy."""
    energies = pkmn.get("energies", [])
    return (len(PHANTOM_DIVE_COST & set(energies)), len(energies))


_AREA_KEYS = {AREA_HAND: "hand", 3: "discard", AREA_ACTIVE: "active", AREA_BENCH: "bench"}
AREA_DECK = 1
AREA_LOOKING = 12


def _option_card_id(obs: dict, opt: dict) -> int | None:
    """Card ID behind a CARD option, which only carries area/index/playerIndex."""
    area = opt.get("area")
    if area == AREA_DECK:
        cards = obs["select"].get("deck") or []
    elif area == AREA_LOOKING:
        cards = obs["current"].get("looking") or []
    elif area in _AREA_KEYS:
        pi = opt.get("playerIndex", obs["current"]["yourIndex"])
        cards = obs["current"]["players"][pi].get(_AREA_KEYS[area]) or []
    else:
        return None
    idx = opt.get("index", 0)
    return cards[idx]["id"] if idx < len(cards) else None


def _board(player: dict) -> list[dict]:
    return player.get("active", []) + player.get("bench", [])


def _unseen(player: dict, deck: list[int], card_id: int) -> int:
    """Copies not in hand, discard or play — i.e. in the deck or prizes."""
    seen = sum(c["id"] == card_id for c in player.get("hand", []) + player.get("discard", []))
    for p in _board(player):
        seen += p["id"] == card_id
        seen += sum(c["id"] == card_id for c in p.get("preEvolution", []) + p.get("energyCards", []))
    return deck.count(card_id) - seen


def _wants(player: dict) -> list[int]:
    """Cards the board needs right now, most urgent first."""
    hand = {c["id"] for c in player.get("hand", [])}
    board = _board(player)

    def can_evolve(pid: int) -> bool:
        return any(p["id"] == pid and not p.get("appearThisTurn") for p in board)

    wants = []
    if can_evolve(DRAKLOAK) and DRAGAPULT_EX not in hand:
        wants.append(DRAGAPULT_EX)
    if can_evolve(DREEPY) and DRAKLOAK not in hand:
        wants.append(DRAKLOAK)
    line = sum(p["id"] in DRAGAPULT_LINE for p in board) + (DREEPY in hand)
    if line < 3 and len(player.get("bench", [])) < player.get("benchMax", 5):
        wants.append(DREEPY)
    for e in (FIRE, PSYCHIC):
        if e not in hand and any(p["id"] in DRAGAPULT_LINE and e in _missing_dive_energy(p) for p in board):
            wants.append(e)
    return wants


def _attack_level(p: dict | None) -> int:
    """2 = can Phantom Dive, 1 = Dragapult ex that can Jet Headbutt, 0 = no real attack."""
    if p is None or p["id"] != DRAGAPULT_EX or not p.get("energies"):
        return 0
    return 1 if _missing_dive_energy(p) else 2


def _best_bench_level(player: dict) -> int:
    return max((_attack_level(b) for b in player.get("bench", [])), default=0)


EX_IDS = frozenset({DRAGAPULT_EX, MEOWTH_EX, FEZANDIPITI_EX})
ATTACK_DAMAGE = {0: 0, 1: 70, 2: 200}


def _prizes_for(p: dict) -> int:
    return 2 if p["id"] in EX_IDS else 1


def _ko_value(p: dict, damage: int) -> float:
    """Prizes for knocking `p` out with `damage`, 0 if it survives. Dragapult line breaks ties."""
    if p["hp"] <= 0 or p["hp"] > damage:
        return 0.0
    return _prizes_for(p) + (0.5 if p["id"] in DRAGAPULT_LINE else 0.0)


def _attach_score(player: dict, target: dict, energy: int | None, is_active: bool) -> float:
    """Lower is better; None-like large value (99) means don't attach."""
    tid = target["id"]
    if tid in DRAGAPULT_LINE:
        missing = _missing_dive_energy(target)
        if energy in missing:
            # Completing Phantom Dive on a Dragapult ex beats everything,
            # then half-powered Dragapults, then Drakloak, then Dreepy.
            stage = DRAGAPULT_LINE.index(tid)
            return -3.0 + (len(missing) - 1) - stage * 0.5 - (0.5 if is_active else 0.0)
        if tid == DRAGAPULT_EX and is_active and not target.get("energies"):
            return 1.0  # any energy enables Jet Headbutt
    if tid == MUNKIDORI and energy == DARKNESS and DARKNESS not in target.get("energies", []):
        return 0.0
    # Spare energy only goes on an active that should retreat into a better attacker.
    if is_active and _best_bench_level(player) > _attack_level(target):
        return 2.0
    return 99.0


def _find_card(obs: dict, options: list[dict], card_id: int) -> int | None:
    for i, opt in enumerate(options):
        if _option_card_id(obs, opt) == card_id:
            return i
    return None


def _get_pokemon_at(player: dict, area: int, index: int) -> dict | None:
    if area == AREA_ACTIVE:
        a = player.get("active", [])
        return a[0] if a else None
    if area == AREA_BENCH:
        bench = player.get("bench", [])
        return bench[index] if index < len(bench) else None
    return None


def heuristic_agent(deck: list[int] = DRAGAPULT_DECK, seed: int | None = None) -> Agent:
    """A rule-based agent for the Dragapult mirror.

    Priority order during the main action phase:
    1. Evolve (Dreepy -> Drakloak -> Dragapult ex)
    2. Play search/draw items (Poffin, Ultra Ball, Night Stretcher, Poké Pad)
    3. Play hand-disruption items when opponent has many cards
       (Unfair Stamp, Special Red Card, Judge)
    4. Play Crushing Hammer
    5. Attach energy to the most-evolved attacker
    6. Play supporters (Lillie's, Boss's, Crispin, Rosa's)
    7. Use abilities (Munkidori, Budew, etc.)
    8. Attack if possible
    9. Retreat if active is not an attacker and bench has one
    10. End turn
    """
    rng = random.Random(seed)

    def _score_main_option(opt: dict, obs: dict) -> tuple[int, float]:
        """Return (priority, tiebreak) — lower priority = do first."""
        me = _my_player(obs)
        opp = _opp_player(obs)
        otype = opt["type"]
        deck_sz = me["deckCount"]
        bench_full = _bench_count(me) >= me.get("benchMax", 5)

        if otype == OPT_EVOLVE:
            # Evolve the Pokemon already holding the most Phantom Dive energy first.
            target = _get_attach_target(opt, me)
            if target is None:
                return (0, 0.0)
            dive, total = _dive_readiness(target)
            active_bonus = 0.5 if opt.get("inPlayArea") == AREA_ACTIVE else 0.0
            return (0, -(dive * 10 + total + active_bonus) + rng.random() * 0.01)

        if otype == OPT_PLAY:
            cid = _hand_ids(obs)[opt["index"]] if "index" in opt else None
            # Tutors only when the board needs a card they can find.
            wants = _wants(me)
            if cid == ULTRA_BALL:
                if DRAGAPULT_EX in wants and _unseen(me, deck, DRAGAPULT_EX) > 0:
                    return (1, rng.random())
                return (NEVER, 0.0)
            if cid == POKE_PAD:
                if any(w in wants and _unseen(me, deck, w) > 0 for w in (DRAKLOAK, DREEPY)):
                    return (2, rng.random())
                return (NEVER, 0.0)
            if cid == BUDDY_BUDDY_POFFIN:
                early = len(me.get("bench", [])) < 3
                if not bench_full and (early or (DREEPY in wants and _unseen(me, deck, DREEPY) > 0)):
                    return (1, rng.random())
                return (NEVER, 0.0)
            if cid == NIGHT_STRETCHER:
                if any(c["id"] in wants for c in me.get("discard", [])):
                    return (1, rng.random())
                return (NEVER, 0.0)
            if cid in (UNFAIR_STAMP, SPECIAL_RED_CARD):
                opp_hand = opp["handCount"]
                return (3, -opp_hand + rng.random() * 0.1)
            if cid == JUDGE:
                opp_hand = opp["handCount"]
                my_hand = len(_hand_ids(obs))
                if opp_hand >= 5 or my_hand <= 2:
                    return (3, -opp_hand + rng.random() * 0.1)
                return (15, rng.random())
            if cid == CRUSHING_HAMMER:
                if any(p["id"] in DRAGAPULT_LINE and p.get("energies") for p in _board(opp)):
                    return (4, rng.random())
                return (NEVER, 0.0)
            if cid == RISKY_RUINS:
                return (5, rng.random())
            if cid == CRISPIN:
                # Energy acceleration first when a Dragapult is missing a Phantom Dive type.
                needs = any(e in wants for e in PHANTOM_DIVE_COST)
                return (6, -0.5 if needs else 0.5)
            if cid == LILLIES_DETERMINATION:
                # Shuffle hand in, draw 6 (8 at six prizes): only a gain with a small hand.
                draw = 8 if len(me.get("prize", [])) == 6 else 6
                kept = len(me.get("hand", [])) - 1
                if deck_sz <= 5 or kept >= draw - 1:
                    return (NEVER, 0.0)
                return (6, kept * 0.01)
            if cid == ROSAS_ENCOURAGEMENT:
                return (6, 0.3)
            if cid == BOSS_ORDERS:
                # Only gust when it turns this turn's attack into a better KO.
                dmg = ATTACK_DAMAGE[_attack_level(_active(me))]
                opp_active = _active(opp)
                here = _ko_value(opp_active, dmg) if opp_active else 0.0
                there = max((_ko_value(b, dmg) for b in opp.get("bench", [])), default=0.0)
                if there > here:
                    return (6, -1.0)
                return (NEVER, 0.0)
            return (7, rng.random())

        if otype == OPT_ATTACH:
            target = _get_attach_target(opt, me)
            hand = me.get("hand", [])
            energy = hand[opt["index"]]["id"] if opt.get("index", -1) < len(hand) else None
            if target is None:
                return (NEVER, 0.0)
            score = _attach_score(me, target, energy, opt.get("inPlayArea") == AREA_ACTIVE)
            if score >= 99:
                return (NEVER, 0.0)
            return (5, score + rng.random() * 0.01)

        if otype == OPT_ABILITY:
            src = _get_pokemon_at(me, opt.get("area"), opt.get("index", 0))
            sid = src["id"] if src else None
            if sid == DUDUNSPARCE:
                # Run Away Draw: draw 3, shuffle Dudunsparce back. Only for a weak hand.
                if len(me.get("hand", [])) <= 3 and deck_sz >= 10 and opt.get("area") == AREA_BENCH:
                    return (8, rng.random())
                return (NEVER, 0.0)
            if sid == MUNKIDORI:
                # Adrena-Brain moves damage off our side; pointless at full HP.
                if any(p["hp"] < p["maxHp"] for p in _board(me)):
                    return (8, rng.random())
                return (NEVER, 0.0)
            if deck_sz <= 5:
                return (19, rng.random())
            return (8, rng.random())

        if otype == OPT_ATTACK:
            if opt.get("attackId") == PHANTOM_DIVE:
                return (10, 0.0)
            return (10, 1.0)

        if otype == OPT_RETREAT:
            # Retreating discards energy, so only do it to bring up a better attacker.
            if _best_bench_level(me) > _attack_level(_active(me)):
                return (9, rng.random())
            return (NEVER, 0.0)

        if otype == OPT_END:
            return (20, 0.0)

        return (12, rng.random())

    def _choose(obs: dict) -> list[int]:
        s = obs["select"]
        if s is None:
            return deck

        options = s["option"]
        n = min(s["maxCount"], len(options))

        # Main action phase: pick the highest-priority action
        if s["type"] == SEL_MAIN:
            scored = [(i, _score_main_option(opt, obs)) for i, opt in enumerate(options)]
            scored.sort(key=lambda x: x[1])
            return [scored[0][0]]

        # Yes/No: default to Yes (accept evolve, use ability, etc.)
        if s["type"] == SEL_YES_NO:
            yes_idx = _find_option(options, type=OPT_YES)
            if yes_idx is not None:
                return [yes_idx]

        # Energy picks: Crushing Hammer on the opponent, retreat costs on us
        if s["type"] == SEL_ENERGY:
            me_i = obs["current"]["yourIndex"]
            players = obs["current"]["players"]

            def energy_rank(i: int) -> tuple:
                opt = options[i]
                p = _get_pokemon_at(players[opt.get("playerIndex", me_i)], opt.get("area"), opt.get("index", 0))
                if p is None:
                    return (0, 0)
                energies = p.get("energies", [])
                e = energies[opt.get("energyIndex", 0)] if opt.get("energyIndex", 0) < len(energies) else None
                breaks_dive = e in PHANTOM_DIVE_COST and energies.count(e) == 1
                if opt.get("playerIndex") == me_i:
                    return (-breaks_dive, 0)  # keep what Phantom Dive needs
                return (_attack_level(p), breaks_dive)

            return sorted(range(len(options)), key=energy_rank, reverse=True)[: max(s["minCount"], 1)]

        # Card selection (search targets, discard choices, etc.)
        if s["type"] == SEL_CARD:
            ctx = s.get("context", -1)

            # Damage counter placement: the engine places one counter at
            # a time (each deals 10 damage) and does NOT remove 0-HP
            # targets from the option list, so we must skip them.
            if ctx in (CTX_DAMAGE_COUNTER, CTX_DAMAGE_COUNTER_ANY):
                me_i = obs["current"]["yourIndex"]
                players = obs["current"]["players"]
                # Own Pokemon offered (e.g. Munkidori picking where to move
                # damage from): take the most damaged one.
                if all(opt.get("playerIndex") == me_i for opt in options):
                    def damage(opt: dict) -> int:
                        p = _get_pokemon_at(players[me_i], opt.get("area"), opt.get("index", 0))
                        return p["maxHp"] - p["hp"] if p else -1
                    return [max(range(len(options)), key=lambda i: damage(options[i]))]
                remaining = max(s.get("remainDamageCounter", 0), 1)

                def counter_rank(i: int) -> tuple:
                    opt = options[i]
                    if opt.get("playerIndex") == me_i:
                        return (-1, 0.0, 0.0)
                    p = _get_pokemon_at(players[opt.get("playerIndex", 1 - me_i)], opt.get("area"), opt.get("index", 0))
                    if p is None or p["hp"] <= 0:
                        return (-1, 0.0, 0.0)
                    needed = (p["hp"] + 9) // 10
                    value = _prizes_for(p) + (0.5 if p["id"] in DRAGAPULT_LINE else 0.0)
                    if needed <= remaining:
                        # Reachable KO: most prizes first, cheapest among equals.
                        return (2, value, -needed)
                    # Otherwise chip whatever is closest to a KO, Dreepy/Drakloak
                    # first to deny Dragapult evolutions.
                    deny = 1 if p["id"] in (DREEPY, DRAKLOAK) else 0
                    return (1, deny, -needed)

                return [max(range(len(options)), key=counter_rank)]

            # Setup: put best basic on active / bench
            if ctx == CTX_SETUP_ACTIVE:
                for preferred in (DREEPY, DUNSPARCE, BUDEW):
                    idx = _find_card(obs, options, preferred)
                    if idx is not None:
                        return [idx]
            if ctx == CTX_SETUP_BENCH:
                for preferred in (DREEPY, BUDEW, DUNSPARCE, MUNKIDORI):
                    idx = _find_card(obs, options, preferred)
                    if idx is not None:
                        return [idx]
            # Gust (Boss's Orders): the options are the opponent's bench
            me_i = obs["current"]["yourIndex"]
            if ctx in (CTX_SWITCH, CTX_TO_ACTIVE) and all(opt.get("playerIndex") == 1 - me_i for opt in options):
                me, opp = _my_player(obs), _opp_player(obs)
                dmg = ATTACK_DAMAGE[_attack_level(_active(me))]

                def gust_rank(i: int) -> tuple:
                    p = _get_pokemon_at(opp, options[i].get("area"), options[i].get("index", 0))
                    if p is None:
                        return (-1.0, 0.0)
                    return (_ko_value(p, dmg), -p["hp"] / max(p["maxHp"], 1))

                return [max(range(len(options)), key=gust_rank)]

            # Switching: promote the Dragapult ex closest to Phantom Dive
            if ctx in (CTX_SWITCH, CTX_TO_ACTIVE):
                me = _my_player(obs)
                bench = me.get("bench", [])
                best_i = None
                best_key = (-1, -1)
                for i, opt in enumerate(options):
                    if opt.get("area") != AREA_BENCH:
                        continue
                    bi = opt.get("index", 0)
                    if bi < len(bench) and bench[bi].get("id") == DRAGAPULT_EX:
                        key = _dive_readiness(bench[bi])
                        if key > best_key:
                            best_key = key
                            best_i = i
                if best_i is not None:
                    return [best_i]
                # Fallback: any attacker
                for preferred in (DRAKLOAK, FEZANDIPITI_EX):
                    idx = _find_card(obs, options, preferred)
                    if idx is not None:
                        return [idx]
            # Attach target for an effect (Crispin, etc.); contextCard is the energy
            if ctx == CTX_ATTACH_FROM and s.get("contextCard"):
                me = _my_player(obs)
                energy = s["contextCard"]["id"]

                def attach_rank(i: int) -> float:
                    p = _get_pokemon_at(me, options[i].get("area"), options[i].get("index", 0))
                    if p is None:
                        return 100.0
                    return _attach_score(me, p, energy, options[i].get("area") == AREA_ACTIVE) + rng.random() * 0.01

                return [min(range(len(options)), key=attach_rank)]

            # Searches (deck, discard, looked-at cards): take what the board needs
            if ctx in (CTX_TO_HAND, CTX_TO_BENCH, CTX_ATTACH_TO) and all(
                opt.get("area") in (AREA_DECK, 3, AREA_LOOKING) for opt in options
            ):
                wants = _wants(_my_player(obs))

                def take_rank(i: int) -> tuple:
                    cid = _option_card_id(obs, options[i])
                    if cid in wants:
                        return (0, wants.index(cid), 0.0)
                    return (1, -_DISCARD_VALUE.get(cid, 4), rng.random())

                return sorted(range(len(options)), key=take_rank)[: max(s["minCount"], n)]

            # Discard: throw away the least useful cards first
            if ctx == CTX_DISCARD:
                ranked = sorted(
                    range(len(options)),
                    key=lambda i: (_DISCARD_VALUE.get(_option_card_id(obs, options[i]), 4), rng.random()),
                )
                return ranked[: max(s["minCount"], 1)]

        # Fallback: random selection
        return rng.sample(range(len(options)), min(n, len(options)))

    def act(obs: dict) -> list[int]:
        choice = _choose(obs)
        s = obs["select"]
        if s is None or len(choice) >= s["minCount"]:
            return choice
        rest = [i for i in range(len(s["option"])) if i not in choice]
        return choice + rng.sample(rest, s["minCount"] - len(choice))

    return act


# Lower = discard first. Unlisted cards default to 4.
_DISCARD_VALUE = {
    DARKNESS: 0,
    RISKY_RUINS: 1,
    CRUSHING_HAMMER: 1,
    BUDDY_BUDDY_POFFIN: 2,
    DUNSPARCE: 2,
    DUDUNSPARCE: 2,
    BUDEW: 2,
    FIRE: 3,
    PSYCHIC: 3,
    DREEPY: 5,
    DRAKLOAK: 6,
    DRAGAPULT_EX: 7,
}
