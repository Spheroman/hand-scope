"""A rule-based agent for the Mega Absol Box mirror (`decks.ABSOL_DECK`).

Same interface as the Dragapult snapshots: `heuristic_agent(deck, seed=...)` returns a
function from an observation to a list of selected option indices. No search, and only
the acting player's observation is read (the opponent's hand only when Claw of Darkness
reveals it).

The deck's plan, as played here:

* Board: Mega Audino ex leads (Kaleidowaltz for {C} fetches Energy), then Mega Absol ex,
  Latias ex (Skyliner: the whole deck is Basic, so everything retreats for free) and two
  Munkidori with a {D} each. Pecharunt ex, Ogerpon ex and Psyduck stay in hand unless the
  board is empty: Claw of Darkness takes them for free.
* Every main phase starts from one turn plan (`_plan`): for every attacker that can get
  Active this turn (stay, retreat, Pecharunt's Subjugating Chains) and every target that can
  (the Active, or a Benched Pokémon through Boss's Orders / Lisia's Appeal), the best attack
  by Knock Out math, counting the damage counters Munkidori can move first: Terminal Period
  needs exactly 6 on the target, the other attacks need the rest of its HP, and counters left
  over take Benched Pokémon. Knock Outs are worth their Prizes (Mega ex: 3), the last Prize
  the game.
* The plan drives the retreat, the gust, the Munkidori moves (source, count, target) and the
  attack; Energy attachment and Energy Switch are scored by what they add to the plan, then
  by what each Pokémon still needs for its attacks.
* Supporters: a gust for a Knock Out first, else Cyrano for missing Mega ex, Lillie's on a
  small hand, Xerosic into a big hand, Petrel for the Trainer the turn needs.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Callable

from hand_scope.decks import ABSOL_DECK

Agent = Callable[[dict], list[int]]

# OptionType
OPT_NUMBER = 0
OPT_YES = 1
OPT_NO = 2
OPT_PLAY = 7
OPT_ATTACH = 8
OPT_ABILITY = 10
OPT_RETREAT = 12
OPT_ATTACK = 13
OPT_END = 14

# SelectType
SEL_MAIN = 0
SEL_CARD = 1
SEL_ATTACHED = 2
SEL_ENERGY = 4
SEL_COUNT = 8
SEL_YES_NO = 9

# SelectContext
CTX_SETUP_ACTIVE = 1
CTX_SETUP_BENCH = 2
CTX_SWITCH = 3
CTX_TO_ACTIVE = 4
CTX_TO_BENCH = 5
CTX_TO_HAND = 7
CTX_DISCARD = 8
CTX_DAMAGE_COUNTER = 13
CTX_REMOVE_COUNTER = 16
CTX_ATTACH_FROM = 21  # the Pokémon that receives the Energy in `contextCard`
CTX_ATTACH_TO = 22    # the Energy cards to attach
CTX_SWITCH_ENERGY = 28
CTX_REMOVE_COUNTER_COUNT = 40
CTX_IS_FIRST = 41

# AreaType
AREA_DECK = 1
AREA_HAND = 2
AREA_DISCARD = 3
AREA_ACTIVE = 4
AREA_BENCH = 5
AREA_PRIZE = 6
AREA_LOOKING = 12

# Energy types in `energies` share values with the basic Energy card ids.
PSYCHIC, FIGHTING, DARKNESS = 5, 6, 7
ENERGY_IDS = (DARKNESS, PSYCHIC, FIGHTING)

# Pokémon
MUNKIDORI = 112
OGERPON = 117
PECHARUNT = 141
LATIAS = 184
MEGA_ABSOL = 687
YVELTAL = 689
PSYDUCK = 858
MEGA_AUDINO = 1006
MEGAS = (MEGA_ABSOL, MEGA_AUDINO)
PRIZES = {MEGA_ABSOL: 3, MEGA_AUDINO: 3, OGERPON: 2, PECHARUNT: 2, LATIAS: 2}
DARK_TYPE = frozenset({MEGA_ABSOL, YVELTAL, PECHARUNT})
DARK_WEAK = frozenset({MUNKIDORI, LATIAS})
# Cornerstone Stance: no damage from attacks of Pokémon that have an Ability.
HAS_ABILITY = frozenset({MUNKIDORI, OGERPON, PECHARUNT, LATIAS, PSYDUCK})
RETREAT_COST = {MEGA_ABSOL: 2, LATIAS: 2, YVELTAL: 0}  # default 1; Latias ex in play: all free

# Trainers
ENERGY_SWITCH = 1116
ENERGY_SEARCH = 1119
POKEGEAR = 1122
PRECIOUS_TROLLEY = 1126
TRANSCEIVER = 1134
JUMBO_ICE_CREAM = 1147
NIGHT_STRETCHER = 1097
BOSS = 1182
XEROSIC = 1197
LISIA = 1204
CYRANO = 1205
PETREL = 1219
LILLIE = 1227
WATCHTOWER = 1256
RED_CARD = 1413
SUPPORTERS = frozenset({BOSS, XEROSIC, LISIA, CYRANO, PETREL, LILLIE})

# Attacks: id -> (typed Energy needed, total Energy needed)
TERMINAL_PERIOD, CLAW = 994, 995
KALEIDOWALTZ, EAR_FORCE = 1453, 1454
CLUTCH, DARK_FEATHER = 997, 998
MIND_BEND, DEMOLISH, OUTBURST, EON_BLADE, RAM = 141, 148, 184, 243, 1237
ATTACKS: dict[int, tuple[tuple[int, tuple[int, ...], int], ...]] = {
    MEGA_ABSOL: ((TERMINAL_PERIOD, (DARKNESS,), 2), (CLAW, (DARKNESS, DARKNESS), 3)),
    MEGA_AUDINO: ((KALEIDOWALTZ, (), 1), (EAR_FORCE, (), 3)),
    YVELTAL: ((CLUTCH, (DARKNESS,), 1), (DARK_FEATHER, (DARKNESS, DARKNESS), 3)),
    MUNKIDORI: ((MIND_BEND, (PSYCHIC,), 2),),
    OGERPON: ((DEMOLISH, (FIGHTING,), 3),),
    PECHARUNT: ((OUTBURST, (DARKNESS, DARKNESS), 2),),
    LATIAS: ((EON_BLADE, (PSYCHIC, PSYCHIC), 3),),
    PSYDUCK: ((RAM, (), 2),),
}
FLAT_DAMAGE = {CLAW: 200, CLUTCH: 20, DARK_FEATHER: 110, MIND_BEND: 60, DEMOLISH: 140, EON_BLADE: 200, RAM: 20}

# The board to build, most wanted first: (card, copies in play it asks for).
BENCH_PLAN = ((MEGA_AUDINO, 1), (MEGA_ABSOL, 1), (LATIAS, 1), (MUNKIDORI, 1), (MUNKIDORI, 2),
              (MEGA_ABSOL, 2), (YVELTAL, 1), (MEGA_AUDINO, 2), (MUNKIDORI, 3))
CORE = 5  # the first CORE entries keep a Bench slot reserved
# Measured in 2000-game mirrors against the version without the change: Latias ex on the Bench
# 53%, and ahead of the second Mega Absol ex another 55%.
LEAD_ORDER = (MEGA_AUDINO, YVELTAL, MUNKIDORI, MEGA_ABSOL, PSYDUCK, OGERPON, PECHARUNT, LATIAS)

WIN = 1000.0
KO = 100.0


def _me(obs: dict) -> dict:
    return obs["current"]["players"][obs["current"]["yourIndex"]]


def _opp(obs: dict) -> dict:
    return obs["current"]["players"][1 - obs["current"]["yourIndex"]]


def _board(player: dict) -> list[dict]:
    return [m for m in (player.get("active") or []) + (player.get("bench") or []) if m]


def _active(player: dict) -> dict | None:
    a = player.get("active") or []
    return a[0] if a else None


def _hand(player: dict) -> list[int]:
    return [c["id"] for c in player.get("hand") or []]


def _counters(mon: dict) -> int:
    return max(mon["maxHp"] - mon["hp"], 0) // 10


def _prizes(mon: dict) -> int:
    return PRIZES.get(mon["id"], 1)


def _prizes_left(player: dict) -> int:
    return len(player.get("prize") or [])


def _mon_at(player: dict, area: int | None, index: int) -> dict | None:
    if area == AREA_ACTIVE:
        return _active(player)
    if area == AREA_BENCH:
        bench = player.get("bench") or []
        return bench[index] if index < len(bench) else None
    return None


def _unseen(player: dict, deck: list[int], cid: int) -> int:
    """Copies of `cid` still in the deck or the Prizes."""
    seen = sum(c["id"] == cid for c in (player.get("hand") or []) + (player.get("discard") or []))
    for m in _board(player):
        seen += m["id"] == cid
        seen += sum(c["id"] == cid for c in m.get("energyCards") or [])
    return deck.count(cid) - seen


def can_pay(energies: list[int], typed: tuple[int, ...], total: int) -> bool:
    return len(energies) >= total and all(energies.count(e) >= typed.count(e) for e in set(typed))


def attack_damage(aid: int, attacker: int, target: dict, opp: dict) -> int:
    """Damage of attack `aid` to `target` in the Active Spot (Terminal Period: its HP at exactly
    6 damage counters). `opp` is the defending player."""
    if aid == TERMINAL_PERIOD:
        return target["hp"] if _counters(target) == 6 else 0
    if aid == KALEIDOWALTZ:
        return 0
    if aid == EAR_FORCE:
        dmg = 20 + 80 * len(target.get("energies") or [])
    elif aid == OUTBURST:  # 60 for each Prize the opponent has taken
        dmg = 60 * (6 - _prizes_left(opp))
    else:
        dmg = FLAT_DAMAGE.get(aid, 0)
    if aid == DEMOLISH:  # ignores Weakness, Resistance and effects on the target
        return dmg
    if target["id"] == OGERPON and attacker in HAS_ABILITY:
        return 0
    if attacker in DARK_TYPE and target["id"] in DARK_WEAK:
        dmg *= 2
    return dmg


def energy_need(mon: dict, energy: int, is_active: bool, board: list[dict], opp_taken: int = 0) -> float:
    """How much `mon` wants one more `energy` for its attacks or Ability (0: not at all)."""
    en = mon.get("energies") or []
    n, nd = len(en), en.count(DARKNESS)
    mid = mon["id"]
    if mid == MUNKIDORI:
        if energy != DARKNESS or nd:
            return 0.0
        fed = sum(m["id"] == MUNKIDORI and DARKNESS in (m.get("energies") or []) for m in board)
        return 8.0 if fed < 2 else 4.0
    if mid == MEGA_ABSOL:
        if n >= 3:
            return 0.0
        if energy == DARKNESS:
            return 7.0 + n + (0.5 if is_active else 0.0)
        return 5.0 + n if n == nd else 0.0  # one Energy of the three may be any type
    if mid == MEGA_AUDINO:
        if n >= 3:
            return 0.0
        # the first Energy turns on Kaleidowaltz, the deck's Energy supply
        base = (9.0 if is_active else 8.5) if n == 0 else 4.0 + n
        return base + (1.5 if energy != DARKNESS else 0.0)  # {D} is wanted elsewhere
    if mid == YVELTAL:
        return 2.0 if energy == DARKNESS and n == 0 and is_active else 0.0
    if mid == PECHARUNT:
        return (6.0 if opp_taken >= 3 else 1.0) if energy == DARKNESS and nd < 2 else 0.0
    if mid == OGERPON:
        return 2.0 if n < 3 and (energy == FIGHTING or FIGHTING in en) else 0.0
    return 0.0


def fuel_chunks(board: list[dict], used: set[int] | frozenset = frozenset()) -> list[int]:
    """What each usable Munkidori (a {D} attached, Adrena-Brain not used this turn) can move:
    up to 3 damage counters from one of our Pokémon, most damaged first."""
    k = sum(m["id"] == MUNKIDORI and DARKNESS in (m.get("energies") or []) and m["serial"] not in used
            for m in board)
    dmg = [_counters(m) for m in board]
    chunks = []
    for _ in range(k):
        dmg.sort(reverse=True)
        if not dmg or dmg[0] <= 0:
            break
        c = min(3, dmg[0])
        chunks.append(c)
        dmg[0] -= c
    return chunks


def _take(chunks: list[int], need: int) -> list[int] | None:
    """Chunks left after putting `need` counters on one Pokémon (each Munkidori moves to a single
    target), or None when they cannot."""
    if need <= 0:
        return chunks
    rest = sorted(chunks, reverse=True)
    while need > 0:
        if not rest:
            return None
        need -= rest.pop(0)
    return rest


def kaleido_value(me: dict, deck: list[int]) -> float:
    """Kaleidowaltz: worth the Energy the board can still take (about three arrive)."""
    in_deck = sum(_unseen(me, deck, e) for e in ENERGY_IDS)
    board = [dict(m, energies=list(m.get("energies") or [])) for m in _board(me)]
    slots = 0
    while slots < min(in_deck, 4):
        best = max(board, key=lambda m: energy_need(m, DARKNESS, False, board))
        if energy_need(best, DARKNESS, False, board) <= 0:
            break
        best["energies"].append(DARKNESS)
        slots += 1
    return 5.0 * min(slots, 3)


def strike(attacker: dict, target: dict, bench: list[dict], chunks: list[int], opp: dict, left: int,
           can_attack: bool = True, kaleido: float = 0.0, confused: bool = False) -> dict:
    """The best attack of `attacker` into `target` (the opponent's Active, `bench` behind it), with
    Munkidori's `chunks` of counters to place first. `left`: Prizes we still have to take.
    Returns value, attack id (None: no attack), counters needed on the target and the Benched
    Pokémon the remaining counters Knock Out."""

    def snipes(rest: list[int]) -> tuple[int, list[tuple[int, int]]]:
        got, out = 0, []
        for b in sorted(bench, key=lambda b: (-_prizes(b), b["hp"])):
            need = (b["hp"] + 9) // 10
            r = _take(rest, need)
            if r is not None and b["hp"] > 0:
                rest, got = r, got + _prizes(b)
                out.append((b["serial"], need))
        return got, out

    def score(prizes: int, extra: float) -> float:
        return prizes * KO + (WIN if prizes >= left else 0.0) + extra

    got, out = snipes(chunks)
    best = {"value": score(got, 0.0), "attack": None, "need": 0, "snipes": out, "ko": False, "damage": 0}
    if not can_attack:
        return best
    luck = 0.5 if confused else 1.0  # a Confused attacker needs heads
    for aid, typed, total in ATTACKS.get(attacker["id"], ()):
        if not can_pay(attacker.get("energies") or [], typed, total):
            continue
        dmg, need, ko = 0, 0, False
        if aid == TERMINAL_PERIOD:
            need = 6 - _counters(target)
            rest = _take(chunks, need) if need >= 0 else None
            ko = rest is not None
            if not ko:
                continue
        elif aid == KALEIDOWALTZ:
            if kaleido <= 0:
                continue
            rest = chunks
        else:
            dmg = attack_damage(aid, attacker["id"], target, opp)
            if dmg <= 0:
                continue
            need = max((target["hp"] - dmg + 9) // 10, 0)
            rest = _take(chunks, need)
            ko = rest is not None
            if not ko:
                need, rest = 0, chunks
        got, out = snipes(rest)
        if ko:
            value = score(_prizes(target) * luck + got, (6.0 if aid == CLAW else 0.0) - 0.5 * need) \
                if luck == 1.0 else score(got, 0.0) + luck * score(_prizes(target), 0.0)
        else:
            extra = kaleido if aid == KALEIDOWALTZ else dmg / 10 + (8.0 if aid == CLAW else 0.0) \
                + (3.0 if aid == MIND_BEND else 0.0)
            value = score(got, extra * luck)
        if value > best["value"]:
            best = {"value": value, "attack": aid, "need": need, "snipes": out, "ko": ko, "damage": dmg}
    return best


def hand_value(cid: int, owner: dict, other: dict, hand: list[int]) -> float:
    """What holding `cid` is worth to `owner` now: the Claw of Darkness pick (highest) and the
    Xerosic's Machinations discards (lowest)."""
    board = _board(owner)
    megas = sum(m["id"] in MEGAS for m in board)
    wants_energy = any(energy_need(m, DARKNESS, False, board) > 0 for m in board)
    active = _active(owner)
    if cid in SUPPORTERS:
        v = {LILLIE: 7.0 + (3.0 if len(hand) <= 4 else 0.0), PETREL: 7.0, BOSS: 7.0, LISIA: 5.0,
             CYRANO: 8.0 if megas < 2 else 2.0,
             XEROSIC: 5.0 if len(other.get("hand") or []) >= 5 or other.get("handCount", 0) >= 5 else 3.0}[cid]
        return v + (2.0 if sum(c in SUPPORTERS for c in hand) == 1 else 0.0)
    if cid in MEGAS:
        return (9.0, 7.0)[megas] if megas < 2 else 3.0
    if cid == MUNKIDORI:
        return 5.0 if sum(m["id"] == MUNKIDORI for m in board) < 2 else 2.0
    if cid == DARKNESS:
        return 6.0 if wants_energy else 2.0
    if cid in (PSYCHIC, FIGHTING):
        return 3.0 if wants_energy else 1.0
    if cid == JUMBO_ICE_CREAM:
        heals = active is not None and len(active.get("energies") or []) >= 3 and _counters(active) >= 5
        return 8.0 if heals else 3.0
    if cid == TRANSCEIVER:
        return 7.0 if not any(c in SUPPORTERS for c in hand) else 5.5
    if cid == RED_CARD:
        return 6.0 if _prizes_left(other) <= 3 else 2.0
    if cid == PRECIOUS_TROLLEY:
        return 6.0 if len(owner.get("bench") or []) <= 2 else 1.0
    if cid == ENERGY_SEARCH:
        return 4.0 if wants_energy else 2.0
    return {ENERGY_SWITCH: 5.0, POKEGEAR: 5.0, NIGHT_STRETCHER: 4.0, YVELTAL: 2.0, WATCHTOWER: 0.0}.get(cid, 1.0)


def bench_wanted(board_ids: list[int], free: int) -> list[int]:
    """Cards worth putting on the Bench now, most wanted first (`free` Bench slots)."""
    missing = [(cid, k) for cid, k in BENCH_PLAN if board_ids.count(cid) < k]
    core = sum(1 for cid, k in missing if (cid, k) in BENCH_PLAN[:CORE])
    out: list[int] = []
    for cid, k in missing:
        if (cid, k) not in BENCH_PLAN[:CORE] and free <= core:
            continue  # keep the slot for a Mega or a Munkidori still to come
        if cid not in out:
            out.append(cid)
    return out


def heuristic_agent(deck: list[int] = ABSOL_DECK, seed: int | None = None, go_first: bool = False) -> Agent:
    """`go_first`: the choice when we win the coin flip. Second is the default: its first turn
    already attacks (Kaleidowaltz) and plays a Supporter; it won 52.9% of 3000 mirror games
    against the same heuristic choosing first."""
    rng = random.Random(seed)
    st = {"turn": None, "used": set(), "pending": {}, "prized": Counter()}

    def _note_turn(obs: dict) -> None:
        cur = obs["current"]
        key = (cur.get("round", 1), cur["turn"], cur["yourIndex"])
        if key != st["turn"]:
            if st["turn"] is not None and key[:2] < st["turn"][:2]:  # a new game
                st["prized"] = Counter()
            st["turn"], st["used"], st["pending"] = key, set(), {}
        # A deck search shows the whole deck: the copies it lacks are in our Prizes.
        seen = obs["select"].get("deck")
        if seen:
            me = _me(obs)
            in_deck = Counter(c["id"] for c in seen)
            st["prized"] = Counter({c: _unseen(me, deck, c) - in_deck[c] for c in set(deck)})

    def _in_deck(me: dict, cid: int) -> int:
        """Copies of `cid` we can still find: not seen, and not known to be prized."""
        return max(_unseen(me, deck, cid) - max(st["prized"][cid], 0), 0)

    # ------------------------------------------------------------------ plan

    def _plan(obs: dict, me: dict, opp: dict, options: list[dict] | None = None) -> dict:
        """The turn's best (attacker, target, attack) with the Munkidori counters it needs."""
        cur = obs["current"]
        board = _board(me)
        active = _active(me)
        opp_active = _active(opp)
        base = {"value": 0.0, "attack": None, "need": 0, "snipes": [], "ko": False, "damage": 0,
                "attacker": active["serial"] if active else None, "mode": "stay",
                "target": opp_active["serial"] if opp_active else None, "gust": None}
        if active is None or opp_active is None:
            return base
        types = {o["type"] for o in options} if options is not None else set()
        hand = _hand(me)
        can_attack = cur["turn"] >= 2
        chunks = fuel_chunks(board, st["used"])
        left = _prizes_left(me)
        kv = kaleido_value(me, deck)
        free = any(m["id"] == LATIAS for m in board)
        cost = 0 if free else RETREAT_COST.get(active["id"], 1)

        movers = [(active, "stay", 0.0)]
        if options is not None and can_attack:
            can_retreat = OPT_RETREAT in types
            real = _active(_me(obs))
            if not can_retreat and real is not None and not cur.get("retreated"):
                # in a what-if (an Energy attached or moved): the Energy that pays the Retreat Cost
                can_retreat = len(real.get("energies") or []) < cost <= len(active.get("energies") or [])
            if can_retreat:
                movers += [(b, "retreat", 0.5 + 4.0 * cost) for b in me.get("bench") or []]
            chains = [o for o in options if o["type"] == OPT_ABILITY
                      and (_mon_at(me, o.get("area"), o.get("index", 0)) or {}).get("id") == PECHARUNT]
            if chains and active["id"] != PECHARUNT:
                movers += [(b, "chains", 3.0) for b in me.get("bench") or [] if b["id"] in (MEGA_ABSOL, YVELTAL)]
        targets = [(opp_active, None, 0.0)]
        if options is not None and can_attack and not cur.get("supporterPlayed"):
            playable = {hand[o["index"]] for o in options if o["type"] == OPT_PLAY and o.get("index", 99) < len(hand)}
            gust = BOSS if BOSS in playable else LISIA if LISIA in playable else None
            if gust:
                targets += [(b, gust, 5.0) for b in opp.get("bench") or []]

        best = dict(base, value=-1.0)
        for att, mode, pen in movers:
            for tgt, gust, gpen in targets:
                bench = [m for m in _board(opp) if m["serial"] != tgt["serial"]]
                s = strike(att, tgt, bench, chunks, opp, left, can_attack, kv,
                           confused=bool(me.get("confused")) and mode == "stay")
                if gust and not s["ko"]:
                    continue  # a gust has to take a Knock Out
                if mode != "stay" and s["attack"] is None:
                    continue
                value = s["value"] - pen - gpen
                if value > best["value"]:
                    best = dict(s, value=value, attacker=att["serial"], mode=mode, target=tgt["serial"], gust=gust)
        return best

    def _plan_value_with(obs: dict, me: dict, opp: dict, options: list[dict], change) -> float:
        """Plan value after `change(mons by serial)` edits copies of our Pokémon's Energy."""
        clone = dict(me)
        clone["active"] = [dict(m, energies=list(m.get("energies") or [])) for m in me.get("active") or []]
        clone["bench"] = [dict(m, energies=list(m.get("energies") or [])) for m in me.get("bench") or []]
        change({m["serial"]: m for m in _board(clone)})
        return _plan(obs, clone, opp, options)["value"]

    # ------------------------------------------------------------ main phase

    def _play_index(options: list[dict], hand: list[int], cid: int) -> int | None:
        for i, o in enumerate(options):
            if o["type"] == OPT_PLAY and o.get("index", 99) < len(hand) and hand[o["index"]] == cid:
                return i
        return None

    def _supporter(obs: dict, me: dict, opp: dict, hand: list[int], playable: set[int]) -> int | None:
        """This turn's non-gust Supporter (None: none worth playing). TRANSCEIVER / POKEGEAR
        stand for the Item that finds one."""
        cur = obs["current"]
        board = _board(me)
        megas = sum(m["id"] in MEGAS for m in board) + sum(c in MEGAS for c in hand)
        mega_left = sum(_in_deck(me, c) for c in MEGAS)
        others = len(hand) - 1
        opp_hand = opp.get("handCount", 0)
        petrel = PETREL if PETREL in playable else TRANSCEIVER if (
            TRANSCEIVER in playable and _in_deck(me, PETREL) > 0) else None
        if CYRANO in playable and megas < 2 and mega_left > 0:
            return CYRANO
        if megas == 0 or len(board) < 2:  # no board: Petrel for Precious Trolley, else new cards
            if petrel and _in_deck(me, PRECIOUS_TROLLEY) > 0:
                return petrel
            if LILLIE in playable and me["deckCount"] > 6:
                return LILLIE
        if LILLIE in playable and others <= 2 and me["deckCount"] > 6:
            return LILLIE
        dry = not cur.get("energyAttached") and not any(c in ENERGY_IDS for c in hand) and any(
            energy_need(m, DARKNESS, m is _active(me), board) > 0 for m in board)
        if XEROSIC in playable and opp_hand >= 6:
            return XEROSIC
        if petrel:
            return petrel
        if LILLIE in playable and (others <= 4 or dry) and me["deckCount"] > 6:
            return LILLIE
        if XEROSIC in playable and opp_hand >= 5:
            return XEROSIC
        if POKEGEAR in playable and me["deckCount"] > 0:
            return POKEGEAR
        return None

    def _energy_switch(obs: dict, me: dict, opp: dict, options: list[dict], now: float) -> dict | None:
        """The Energy Switch that adds most to the plan, if it adds a real step."""
        board = _board(me)
        active = _active(me)
        best, best_gain = None, 14.0
        for src in board:
            for e in set(src.get("energies") or []):
                for dst in board:
                    if dst is src:
                        continue

                    def move(mons, s=src["serial"], d=dst["serial"], e=e):
                        mons[s]["energies"].remove(e)
                        mons[d]["energies"].append(e)

                    gain = _plan_value_with(obs, me, opp, options, move) - now
                    en = src.get("energies") or []
                    if src["id"] == MUNKIDORI and e == DARKNESS and en.count(DARKNESS) == 1:
                        gain -= 8.0
                    elif src["id"] in MEGAS and len(en) <= 3:
                        gain -= 5.0
                    if dst is active and gain > 0:
                        gain += 0.1
                    if gain > best_gain:
                        best, best_gain = {"src": src["serial"], "energy": e, "dst": dst["serial"]}, gain
        return best

    def _munki_move(me: dict, opp: dict, plan: dict) -> dict | None:
        """(source, count, target) for the next Adrena-Brain: the plan's counters first, then
        spare damage onto whatever it brings closest to a Knock Out."""
        board = _board(me)
        active = _active(me)
        opp_active = _active(opp)
        if opp_active is None:
            return None

        def source(want: int) -> tuple[dict, int] | None:
            best = None
            for m in board:
                c = _counters(m)
                if c <= 0:
                    continue
                n = min(3, c, want)
                if m is active and c - n == 6:  # never leave our Active on Terminal Period's number
                    n -= 1
                if n <= 0:
                    continue
                key = (n, m is active, c)
                if best is None or key > best[0]:
                    best = (key, m, n)
            return (best[1], best[2]) if best else None

        on_target = plan["target"] == opp_active["serial"]  # the gust (if any) has been played
        if plan["need"] > 0 and on_target:
            s = source(plan["need"])
            if s:
                return {"src": s[0]["serial"], "count": s[1], "target": opp_active["serial"]}
        for serial, need in plan["snipes"]:
            tgt = next((m for m in _board(opp) if m["serial"] == serial and m["hp"] > 0), None)
            if tgt is not None:
                s = source((tgt["hp"] + 9) // 10)
                if s:
                    return {"src": s[0]["serial"], "count": s[1], "target": serial}
        if plan["need"] > 0:  # the counters wait for the gust
            return None
        s = source(3)
        if s is None:
            return None
        best = None
        for m in _board(opp):
            if m["hp"] <= 0:
                continue
            is_active = m is opp_active
            if is_active and plan["attack"] == TERMINAL_PERIOD and on_target:
                continue  # exactly 6 has to stay exactly 6
            hp = m["hp"] - s[1] * 10 - (plan["damage"] if is_active and on_target and not plan["ko"] else 0)
            if is_active and plan["ko"] and on_target:
                key = 0.0  # already taken by the attack
            else:
                key = _prizes(m) * 100.0 / max(hp, 5)
            if best is None or key > best[0]:
                best = (key, m)
        if best is None:
            return None
        return {"src": s[0]["serial"], "count": s[1], "target": best[1]["serial"]}

    def _main(obs: dict) -> int:
        s = obs["select"]
        options = s["option"]
        cur = obs["current"]
        me, opp = _me(obs), _opp(obs)
        hand = _hand(me)
        board = _board(me)
        active = _active(me)
        st["pending"] = {}
        by_type: dict[int, list[int]] = {}
        for i, o in enumerate(options):
            by_type.setdefault(o["type"], []).append(i)
        end = by_type.get(OPT_END, [len(options) - 1])[0]
        playable = {hand[options[i]["index"]] for i in by_type.get(OPT_PLAY, []) if options[i].get("index", 99) < len(hand)}

        # 1. Pokémon onto the Bench.
        free = me.get("benchMax", 5) - len(me.get("bench") or [])
        if free > 0:
            board_ids = [m["id"] for m in board]
            for cid in bench_wanted(board_ids, free):
                if cid in playable:
                    return _play_index(options, hand, cid)
            if not me.get("bench"):  # never sit on a lone Active
                for cid in LEAD_ORDER:
                    if cid in playable:
                        return _play_index(options, hand, cid)
            if PRECIOUS_TROLLEY in playable:
                finds = [c for c in bench_wanted(board_ids, free) if _in_deck(me, c) > 0]
                if len(finds) >= 2 or (finds and free >= 3):
                    return _play_index(options, hand, PRECIOUS_TROLLEY)

        plan = _plan(obs, me, opp, options)

        # 2. Energy for the turn: what adds most to the plan, then what the board needs.
        if by_type.get(OPT_ATTACH):
            opp_taken = 6 - _prizes_left(opp)
            best, best_score = None, 0.0
            seen: dict[tuple[int, int], float] = {}
            for i in by_type[OPT_ATTACH]:
                o = options[i]
                tgt = _mon_at(me, o.get("inPlayArea"), o.get("inPlayIndex", 0))
                if tgt is None or o.get("index", 99) >= len(hand):
                    continue
                e = hand[o["index"]]
                key = (e, tgt["serial"])
                if key not in seen:
                    gain = _plan_value_with(obs, me, opp, options, lambda mons, t=tgt["serial"], e=e: mons[t]["energies"].append(e)) - plan["value"]
                    need = energy_need(tgt, e, tgt is active, board, opp_taken)
                    # Ear Force does 80 more for each Energy on our Active: no spare Energy there.
                    seen[key] = max(gain, 0.0) + need if (need > 0 or gain >= 5) else 0.0
                if seen[key] > best_score:
                    best, best_score = i, seen[key]
            if best is not None:
                return best

        # 3. Items that only add cards.
        if ENERGY_SEARCH in playable and any(_in_deck(me, e) > 0 for e in ENERGY_IDS):
            return _play_index(options, hand, ENERGY_SEARCH)
        if NIGHT_STRETCHER in playable and _stretcher_pick(me, [c["id"] for c in me.get("discard") or []], hand, cur) is not None:
            return _play_index(options, hand, NIGHT_STRETCHER)

        # 4. Supporter, unless the plan gusts.
        if not cur.get("supporterPlayed") and not plan["gust"]:
            sup = _supporter(obs, me, opp, hand, playable)
            if sup is not None:
                return _play_index(options, hand, sup)

        # 5. Energy Switch into a better plan.
        if ENERGY_SWITCH in playable:
            move = _energy_switch(obs, me, opp, options, plan["value"])
            if move:
                st["pending"] = {"eswitch": move}
                return _play_index(options, hand, ENERGY_SWITCH)

        # 6. Special Red Card before the attack (and before Claw of Darkness reads the hand).
        if RED_CARD in playable and opp.get("handCount", 0) >= 4:
            return _play_index(options, hand, RED_CARD)

        # 7. Get the plan's attacker Active, then gust.
        if plan["mode"] == "retreat" and by_type.get(OPT_RETREAT):
            st["pending"] = {"promote": plan["attacker"]}
            return by_type[OPT_RETREAT][0]
        if plan["mode"] == "chains":
            for i in by_type.get(OPT_ABILITY, []):
                src = _mon_at(me, options[i].get("area"), options[i].get("index", 0))
                if src and src["id"] == PECHARUNT:
                    st["pending"] = {"promote": plan["attacker"]}
                    return i
        if plan["gust"] and plan["gust"] in playable:
            st["pending"] = {"gust": plan["target"]}
            return _play_index(options, hand, plan["gust"])

        # 8. Munkidori.
        munkis = [i for i in by_type.get(OPT_ABILITY, [])
                  if (_mon_at(me, options[i].get("area"), options[i].get("index", 0)) or {}).get("id") == MUNKIDORI]
        if munkis:
            move = _munki_move(me, opp, plan)
            if move:
                src = _mon_at(me, options[munkis[0]].get("area"), options[munkis[0]].get("index", 0))
                st["used"].add(src["serial"])
                st["pending"] = {"munki": move}
                return munkis[0]

        # 9. Jumbo Ice Cream once the damage has been used as Munkidori fuel.
        if JUMBO_ICE_CREAM in playable and active is not None:
            c = _counters(active)
            if c >= 6 and c - 8 != 6:
                return _play_index(options, hand, JUMBO_ICE_CREAM)

        # 10. Attack.
        attacks = {options[i]["attackId"]: i for i in by_type.get(OPT_ATTACK, [])}
        if attacks and plan["mode"] == "stay" or attacks and plan["attacker"] == (active or {}).get("serial"):
            if plan["attack"] in attacks:
                return attacks[plan["attack"]]
        if attacks and active is not None and _active(opp) is not None:
            def rank(aid: int) -> float:
                if aid == KALEIDOWALTZ:
                    return kaleido_value(me, deck)
                return attack_damage(aid, active["id"], _active(opp), opp) / 10
            aid = max(attacks, key=rank)
            if rank(aid) > 0:
                return attacks[aid]
        return end

    # --------------------------------------------------------- other selects

    def _stretcher_pick(me: dict, discard: list[int], hand: list[int], cur: dict) -> int | None:
        board = _board(me)
        megas = sum(m["id"] in MEGAS for m in board) + sum(c in MEGAS for c in hand)
        if megas < 2:
            for cid in (MEGA_ABSOL, MEGA_AUDINO):
                if cid in discard:
                    return cid
        if not any(c in ENERGY_IDS for c in hand) and not cur.get("energyAttached"):
            for e in ENERGY_IDS:
                if e in discard and any(energy_need(m, e, m is _active(me), board) > 0 for m in board):
                    return e
        if MUNKIDORI in discard and sum(m["id"] == MUNKIDORI for m in board) + hand.count(MUNKIDORI) < 2:
            return MUNKIDORI
        if not board or megas == 0:
            for cid in (*MEGAS, YVELTAL):
                if cid in discard:
                    return cid
        return None

    def _petrel_pick(obs: dict, me: dict, opp: dict, ids: list[int]) -> int | None:
        """The Trainer the turn needs most (Items work this turn; a Supporter waits a turn)."""
        cur = obs["current"]
        hand = _hand(me)
        board = _board(me)
        active = _active(me)
        free = me.get("benchMax", 5) - len(me.get("bench") or [])
        finds = [c for c in bench_wanted([m["id"] for m in board], free) if c in (s_deck := [x["id"] for x in obs["select"].get("deck") or []])]
        megas = sum(m["id"] in MEGAS for m in board) + sum(c in MEGAS for c in hand)
        needs_energy = any(energy_need(m, DARKNESS, m is active, board) > 0 for m in board)
        order = []
        if len(finds) >= 2 or (finds and megas == 0):
            order.append(PRECIOUS_TROLLEY)
        if megas == 0:
            order += [CYRANO, LILLIE] if LILLIE not in hand else [CYRANO]
        if needs_energy and not cur.get("energyAttached") and not any(c in ENERGY_IDS for c in hand):
            order.append(ENERGY_SEARCH)
        if active is not None and len(active.get("energies") or []) >= 3 and _counters(active) >= 8 \
                and JUMBO_ICE_CREAM not in hand:
            order.append(JUMBO_ICE_CREAM)
        if _prizes_left(opp) <= 3 and opp.get("handCount", 0) >= 5 and RED_CARD not in hand:
            order.append(RED_CARD)
        if _stretcher_pick(me, [c["id"] for c in me.get("discard") or []], hand, cur) in MEGAS:
            order.append(NIGHT_STRETCHER)
        powered = any(can_pay(m.get("energies") or [], typed, total) for m in board
                      for aid, typed, total in ATTACKS.get(m["id"], ()) if aid not in (KALEIDOWALTZ, CLUTCH, RAM))
        nxt = [BOSS, LILLIE] if powered else [LILLIE, BOSS]  # next turn's Supporter
        order += [c for c in nxt if c not in hand]
        order += [ENERGY_SWITCH, *nxt, POKEGEAR, JUMBO_ICE_CREAM, NIGHT_STRETCHER, RED_CARD, PETREL]
        return next((c for c in order if c in ids), None)

    def _gear_pick(me: dict, opp: dict, ids: list[int]) -> int | None:
        hand = _hand(me)
        megas = sum(m["id"] in MEGAS for m in _board(me)) + sum(c in MEGAS for c in hand)
        order = [CYRANO] if megas < 2 else []
        order += [LILLIE] if len(hand) <= 3 else []
        order += [PETREL, BOSS, LILLIE, XEROSIC, LISIA, CYRANO]
        return next((c for c in order if c in ids), None)

    def _promote(obs: dict, me: dict, opp: dict, cands: list[dict]) -> dict:
        """Who goes Active when one has to: the best attack into their Active now, then with
        one more Energy, then the cheapest wall."""
        opp_active = _active(opp)
        chunks = fuel_chunks(_board(me), st["used"])
        left = _prizes_left(me)
        kv = kaleido_value(me, deck)

        def key(m: dict) -> tuple:
            now = soon = 0.0
            if opp_active is not None:
                bench = opp.get("bench") or []
                now = strike(m, opp_active, bench, chunks, opp, left, True, kv)["value"]
                more = dict(m, energies=list(m.get("energies") or []) + [DARKNESS])
                soon = strike(more, opp_active, bench, chunks, opp, left, True, kv)["value"]
            wall = {YVELTAL: 5, MEGA_AUDINO: 4, MUNKIDORI: 3, MEGA_ABSOL: 2, PSYDUCK: 1}.get(m["id"], 0)
            return (now, soon, wall, m["hp"])

        return max(cands, key=key)

    def _card_id(obs: dict, opt: dict) -> int | None:
        area = opt.get("area")
        if area == AREA_DECK:
            cards = obs["select"].get("deck") or []
        elif area == AREA_LOOKING:
            cards = obs["current"].get("looking") or []
        else:
            key = {AREA_HAND: "hand", AREA_DISCARD: "discard", AREA_ACTIVE: "active", AREA_BENCH: "bench"}.get(area)
            if key is None:
                return None
            pi = opt.get("playerIndex", obs["current"]["yourIndex"])
            cards = obs["current"]["players"][pi].get(key) or []
        idx = opt.get("index", 0)
        return cards[idx]["id"] if idx < len(cards) and cards[idx] else None

    def _choose(obs: dict) -> list[int]:
        s = obs["select"]
        if s is None:
            return deck
        _note_turn(obs)
        options = s["option"]
        stype, ctx = s["type"], s.get("context", -1)
        lo, hi = s["minCount"], min(s["maxCount"], len(options))
        me_i = obs["current"]["yourIndex"]
        me, opp = _me(obs), _opp(obs)
        pending = st["pending"]
        effect = (s.get("effect") or {}).get("id")

        if stype == SEL_MAIN:
            return [_main(obs)]

        if stype == SEL_YES_NO:
            want = OPT_YES if (ctx != CTX_IS_FIRST or go_first) else OPT_NO
            return [next((i for i, o in enumerate(options) if o["type"] == want), 0)]

        if stype == SEL_COUNT:
            want = pending.get("munki", {}).get("count") if ctx == CTX_REMOVE_COUNTER_COUNT else None
            nums = [o.get("number", 0) for o in options]
            if want in nums:
                return [nums.index(want)]
            return [max(range(len(options)), key=lambda i: nums[i])]

        def mon_of(o: dict) -> dict | None:
            return _mon_at(obs["current"]["players"][o.get("playerIndex", me_i)], o.get("area"), o.get("index", 0))

        def by_serial(serial: int | None) -> int | None:
            return next((i for i, o in enumerate(options) if (mon_of(o) or {}).get("serial") == serial), None)

        if stype in (SEL_ATTACHED, SEL_ENERGY):
            move = pending.get("eswitch")

            def rank(i: int) -> tuple:
                o = options[i]
                m = mon_of(o)
                en = (m or {}).get("energies") or []
                e = en[o["energyIndex"]] if o.get("energyIndex", 99) < len(en) else None
                if move and ctx == CTX_SWITCH_ENERGY:
                    return (m is not None and m["serial"] == move["src"] and e == move["energy"], 0, 0)
                # paying a cost: Energy the Pokémon needs least ({D} last)
                return (0, e != DARKNESS, -en.count(e) if e is not None else 0)

            return sorted(range(len(options)), key=rank, reverse=True)[: max(lo, 1)]

        if stype != SEL_CARD:
            return rng.sample(range(len(options)), hi)

        ids = [_card_id(obs, o) for o in options]
        mine = all(o.get("playerIndex", me_i) == me_i for o in options)
        in_play = all(o.get("area") in (AREA_ACTIVE, AREA_BENCH) for o in options)

        if ctx == CTX_SETUP_ACTIVE:
            return [min(range(len(options)), key=lambda i: LEAD_ORDER.index(ids[i]) if ids[i] in LEAD_ORDER else 99)]

        if ctx in (CTX_SETUP_BENCH, CTX_TO_BENCH):
            board_ids = [m["id"] for m in _board(me)]
            free = me.get("benchMax", 5) - len(me.get("bench") or [])
            picked: list[int] = []
            while len(picked) < hi:
                wanted = bench_wanted(board_ids, free - len(picked))
                i = next((i for c in wanted for i in range(len(options)) if ids[i] == c and i not in picked), None)
                if i is None:
                    break
                picked.append(i)
                board_ids.append(ids[i])
            if not picked and ctx == CTX_SETUP_BENCH and not me.get("bench") and lo == 0:
                # an empty Bench loses to one Knock Out: any spare Basic beats none
                spare = [i for i in range(len(options)) if ids[i] in LEAD_ORDER]
                if spare:
                    picked = [min(spare, key=lambda i: LEAD_ORDER.index(ids[i]))]
            return picked

        if ctx in (CTX_SWITCH, CTX_TO_ACTIVE) and in_play:
            if not mine:  # gust
                i = by_serial(pending.get("gust"))
                if i is not None:
                    return [i]
                active = _active(me)
                chunks = fuel_chunks(_board(me), st["used"])

                def gust_rank(i: int) -> tuple:
                    t = mon_of(options[i])
                    if t is None or active is None:
                        return (-1.0, 0.0)
                    bench = [m for m in _board(opp) if m["serial"] != t["serial"]]
                    v = strike(active, t, bench, chunks, opp, _prizes_left(me), True, 0.0)["value"]
                    return (v, -t["hp"])

                return [max(range(len(options)), key=gust_rank)]
            i = by_serial(pending.get("promote"))
            if i is not None:
                return [i]
            cands = [m for m in map(mon_of, options) if m is not None]
            if cands:
                return [by_serial(_promote(obs, me, opp, cands)["serial"]) or 0]
            return [0]

        if ctx == CTX_REMOVE_COUNTER:
            i = by_serial(pending.get("munki", {}).get("src"))
            if i is not None:
                return [i]
            return [max(range(len(options)), key=lambda i: _counters(mon_of(options[i]) or {"maxHp": 0, "hp": 0}))]

        if ctx == CTX_DAMAGE_COUNTER:
            i = by_serial(pending.get("munki", {}).get("target"))
            if i is not None:
                return [i]
            alive = [i for i, o in enumerate(options) if (mon_of(o) or {"hp": 0})["hp"] > 0 and o.get("playerIndex") != me_i]
            if alive:
                return [min(alive, key=lambda i: mon_of(options[i])["hp"] / _prizes(mon_of(options[i])))]
            return [0]

        if ctx == CTX_ATTACH_TO:  # Kaleidowaltz: which Energy cards come out of the deck
            board = [dict(m, energies=list(m.get("energies") or [])) for m in _board(me)]
            active_serial = (_active(me) or {}).get("serial")
            picked = []
            while len(picked) < hi:
                best = None
                for i in range(len(options)):
                    if i in picked or ids[i] is None:
                        continue
                    for m in board:
                        v = energy_need(m, ids[i], m["serial"] == active_serial, board)
                        if v > 0 and (best is None or v > best[0]):
                            best = (v, i, m)
                if best is None:
                    break
                picked.append(best[1])
                best[2]["energies"].append(ids[best[1]])
            return picked if len(picked) >= lo else picked + [i for i in range(len(options)) if i not in picked][: lo - len(picked)]

        if ctx == CTX_ATTACH_FROM and in_play:
            move = pending.get("eswitch")
            if effect == ENERGY_SWITCH and move:
                i = by_serial(move["dst"])
                if i is not None:
                    return [i]
            e = (s.get("contextCard") or {}).get("id", DARKNESS)
            board = _board(me)
            active = _active(me)

            def attach_rank(i: int) -> tuple:
                m = mon_of(options[i])
                if m is None:
                    return (-1.0, 0, 0)
                # nothing needs it: a Benched Pokémon holds it, away from Ear Force
                return (energy_need(m, e, m is active, board), m is not active, -len(m.get("energies") or []))

            return [max(range(len(options)), key=attach_rank)]

        if ctx == CTX_DISCARD and not mine:  # Claw of Darkness: the revealed hand
            seen = [c for c in ids if c is not None]
            return [max(range(len(options)), key=lambda i: (hand_value(ids[i], opp, me, seen) if ids[i] is not None else -1.0, rng.random()))]

        if ctx == CTX_DISCARD and mine:  # Xerosic's Machinations against us: keep the best
            hand = _hand(me)
            order = sorted(range(len(options)), key=lambda i: (hand_value(ids[i], me, opp, hand) if ids[i] is not None else 0.0, rng.random()))
            return order[: max(lo, 1)]

        if ctx == CTX_TO_HAND:
            if all(o.get("area") == AREA_PRIZE for o in options):
                return list(range(hi))
            if effect == PETREL:
                want = _petrel_pick(obs, me, opp, ids)
            elif effect == POKEGEAR:
                want = _gear_pick(me, opp, ids)
            elif effect == TRANSCEIVER:
                want = PETREL
            elif effect == ENERGY_SEARCH:
                board = _board(me)
                want = max((e for e in ENERGY_IDS if e in ids), default=None,
                           key=lambda e: max((energy_need(m, e, m is _active(me), board) for m in board), default=0.0))
            elif effect == NIGHT_STRETCHER:
                want = _stretcher_pick(me, ids, _hand(me), obs["current"])
                if want is None:
                    want = next((c for c in (*MEGAS, MUNKIDORI, DARKNESS, YVELTAL) if c in ids), None)
            elif effect == CYRANO:
                board_ids = [m["id"] for m in _board(me)] + _hand(me)
                order = sorted(MEGAS, key=lambda c: board_ids.count(c))
                picked = []
                for c in order + order:
                    i = next((i for i in range(len(options)) if ids[i] == c and i not in picked), None)
                    if i is not None and len(picked) < hi:
                        picked.append(i)
                return picked if picked or lo == 0 else [0]
            else:
                want = None
            i = next((i for i in range(len(options)) if ids[i] == want), None) if want is not None else None
            if i is not None:
                return [i]
            return [] if lo == 0 else rng.sample(range(len(options)), lo)

        return rng.sample(range(len(options)), max(lo, min(hi, 1)))

    def act(obs: dict) -> list[int]:
        choice = _choose(obs)
        s = obs["select"]
        if s is None:
            return choice
        choice = list(dict.fromkeys(i for i in choice if i is not None and 0 <= i < len(s["option"])))[: s["maxCount"]]
        if len(choice) < s["minCount"]:
            rest = [i for i in range(len(s["option"])) if i not in choice]
            choice += rng.sample(rest, s["minCount"] - len(choice))
        return choice

    return act
