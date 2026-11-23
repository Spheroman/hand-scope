"""Attack and ability text for option labels (the play page, the replay viewer).

The engine's observations and replay frames name every card but carry attacks only as ids
and abilities not at all, so this is put together from the repo's own data: the heuristics'
attack tables (`agents.py` for Dragapult, `baselines/heuristic_absol.py` for the Mega Absol
Box: ids, Energy costs, damage), and names from the deck notes. Attacks outside those tables
show as "attack #id". Damage is the Absol heuristic's model (`heuristic_absol.attack_damage`:
Weakness, Cornerstone Stance, Terminal Period's exact-6 rule), against the current Defending
Pokémon.
"""

from __future__ import annotations

from hand_scope import agents as AG
from hand_scope.baselines import heuristic_absol as HA

# Energy types: the basic Energy card ids.
ENERGY = {1: "G", 2: "R", 3: "W", 4: "L", 5: "P", 6: "F", 7: "D", 8: "M"}

_NAMES = {
    # Dragapult list
    150: "Petty Grudge", 151: "Bite", 152: "Dragon Headbutt",
    AG.JET_HEADBUTT: "Jet Headbutt", AG.PHANTOM_DIVE: "Phantom Dive", 323: "Itchy Pollen",
    # Mega Absol Box
    HA.TERMINAL_PERIOD: "Terminal Period", HA.CLAW: "Claw of Darkness",
    HA.KALEIDOWALTZ: "Kaleidowaltz", HA.EAR_FORCE: "Ear Force",
    HA.CLUTCH: "Clutch", HA.DARK_FEATHER: "Dark Feather", HA.MIND_BEND: "Mind Bend",
    HA.DEMOLISH: "Demolish", HA.OUTBURST: "Outburst", HA.EON_BLADE: "Eon Blade", HA.RAM: "Ram",
}

# Energy costs: Dragapult's from agents.py, the Absol Box's from heuristic_absol.ATTACKS.
COSTS = {AG.JET_HEADBUTT: "{C}", AG.PHANTOM_DIVE: "{R}{P}", 323: "no Energy"}
for _attacks in HA.ATTACKS.values():
    for _aid, _typed, _total in _attacks:
        COSTS[_aid] = ("".join(f"{{{ENERGY[t]}}}" for t in _typed) + "{C}" * (_total - len(_typed))) or "no Energy"

# Dragapult list damage (agents.ATTACK_DAMAGE, by attack level).
_DRAGAPULT_DAMAGE = {AG.JET_HEADBUTT: AG.ATTACK_DAMAGE[1], 323: AG.ATTACK_DAMAGE[2], AG.PHANTOM_DIVE: AG.ATTACK_DAMAGE[3]}
_ABSOL = {aid for attacks in HA.ATTACKS.values() for aid, _, _ in attacks}

ABILITIES = {
    AG.MUNKIDORI: "Adrena-Brain (move damage counters from your Pokémon to your opponent's)",
    AG.DRAKLOAK: "Recon Directive",
    AG.DUDUNSPARCE: "Run Away Draw (draw 3, shuffle Dudunsparce into your deck)",
    HA.PECHARUNT: "Subjugating Chains",
}


def attack_name(aid: int) -> str:
    return _NAMES.get(aid, f"attack #{aid}")


def attack_label(aid: int, attacker: dict | None = None, defender: dict | None = None,
                 defending_player: dict | None = None) -> str:
    """"Claw of Darkness {D}{D}{C} · 200 damage", with the damage worked out against
    `defender` (the opponent's Active, from `defending_player`) when the repo knows the attack."""
    out = attack_name(aid)
    if aid in COSTS:
        out += " (no Energy)" if COSTS[aid] == "no Energy" else f" {COSTS[aid]}"
    dmg = _damage(aid, attacker, defender, defending_player)
    return f"{out} · {dmg}" if dmg else out


def _damage(aid, attacker, defender, defending_player) -> str | None:
    if aid in _DRAGAPULT_DAMAGE:
        extra = ", then damage counters on the opponent's Bench" if aid == AG.PHANTOM_DIVE else ""
        return f"{_DRAGAPULT_DAMAGE[aid]} damage{extra}"
    if aid not in _ABSOL:
        return None
    if aid == HA.KALEIDOWALTZ:
        return "no damage; attach Energy from your deck to your Pokémon"
    claw = ", then look at the opponent's hand and discard a card from it" if aid == HA.CLAW else ""
    if not (attacker and defender and defending_player):
        rules = {HA.TERMINAL_PERIOD: "Knocks Out a Pokémon with exactly 6 damage counters",
                 HA.EAR_FORCE: "20 + 80 per Energy on the Defending Pokémon",
                 HA.OUTBURST: "60 per Prize card the opponent has taken"}
        return rules.get(aid) or (f"{HA.FLAT_DAMAGE[aid]} damage{claw}" if aid in HA.FLAT_DAMAGE else None)
    dmg = HA.attack_damage(aid, attacker["id"], defender, defending_player)
    if aid == HA.TERMINAL_PERIOD:
        n = HA._counters(defender)
        return (f"Knocks Out {defender['name']} (exactly 6 damage counters)" if dmg
                else f"no damage: needs exactly 6 damage counters on the Defending Pokémon ({defender['name']} has {n})")
    why = []
    if aid == HA.EAR_FORCE:
        why.append(f"20 + 80 × {len(defender.get('energies') or [])} Energy")
    if aid == HA.OUTBURST:
        why.append(f"60 × {6 - HA._prizes_left(defending_player)} Prizes taken")
    if dmg == 0 and defender["id"] == HA.OGERPON:
        why.append("Cornerstone Stance")
    elif attacker["id"] in HA.DARK_TYPE and defender["id"] in HA.DARK_WEAK and aid != HA.DEMOLISH:
        why.append("Weakness ×2")
    return f"{dmg} damage to {defender['name']}" + (f" ({', '.join(why)})" if why else "") + claw
