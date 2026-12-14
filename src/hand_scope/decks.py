"""Deck lists as 60 card IDs."""
import os

# Card-ID reference (engine IDs from libcg).
CARD_IDS = {
    # Pokemon
    "Dreepy": 119,
    "Drakloak": 120,
    "Dragapult ex": 121,
    "Munkidori": 112,
    "Budew": 235,
    "Dunsparce": 65,  # TEF 128 (free retreat); 305 is a different Dunsparce
    "Dudunsparce": 66,
    "Meowth ex": 1071,
    "Fezandipiti ex": 140,
    # Trainers — Supporters
    "Lillie's Determination": 1227,
    "Boss's Orders": 1182,
    "Crispin": 1198,
    "Rosa's Encouragement": 1240,
    "Judge": 1213,
    # Trainers — Items
    "Buddy-Buddy Poffin": 1086,
    "Poké Pad": 1152,
    "Crushing Hammer": 1120,
    "Ultra Ball": 1121,
    "Night Stretcher": 1097,
    "Unfair Stamp": 1080,
    "Special Red Card": 1413,
    # Trainers — Stadiums
    "Risky Ruins": 1260,
    # Energy
    "Basic {R} Energy": 2,
    "Basic {P} Energy": 5,
    "Basic {D} Energy": 7,
}

# Dragapult list based on Demi Eaton's build (https://limitlesstcg.com/decks/list/29678), the one
# Riley McKay won Regional Louisville 2026-10-10 with. Ours has
# -1 Crushing Hammer / +1 Special Red Card for extra hand disruption.
DRAGAPULT_DECK: list[int] = (
    [119] * 4    # Dreepy
    + [120] * 4  # Drakloak
    + [121] * 3  # Dragapult ex
    + [112] * 2  # Munkidori
    + [235] * 2  # Budew
    + [65] * 1   # Dunsparce
    + [66] * 1   # Dudunsparce
    + [1071] * 1 # Meowth ex
    + [140] * 1  # Fezandipiti ex
    # Supporters
    + [1227] * 4 # Lillie's Determination
    + [1182] * 3 # Boss's Orders
    + [1198] * 2 # Crispin
    + [1240] * 1 # Rosa's Encouragement
    + [1213] * 1 # Judge
    # Items
    + [1086] * 4 # Buddy-Buddy Poffin
    + [1152] * 4 # Poké Pad
    + [1120] * 3 # Crushing Hammer
    + [1121] * 3 # Ultra Ball
    + [1097] * 3 # Night Stretcher
    + [1080] * 1 # Unfair Stamp
    + [1413] * 1 # Special Red Card
    # Stadiums
    + [1260] * 2 # Risky Ruins
    # Energy
    + [2] * 3    # Basic {R} Energy
    + [5] * 3    # Basic {P} Energy
    + [7] * 3    # Basic {D} Energy
)
assert len(DRAGAPULT_DECK) == 60

# Mega Absol Box ("Absol / Audino"): Rob van de Vijver's list, 7th at Regional Nice 2026-10-17
# (via Limitless). The mirror is the matchup picked for hand knowledge: little card selection,
# and Claw of Darkness reveals the whole hand.
ABSOL_CARD_IDS = {
    # Pokemon
    "Munkidori": 112,
    "Mega Audino ex": 1006,
    "Mega Absol ex": 687,
    "Psyduck": 858,
    "Cornerstone Mask Ogerpon ex": 117,
    "Pecharunt ex": 141,
    "Yveltal": 689,
    "Latias ex": 184,
    # Trainers — Supporters
    "Boss's Orders": 1182,
    "Team Rocket's Petrel": 1219,
    "Lillie's Determination": 1227,
    "Cyrano": 1205,
    "Lisia's Appeal": 1204,
    "Xerosic's Machinations": 1197,
    # Trainers — Items
    "Team Rocket's Transceiver": 1134,
    "Pokégear 3.0": 1122,
    "Special Red Card": 1413,
    "Energy Switch": 1116,
    "Jumbo Ice Cream": 1147,
    "Night Stretcher": 1097,
    "Precious Trolley": 1126,
    "Energy Search": 1119,
    # Trainers — Stadiums
    "Team Rocket's Watchtower": 1256,
    # Energy
    "Basic {D} Energy": 7,
    "Basic {P} Energy": 5,
    "Basic {F} Energy": 6,
}

ABSOL_DECK: list[int] = (
    [112] * 4    # Munkidori
    + [1006] * 2 # Mega Audino ex
    + [687] * 2  # Mega Absol ex
    + [858] * 1  # Psyduck
    + [117] * 1  # Cornerstone Mask Ogerpon ex
    + [141] * 1  # Pecharunt ex
    + [689] * 1  # Yveltal
    + [184] * 1  # Latias ex
    # Supporters
    + [1182] * 4 # Boss's Orders
    + [1219] * 4 # Team Rocket's Petrel
    + [1227] * 3 # Lillie's Determination
    + [1205] * 1 # Cyrano
    + [1204] * 1 # Lisia's Appeal
    + [1197] * 1 # Xerosic's Machinations
    # Items
    + [1134] * 4 # Team Rocket's Transceiver
    + [1122] * 4 # Pokégear 3.0
    + [1413] * 3 # Special Red Card
    + [1116] * 3 # Energy Switch
    + [1147] * 2 # Jumbo Ice Cream
    + [1097] * 2 # Night Stretcher
    + [1126] * 1 # Precious Trolley
    + [1119] * 1 # Energy Search
    # Stadiums
    + [1256] * 2 # Team Rocket's Watchtower
    # Energy
    + [7] * 8    # Basic {D} Energy
    + [5] * 2    # Basic {P} Energy
    + [6] * 1    # Basic {F} Energy
)
assert len(ABSOL_DECK) == 60

# The default deck from kaggle_environments/envs/cabt/cabt.py.
SAMPLE_DECK: list[int] = (
    [721] * 2 + [722] * 4 + [723] * 4 + [1092] + [1121] * 2 + [1145] * 2
    + [1163] * 2 + [1219] * 4 + [1227] * 4 + [1262] * 2 + [3] * 33
)
assert len(SAMPLE_DECK) == 60


# The deck this process plays and learns with: the encoder's card vocabulary, the belief
# targets and every default deck in hand_scope.rl follow it. Chosen once per process, by
# HAND_SCOPE_DECK (worker processes inherit it), because those are fixed at import.
DECKS: dict[str, list[int]] = {"dragapult": DRAGAPULT_DECK, "absol": ABSOL_DECK}
DECK_NAME = os.environ.get("HAND_SCOPE_DECK", "dragapult")
if DECK_NAME not in DECKS:
    raise ValueError(f"HAND_SCOPE_DECK={DECK_NAME!r}: expected one of {sorted(DECKS)}")
DECK: list[int] = DECKS[DECK_NAME]
# The scripted opponents that play this deck, for evaluation (None: the latest heuristic_v*).
BASELINES: dict[str, tuple[str, str | None]] = {"dragapult": ("random", None), "absol": ("random_absol", "heuristic_absol")}
