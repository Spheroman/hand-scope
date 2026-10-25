"""Deck lists as 60 card IDs."""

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

# Dragapult list based on Demi Eaton's Louisville Regional build,
# with -1 Crushing Hammer / +1 Special Red Card for extra hand disruption.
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

# The default deck from kaggle_environments/envs/cabt/cabt.py.
SAMPLE_DECK: list[int] = (
    [721] * 2 + [722] * 4 + [723] * 4 + [1092] + [1121] * 2 + [1145] * 2
    + [1163] * 2 + [1219] * 4 + [1227] * 4 + [1262] * 2 + [3] * 33
)
assert len(SAMPLE_DECK) == 60
