"""Deck lists as 60 card IDs."""

# The default deck from kaggle_environments/envs/cabt/cabt.py. Placeholder
# until the Dragapult list is pinned down.
SAMPLE_DECK: list[int] = (
    [721] * 2 + [722] * 4 + [723] * 4 + [1092] + [1121] * 2 + [1145] * 2
    + [1163] * 2 + [1219] * 4 + [1227] * 4 + [1262] * 2 + [3] * 33
)
assert len(SAMPLE_DECK) == 60
