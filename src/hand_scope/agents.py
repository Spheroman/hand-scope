"""Baseline agents.

Agents use the Kaggle signature `agent(obs) -> list[int]`, where `obs` is the
observation dict, so the same function works with `hand_scope.Game` and with
a Kaggle submission. When `obs["select"]` is None the agent must return its
deck.
"""

from __future__ import annotations

import random
from collections.abc import Callable

from hand_scope.decks import SAMPLE_DECK

Agent = Callable[[dict], list[int]]


def random_agent(deck: list[int] = SAMPLE_DECK, seed: int | None = None) -> Agent:
    rng = random.Random(seed)

    def act(obs: dict) -> list[int]:
        s = obs["select"]
        if s is None:
            return deck
        return rng.sample(range(len(s["option"])), s["maxCount"])

    return act
