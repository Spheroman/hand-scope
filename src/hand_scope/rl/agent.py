"""Trained checkpoints as Kaggle-signature agents (for the arena and submission)."""

from __future__ import annotations

from functools import cache

import torch

from hand_scope.agents import Agent
from hand_scope.decks import DRAGAPULT_DECK
from hand_scope.rl import model as M
from hand_scope.rl.play import policy_agent


@cache
def _model(path: str) -> M.PolicyNet:
    torch.set_num_threads(1)
    return M.load(path)


@cache
def _deck(path: str) -> tuple[int, ...]:
    return tuple(torch.load(path, map_location="cpu", weights_only=False).get("deck", DRAGAPULT_DECK))


def checkpoint_deck(path: str) -> list[int]:
    return list(_deck(path))


def checkpoint_agent(path: str, deck: list[int] = DRAGAPULT_DECK, seed: int | None = None, greedy: bool = True) -> Agent:
    return policy_agent(_model(path), deck, greedy=greedy, seed=seed)
