"""Frozen heuristic snapshots, for measuring heuristic changes head to head.

Each `heuristic_vN.py` is a copy of `hand_scope/agents.py` taken by
`scripts/snapshot.py`, with the deck it was built on written in. Never edit a
snapshot; take a new one instead.
"""

from __future__ import annotations

import importlib
import pkgutil
from collections.abc import Callable

from hand_scope.agents import Agent, heuristic_agent, random_agent
from hand_scope.baselines import heuristic_absol
from hand_scope.decks import ABSOL_DECK, DRAGAPULT_DECK

AgentFactory = Callable[..., Agent]


def _snapshots() -> list[str]:
    names = [m.name for m in pkgutil.iter_modules(__path__) if m.name.startswith("heuristic_v")]
    return sorted(names, key=_version)


def registry() -> dict[str, AgentFactory]:
    """Agent name -> factory(deck, seed=...). `heuristic` is the working copy."""
    agents: dict[str, AgentFactory] = {"random": random_agent, "heuristic": heuristic_agent}
    for name in _snapshots():
        agents[name] = importlib.import_module(f"{__name__}.{name}").heuristic_agent
    # The Mega Absol Box mirror: its own heuristic, and the random agent on that deck.
    agents["heuristic_absol"] = heuristic_absol.heuristic_agent
    agents["random_absol"] = random_agent
    return agents


def decks() -> dict[str, list[int]]:
    """Agent name -> the deck it plays: the frozen one for snapshots, decks.py otherwise."""
    out = {"random": DRAGAPULT_DECK, "heuristic": DRAGAPULT_DECK}
    for name in _snapshots():
        out[name] = importlib.import_module(f"{__name__}.{name}").DRAGAPULT_DECK
    out["heuristic_absol"] = out["random_absol"] = ABSOL_DECK
    return out


def _version(name: str) -> int:
    tail = name.removeprefix("heuristic_v")
    return int(tail) if tail.isdigit() else -1


PPO_PREFIX = "ppo:"


def resolve(name: str) -> tuple[AgentFactory, list[int]]:
    """Factory and deck for a registered agent or a trained checkpoint,
    `ppo:<path>` (greedy play)."""
    if name.startswith(PPO_PREFIX):
        from hand_scope.rl.agent import checkpoint_agent, checkpoint_deck

        path = name.removeprefix(PPO_PREFIX)
        return (lambda deck, seed=None: checkpoint_agent(path, deck, seed=seed)), checkpoint_deck(path)
    return registry()[name], decks()[name]
