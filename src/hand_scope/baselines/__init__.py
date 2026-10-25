"""Frozen heuristic snapshots, for measuring heuristic changes head to head.

Each `heuristic_vN.py` is a verbatim copy of `hand_scope/agents.py` taken by
`scripts/snapshot.py`. Never edit a snapshot; take a new one instead.
"""

from __future__ import annotations

import importlib
import pkgutil
from collections.abc import Callable

from hand_scope.agents import Agent, heuristic_agent, random_agent

AgentFactory = Callable[..., Agent]


def registry() -> dict[str, AgentFactory]:
    """Agent name -> factory(seed=...). `heuristic` is the working copy."""
    agents: dict[str, AgentFactory] = {"random": random_agent, "heuristic": heuristic_agent}
    for mod in sorted(pkgutil.iter_modules(__path__), key=lambda m: _version(m.name)):
        if mod.name.startswith("heuristic_v"):
            agents[mod.name] = importlib.import_module(f"{__name__}.{mod.name}").heuristic_agent
    return agents


def _version(name: str) -> int:
    tail = name.removeprefix("heuristic_v")
    return int(tail) if tail.isdigit() else -1
