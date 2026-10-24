"""Run single games between two agents on the direct engine binding."""

from __future__ import annotations

from hand_scope.agents import Agent
from hand_scope.engine import Game


def play_game(agents: tuple[Agent, Agent], decks: tuple[list[int], list[int]]) -> int:
    """Play one game; return the winning seat (0/1) or 2 for a draw."""
    with Game(decks[0], decks[1]) as g:
        while not g.done:
            g.select(agents[g.to_move](g.obs))
        return g.result
