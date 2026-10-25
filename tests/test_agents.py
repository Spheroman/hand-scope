import json
import platform
from pathlib import Path

import pytest

from hand_scope.baselines import decks, registry
from hand_scope.engine import Game, lib, supports_seed

ROOT = Path(__file__).resolve().parents[1]
SOURCE_BUILD = ROOT / "build" / ("libcg.dylib" if platform.system() == "Darwin" else "libcg.so")
AGENTS = registry()
DECKS = decks()


def play(a: str, b: str, seed: int, game_seed: int | None = None, engine=None) -> Game:
    """Play one finished game; any move the engine rejects raises EngineError."""
    agents = (AGENTS[a](DECKS[a], seed=seed), AGENTS[b](DECKS[b], seed=seed + 1))
    g = Game(DECKS[a], DECKS[b], seed=game_seed, engine=engine)
    while not g.done:
        g.select(agents[g.to_move](g.obs))
    return g


@pytest.mark.parametrize("opponent", ["random", "heuristic"])
def test_heuristic_plays_legal_games(opponent):
    for i in range(30):
        a, b = ("heuristic", opponent) if i % 2 == 0 else (opponent, "heuristic")
        with play(a, b, seed=i) as g:
            assert g.result in (0, 1, 2)


@pytest.mark.parametrize("name", [n for n in AGENTS if n.startswith("heuristic_v")])
def test_snapshot_plays_legal_games(name):
    for i in range(6):
        with play(name, "random", seed=i) as g:
            assert g.result in (0, 1, 2)


@pytest.mark.parametrize("name", [n for n in AGENTS if n.startswith("heuristic_v")])
def test_snapshot_deck_is_frozen(name):
    source = (ROOT / "src" / "hand_scope" / "baselines" / f"{name}.py").read_text()
    assert "from hand_scope.decks import" not in source
    assert len(DECKS[name]) == 60


@pytest.mark.skipif(not SOURCE_BUILD.exists(), reason="needs the source-built engine (scripts/build_engine.sh)")
def test_seeded_games_replay_exactly():
    engine = lib(SOURCE_BUILD)
    assert supports_seed(engine)

    def replay(game_seed: int, interleaved: Game | None = None) -> str:
        agents = (AGENTS["heuristic"](DECKS["heuristic"], seed=1), AGENTS["random"](DECKS["random"], seed=2))
        other = (AGENTS["random"](DECKS["random"], seed=3), AGENTS["random"](DECKS["random"], seed=4))
        with Game(DECKS["heuristic"], DECKS["random"], seed=game_seed, engine=engine) as g:
            while not g.done:
                if interleaved is not None and not interleaved.done:
                    interleaved.select(other[interleaved.to_move](interleaved.obs))
                g.select(agents[g.to_move](g.obs))
            return json.dumps(g.replay())

    first = replay(42)
    assert replay(42) == first
    assert replay(43) != first
    with Game(DECKS["random"], DECKS["random"], seed=7, engine=engine) as other_game:
        assert replay(42, interleaved=other_game) == first


def test_seed_needs_source_build():
    if supports_seed():
        pytest.skip("default engine is a source build")
    with pytest.raises(Exception, match="source-built"):
        Game(DECKS["heuristic"], DECKS["heuristic"], seed=1)
