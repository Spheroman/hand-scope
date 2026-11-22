"""The lockstep SearchAgent against the sequential reference (`_ReferenceSearchAgent`).

The engine's search draws its own coin flips and shuffles (seeded from std::random_device), so
the reference does not repeat itself. Instead the reference runs on the real engine through a
recorder that stores every state by its path (world, then the selections played), and the
lockstep agent runs on a replay of that recording: it sees exactly the engine responses the
reference saw, and any selection the reference didn't make has no recorded answer (an error).
Scores then match to float tolerance (the forwards are batched and padded) and so do the choices.
"""

import copy
import os
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from hand_scope.agents import random_agent
from hand_scope.decks import DRAGAPULT_DECK as D
from hand_scope.engine import Game, Search, supports_seed
from hand_scope.rl import belief as B
from hand_scope.rl import model as M
from hand_scope.rl.play import policy_agent
from hand_scope.rl.search import SEL_MAIN, Guesser, SearchAgent, _ReferenceSearchAgent

CKPT = Path(os.environ.get("SEARCH_TEST_CKPT", "results/arm1-ptr-s0/final.pt"))

pytestmark = pytest.mark.skipif(not supports_seed(), reason="needs the source-built engine")


class Unrecorded(KeyError):
    pass


class Recorder:
    """A real Search that also records every state by path. `reset()` between decisions."""

    def __init__(self):
        self.s, self.table = Search(), {}
        self.reset()

    def reset(self):
        self.table.clear()
        self.paths, self.worlds = {}, 0

    def begin(self, inp, **w):
        sid, obs = self.s.begin(inp, **w)
        path = (self.worlds,)
        self.worlds += 1
        self.paths[sid], self.table[path] = path, obs
        return sid, obs

    def step(self, sid, choice):
        nid, obs = self.s.step(sid, choice)
        path = self.paths[sid] + (tuple(choice),)
        self.paths[nid], self.table[path] = path, obs
        return nid, obs

    def clear(self):
        self.s.clear()

    def close(self):
        self.s.close()


class Replay:
    """Serves a Recorder's states: the same paths give the same observations."""

    def __init__(self, rec: Recorder):
        self.rec = rec
        self.reset()

    def reset(self):
        self.paths, self.worlds = {}, 0

    def _serve(self, path):
        if path not in self.rec.table:
            raise Unrecorded(path)
        sid = len(self.paths) + 1
        self.paths[sid] = path
        return sid, self.rec.table[path]

    def begin(self, inp, **w):
        self.worlds += 1
        return self._serve((self.worlds - 1,))

    def step(self, sid, choice):
        return self._serve(self.paths[sid] + (tuple(choice),))

    def clear(self):
        pass

    def close(self):
        pass


DEVICE = os.environ.get("SEARCH_TEST_DEVICE", "cpu")  # where the lockstep agent's forwards run


def _pair(model, k=2, seed=0, bucket=None):
    ref = _ReferenceSearchAgent(model, k=k, seed=seed)
    fast = SearchAgent(copy.deepcopy(model), k=k, seed=seed, bucket=bucket, device=DEVICE, native=False)
    ref.search.close()
    fast.search.close()
    ref.search = Recorder()
    fast.search = Replay(ref.search)
    return ref, fast


def _tiny(belief: str = "none", seed: int = 0) -> M.PolicyNet:
    torch.manual_seed(seed)
    m = M.PolicyNet(M.ModelConfig(d=32, layers=1, heads=2, ff=64, belief=belief))
    torch.nn.init.normal_(m.policy[-1].weight, std=0.5)  # not the zero init: no ties everywhere
    return m.eval()


def _positions(game_seed: int, every: int, limit: int, model: M.PolicyNet | None = None):
    """Main-phase decisions with a choice from a seeded game: (game, obs) at each, played live."""
    agent = policy_agent(model) if model is not None else random_agent(seed=game_seed)
    found = 0
    with Game(D, D, seed=game_seed) as g:
        k = 0
        while not g.done and found < limit:
            s = g.obs["select"]
            if s["type"] == SEL_MAIN and len(s["option"]) > 1 and g.obs["current"]["turn"] > 0:
                k += 1
                if k % every == 0:
                    found += 1
                    yield g
            g.select(agent(g.obs))


def _compare(model, game_seeds, every, limit, k=2, vec=None, bucket=None):
    ref, fast = _pair(model, k, bucket=bucket)
    compared = 0
    try:
        for gs in game_seeds:
            for g in _positions(gs, every, limit, model if vec is None else None):
                obs = g.obs
                me, turn, n = obs["current"]["yourIndex"], obs["current"]["turn"], len(obs["select"]["option"])
                worlds = Guesser("uniform", random.Random(gs * 1000 + turn)).worlds(obs, k, D)
                if worlds is None:
                    continue
                ref.search.reset()
                fast.search.reset()
                ref.net.vec = fast.net.vec = vec
                r0, f0 = ref.rollout_steps, fast.rollout_steps
                rs = ref._scores(g, worlds, n, me, turn)
                fs = fast._scores(g, worlds, n, me, turn)
                np.testing.assert_allclose(fs, rs, atol=1e-4, err_msg=f"game {gs} turn {turn}")
                top = lambda x: np.flatnonzero(x >= x.max() - 1e-4)[0]  # the agent's tie rule
                assert top(fs.sum(0)) == top(rs.sum(0))
                assert fast.rollout_steps - f0 == ref.rollout_steps - r0
                compared += 1
    finally:
        ref.close()
    return compared


@pytest.mark.parametrize("belief", ["none", "oracle_value", "counter", "net"])
def test_lockstep_matches_reference_tiny(belief):
    model = _tiny(belief)
    vec = None if belief in ("none", "oracle_value") else np.full(B.N_BELIEF, 0.3, np.float32)
    assert _compare(model, [11, 12], every=3, limit=6, vec=vec) >= 6


@pytest.mark.skipif(not CKPT.exists(), reason=f"no checkpoint at {CKPT}")
@pytest.mark.parametrize("bucket", [True, False])
def test_lockstep_matches_reference_checkpoint(bucket):
    model = M.load(CKPT)
    assert _compare(model, [70_000, 70_001], every=4, limit=5, bucket=bucket) >= 6


def test_act_consumes_the_same_rng_and_agrees():
    """Whole decisions through `act`: the same seed deals the same worlds (the RNG ends in the
    same state) and the same option is chosen, through a whole game."""
    model = _tiny()
    ref, fast = _pair(model, k=2, seed=5)
    other = random_agent(seed=3)
    try:
        with Game(D, D, seed=21) as g:
            while not g.done:
                if g.to_move == 0:
                    ref.search.reset()
                    fast.search.reset()
                    choice = ref.act(g)
                    assert fast.act(g) == choice
                    assert ref.rng.getstate() == fast.rng.getstate()
                    assert fast.failed == ref.failed
                    g.select(choice)
                else:
                    g.select(other(g.obs))
    finally:
        ref.close()
    assert fast.searched == ref.searched > 0
    assert fast.rollout_steps == ref.rollout_steps


def test_gate_keeps_the_policy_move_unless_clearly_beaten():
    agent = SearchAgent(_tiny(), k=4, gate=2.0)
    try:
        noisy = np.array([[0.0, 0.9], [0.0, -0.5], [0.0, 0.8], [0.0, -0.4]])  # better on average, not clearly
        clear = np.array([[0.0, 0.5], [0.1, 0.6], [-0.1, 0.4], [0.0, 0.5]])
        assert agent._pick(noisy) == 0 and agent.kept == 1
        assert agent._pick(clear) == 1
        agent.gate = None
        assert agent._pick(noisy) == 1  # the plain search takes the best mean
    finally:
        agent.close()


def test_common_coins_answer_every_flip_in_the_lookahead():
    """With `coins`, the lookahead's flips are prompts the agent answers from each world's
    sequence (the engine flips none of its own), and whole games still play through."""
    agent = SearchAgent(_tiny(), k=2, seed=1, coins=True, top=3, gate=1.0, native=False)
    other = random_agent(seed=4)
    try:
        for gs in (31, 32, 33):
            with Game(D, D, seed=gs) as g:
                while not g.done:
                    g.select(agent.act(g) if g.to_move == 0 else other(g.obs))
    finally:
        agent.close()
    assert agent.searched > 0 and agent.failed == 0
    assert agent.coin_flips > 0


@pytest.mark.parametrize("coins", [False, True])
def test_native_rollouts_play_whole_games(coins):  # noqa: F811
    """Rollouts on the engine-side encodings: games play through without fallbacks, and the
    first step of every rollout encodes as the JSON path does."""
    from hand_scope.engine import supports_native
    if not supports_native():
        pytest.skip("needs the native exports")
    agent = SearchAgent(_tiny(), k=2, seed=2, coins=coins, top=3, gate=1.0)
    assert agent.native
    other = random_agent(seed=5)
    try:
        with Game(D, D, seed=41) as g:
            while not g.done:
                g.select(agent.act(g) if g.to_move == 0 else other(g.obs))
    finally:
        agent.close()
    assert agent.searched > 0 and agent.failed == 0 and agent.rollout_steps > 0
    assert agent.coin_flips == 0  # common draws come from the streams, not coin prompts
    assert agent.streams == coins


def test_streams_make_the_lookahead_repeatable():
    """With per-rollout streams, the same worlds and seeds give the same scores every time
    (shuffles and coins included), and the real game's own draws are untouched."""
    from hand_scope.engine import supports_native
    if not supports_native() or not hasattr(Search().engine, "HsStreamSet"):
        pytest.skip("needs the native stream exports")
    model = _tiny()
    a, b = SearchAgent(model, k=2, seed=3, coins=True), SearchAgent(copy.deepcopy(model), k=2, seed=3, coins=True)
    compared = 0
    try:
        for g in _positions(51, every=2, limit=8, model=None):
            obs = g.obs
            me, turn, n = obs["current"]["yourIndex"], obs["current"]["turn"], len(obs["select"]["option"])
            worlds = Guesser("uniform", random.Random(turn)).worlds(obs, 2, D)
            if worlds is None:
                continue
            a.coin_rng, b.coin_rng = random.Random(turn), random.Random(turn)
            np.testing.assert_array_equal(a._scores(g, worlds, n, me, turn), b._scores(g, worlds, n, me, turn))
            compared += 1
    finally:
        a.close()
        b.close()
    assert compared >= 4


@pytest.mark.parametrize("native", [False, True])
def test_two_ply_branches_at_the_opponent_move_and_takes_the_worst(native):
    """`reply`: lines branch at the opponent's first main-phase decision, each line scores as the
    worst of its branches (so never above the greedy reply's line in the same world), and whole
    games play through."""
    from hand_scope.engine import supports_native
    if native and not supports_native():
        pytest.skip("needs the native exports")
    model = _tiny()
    one = SearchAgent(model, k=2, seed=6, coins=True, native=native)
    two = SearchAgent(copy.deepcopy(model), k=2, seed=6, coins=True, native=native, reply=3)
    compared = 0
    try:
        for g in _positions(61, every=2, limit=6, model=None):
            obs = g.obs
            me, turn, n = obs["current"]["yourIndex"], obs["current"]["turn"], len(obs["select"]["option"])
            worlds = Guesser("uniform", random.Random(turn)).worlds(obs, 2, D)
            if worlds is None:
                continue
            one.coin_rng, two.coin_rng = random.Random(turn), random.Random(turn)
            s1, s2 = one._scores(g, worlds, n, me, turn), two._scores(g, worlds, n, me, turn)
            if one.streams:  # same draws: the greedy reply is one of the branches
                assert (s2 <= s1 + 1e-4).all()
            compared += 1
        other = random_agent(seed=7)
        with Game(D, D, seed=62) as g:
            while not g.done:
                g.select(two.act(g) if g.to_move == 0 else other(g.obs))
    finally:
        one.close()
        two.close()
    assert compared >= 3 and two.failed == 0 and two.searched > 0


def test_modes_with_one_seed_deal_the_same_own_deck_worlds():
    """Paired comparisons between guess modes: our own deck and prizes are dealt from their own
    stream, so agents with one seed deal identical own-deck worlds in every mode."""
    with Game(D, D, seed=71) as g:
        while not (g.obs["select"]["type"] == SEL_MAIN and g.obs["current"]["turn"] > 2):
            g.select(random_agent(seed=1)(g.obs))
        obs, frame = g.obs, g.current_frame()
        deals = []
        for mode in ("true", "uniform", "counter"):
            a = SearchAgent(_tiny(), mode=mode, k=3, seed=9)
            w = a.guesser.worlds(obs, 3, D, frame, np.zeros(B.N_TYPES))
            deals.append([(x["my_deck"], x["my_prize"]) for x in w])
            a.close()
    assert deals[0] == deals[1] == deals[2]


def test_subprompt_search_plays_through_and_searches_beyond_the_main_phase():
    """prompts="single": single-pick prompts (new Active, switch-ins, targets) are searched too,
    including ones in the opponent's turn; prompts over deck / prize / looking cards are not."""
    from hand_scope.engine import supports_native
    if not supports_native():
        pytest.skip("needs the native exports")
    from hand_scope.baselines import resolve
    factory, deck = resolve("heuristic_v5")
    agent = SearchAgent(_tiny(), k=2, seed=8, coins=True, top=3, gate=1.0, prompts="single")
    kinds = set()
    try:
        for gs in (81, 82, 83):
            other = factory(deck, seed=gs)
            with Game(D, D, seed=gs) as g:
                while not g.done:
                    if g.to_move == 0:
                        obs = g.obs
                        searchable = agent.searchable(obs)
                        if searchable and obs["select"]["type"] != SEL_MAIN:
                            assert not any(o.get("area") in (1, 6, 12) for o in obs["select"]["option"])
                        choice = agent.act(g)
                        if agent.last_decision["outcome"] == "searched":
                            kinds.add(obs["select"]["type"])
                        g.select(choice)
                    else:
                        g.select(other(g.obs))
    finally:
        agent.close()
    assert agent.failed == 0 and SEL_MAIN in kinds and len(kinds) > 1


def test_horizon_is_two_before_the_agents_next_own_turn():
    obs = {"current": {"turn": 5, "yourIndex": 0, "firstPlayer": 0}}
    assert SearchAgent._horizon(obs) == 5  # own turn 5: stop at turn 7
    obs = {"current": {"turn": 6, "yourIndex": 0, "firstPlayer": 0}}
    assert SearchAgent._horizon(obs) == 5  # opponent's turn 6: stop at own turn 7
    obs = {"current": {"turn": 6, "yourIndex": 1, "firstPlayer": 0}}
    assert SearchAgent._horizon(obs) == 6
