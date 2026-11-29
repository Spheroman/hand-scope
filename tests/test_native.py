"""The native observation exports (scripts/engine_native.h) against the JSON path.

Every check is exact: the C++ encoding must be bit-identical to `features.encode` on the
engine's JSON observation, event rows identical to `History` built from its logs, and the
counter / labels / pending decisions identical to the dict-based code."""

import random
from collections import Counter

import numpy as np
import pytest

from hand_scope.agents import random_agent
from hand_scope.baselines import resolve
from hand_scope.decks import DRAGAPULT_DECK
from hand_scope.engine import Game, Search, supports_native
from hand_scope.rl import belief as B
from hand_scope.rl import features as F
from hand_scope.rl.play import _pending, game_labels, pending_native, search_pending

pytestmark = pytest.mark.skipif(not supports_native(), reason="needs the source-built engine (scripts/build_engine.sh)")

FIELDS = ("glob_num", "glob_cat", "board_num", "board_cat", "board_mask", "opt_num", "opt_cat", "ev_num", "ev_cat", "ev_mask")


def assert_same(a: F.Encoded, b: F.Encoded, where=""):
    assert a.choices == b.choices, where
    for f in FIELDS:
        x, y = getattr(a, f), getattr(b, f)
        if x is None or y is None:
            assert x is None and y is None, (f, where)
            continue
        assert x.dtype == y.dtype and x.shape == y.shape, (f, x.dtype, y.dtype, x.shape, y.shape, where)
        assert x.tobytes() == y.tobytes(), (f, where, np.argwhere(x != y)[:5])


def _picks_prefixes(choice, sel_min, sel_max, n):
    """Every prefix of the submitted choice: the picks a one-at-a-time seat would hold."""
    for k in range(len(choice) + 1):
        yield list(choice[:k])


def _agents(kind: str, seed: int):
    if kind == "random":
        return (random_agent(seed=seed), random_agent(seed=seed + 1)), DRAGAPULT_DECK, DRAGAPULT_DECK
    factory, deck = resolve(kind)
    return (factory(deck, seed=seed), factory(deck, seed=seed + 1)), deck, deck


def _lockstep(kind: str, seed: int, enc_deck):
    """Play one game twice in lockstep, on the JSON path and natively, and check every decision."""
    agents, d0, d1 = _agents(kind, seed)
    hj, hn = [F.History(), F.History()], [F.History(), F.History()]
    tj, tn = [B.HandTracker(), B.HandTracker()], [B.HandTracker(), B.HandTracker()]
    checked = 0
    with Game(d0, d1, seed=seed, record=True) as gj, Game(d0, d1, seed=seed, native=True, record=True) as gn, \
            Search() as search:
        while not gj.done:
            assert not gn.done
            obs, s = gj.obs, gj.to_move
            assert (gn.to_move, gn.info.turn, gn.result) == (s, obs["current"]["turn"], obs["current"]["result"])
            assert gn.obs == obs  # the on-demand JSON is GetBattleData's
            # The serialized bytes are not deterministic even between two JSON games with one seed (the
            # engine's tail bytes vary), so check what they mean: a search begun from either is the same.
            if obs["current"]["turn"] > 0 and checked % 7 == 0:
                w = _truth(gn, s)
                assert search.begin(gn.search_input, **w)[1] == search.begin(gj.search_input, **w)[1]
                search.clear()
            hj[s].observe(obs)
            tj[s].observe(obs)
            raw, num, cat = gn.events()
            hn[s].observe_rows(gn.info.turn, num, cat)
            tn[s].observe_raw(gn.info.turn, s, raw)
            assert len(raw) == len(obs.get("logs") or ())
            assert (tj[s].vector() == tn[s].vector()).all()
            other = d1 if s == 0 else d0
            assert B.counter_prior(obs, s, other).tobytes() == B.game_counter_prior(gn, s, other).tobytes()
            k = tj[s].vector()
            assert B.counter_prior(obs, s, other, known=k).tobytes() == B.game_counter_prior(gn, s, other, known=k).tobytes()
            assert (B.labels(gj.current_frame(), s) == game_labels(gn, s)).all()
            choice = agents[s](obs)
            sel = obs["select"]
            for picks in _picks_prefixes(choice, sel["minCount"], sel["maxCount"], len(sel["option"])):
                kj, wj = _pending(obs, picks, enc_deck, hj[s])
                kn, wn = pending_native(gn, picks, enc_deck, hn[s])
                assert kj == kn, (kj, kn)
                if kj == "choose":
                    assert_same(wj, wn, (kind, seed, checked))
                else:
                    assert wj == wn
                if len(picks) < sel["maxCount"]:  # also without history, and the raw encode
                    assert_same(F.encode(obs, picks, enc_deck), gn.encode(picks, enc_deck))
                checked += 1
            gj.select(choice)
            gn.select(choice)
        assert gn.done and gn.result == gj.result
        assert tuple(gn.info.deck_count) == tuple(p["deckCount"] for p in gj.obs["current"]["players"])
        assert gn.replay() == gj.replay()  # record=True keeps the visualizer frames identical
    return checked


@pytest.mark.parametrize("kind", ["random", "heuristic_v5", "heuristic_v1", "heuristic"])
def test_native_matches_json_every_decision(kind):
    total = 0
    for seed in range(8):
        deck = DRAGAPULT_DECK if seed % 2 == 0 else resolve("heuristic_v2")[1]  # also a deck with off-vocabulary cards
        total += _lockstep(kind, 100 * seed + 7, deck)
    assert total > 1000


def test_native_game_without_seed_and_lazy_obs():
    agents = (random_agent(seed=3), random_agent(seed=4))
    h = F.History()
    with Game(DRAGAPULT_DECK, DRAGAPULT_DECK, native=True) as g:
        with pytest.raises(Exception):
            g.replay()
        while not g.done:
            s = g.to_move
            if s == 0:  # seat 0 encodes natively, seat 1 plays from the lazily built obs
                _, num, cat = g.events()
                h.observe_rows(g.info.turn, num, cat)
                g.encode([], DRAGAPULT_DECK, h)
            g.select(agents[s](g.obs))


def test_history_ring_matches_deque_semantics():
    rng = np.random.default_rng(0)
    for n in (1, 4, 32):
        h = F.History(n)
        rows = []
        for _ in range(50):
            m = int(rng.integers(0, 2 * n + 2))
            num = rng.random((m, F.EVENT_DIM)).astype(np.float32)
            cat = rng.integers(0, 30, (m, F.EVENT_CAT - 1)).astype(np.int16)
            h.observe_rows(1, num, cat)
            rows = (rows + list(zip(num, cat)))[-n:]
            a_num, a_cat, a_mask = h.arrays()
            assert a_mask.sum() == len(rows)
            for i, (rn, rc) in enumerate(rows):
                assert (a_num[i] == rn).all() and (a_cat[i, :-1] == rc).all() and a_cat[i, -1] == len(rows) - 1 - i


def _truth(g: Game, seat: int):
    o = 1 - seat
    return dict(my_deck=g.zone(seat, "deck"), my_prize=g.zone(seat, "prize"), opp_deck=g.zone(o, "deck"),
                opp_prize=g.zone(o, "prize"), opp_hand=g.zone(o, "hand"))


def test_native_search_states_match_json():
    rng = random.Random(0)
    agent = random_agent(seed=5)
    checked = 0
    for game in range(4):
        with Game(DRAGAPULT_DECK, DRAGAPULT_DECK, seed=900 + game, native=True, record=True) as g, Search() as s:
            while not g.done:
                if g.info.turn > 0 and rng.random() < 0.15:
                    w = _truth(g, g.to_move)
                    sid_j, obs_j = s.begin(g.search_input, **w)
                    sid_n = s.begin_id(g.search_input, **w)
                    assert s.obs(sid_n) == obs_j
                    hist = F.History()
                    _, num, cat = s.events(sid_n)
                    hist.observe_rows(s.last.turn, num, cat)
                    href = F.History()
                    href.observe(obs_j)
                    for _ in range(40):
                        if obs_j["current"]["result"] >= 0:
                            break
                        choice = agent(obs_j)
                        sel = obs_j["select"]
                        info = s.info(sid_n)
                        assert (info.your_index, info.turn, info.result, info.n_options) == (
                            obs_j["current"]["yourIndex"], obs_j["current"]["turn"], obs_j["current"]["result"], len(sel["option"]))
                        for picks in _picks_prefixes(choice, sel["minCount"], sel["maxCount"], len(sel["option"])):
                            kj, wj = _pending(obs_j, picks, DRAGAPULT_DECK, href)
                            kn, wn = search_pending(s, sid_n, picks, DRAGAPULT_DECK, history=hist)
                            assert kj == kn
                            if kj == "choose":
                                assert_same(wj, wn)
                                # the JSON-made state encodes the same, read natively
                                assert_same(F.encode(obs_j, picks), s.encode(sid_j, picks))
                            checked += 1
                        me = obs_j["current"]["yourIndex"]
                        assert Counter(DRAGAPULT_DECK) - Counter(s.public(sid_n, 1 - me)) == B.public_unseen(obs_j, me)
                        # one JSON step and one native step from the same parent
                        sid_j, obs_j = s.step(sid_j, choice)
                        sid_n = s.step_id(sid_n, choice)
                        obs_n = s.obs(sid_n)
                        assert (s.last.turn, s.last.result) == (obs_n["current"]["turn"], obs_n["current"]["result"])
                        if obs_n != obs_j:
                            break  # a coin flip or shuffle drew from the search RNG: the children differ
                        _, num, cat = s.events(sid_n)
                        assert len(num) == len(obs_n.get("logs") or ())
                        hist.observe_rows(s.last.turn, num, cat)
                        href.observe(obs_n)
                        sid_j = sid_n
                        obs_j = obs_n
                    s.clear()
                g.select(agent(g.obs))
    assert checked > 200


@pytest.mark.parametrize("belief", ["counter", "oracle", "aux"])
def test_play_games_native_matches_json(belief):
    """Training rollouts end to end: same seeds and sampling RNG, JSON path vs native path, must
    give the same trajectories (features, actions, log-probs, labels, counter estimates)."""
    import torch

    from hand_scope.rl import model as M
    from hand_scope.rl.play import GameSpec, Neural, Scripted, play_games

    torch.manual_seed(0)
    model = M.PolicyNet(M.ModelConfig(d=32, layers=1, heads=2, ff=64, events=F.N_EVENTS, belief=belief)).eval()
    specs = [GameSpec((Neural("m", record=True), Neural("m", record=True)), seed=40 + i) for i in range(3)]
    out = {}
    for native in (False, True):
        # a mixed game too (its scripted seat reads the obs dict); the agent is stateful, so a fresh one per pass
        specs[3:] = [GameSpec((Neural("m", record=True), Scripted(resolve("heuristic_v5")[0](DRAGAPULT_DECK, seed=1))), seed=50)]
        out[native] = play_games(specs, {"m": model}, generator=torch.Generator().manual_seed(0), labels=True, native=native)
    for rj, rn in zip(out[False], out[True]):
        assert (rj.result, rj.decisions, rj.deck_counts) == (rn.result, rn.decisions, rn.deck_counts)
        assert rj.trajs.keys() == rn.trajs.keys()
        for s in rj.trajs:
            tj, tn = rj.trajs[s], rn.trajs[s]
            assert tj.actions == tn.actions and tj.logps == tn.logps and tj.frames == tn.frames
            assert tj.prizes == tn.prizes  # prize shaping sees the same counts both ways
            assert len(tj.encs) == len(tn.encs) > 0
            for a, b in zip(tj.encs, tn.encs):
                assert_same(a, b)
                assert (a.belief_input is None) == (b.belief_input is None)
                if a.belief_input is not None:
                    assert a.belief_input.tobytes() == b.belief_input.tobytes()
            for f in ("belief", "belief_prior", "belief_prior_hist"):
                assert getattr(tj, f).tobytes() == getattr(tn, f).tobytes(), f
