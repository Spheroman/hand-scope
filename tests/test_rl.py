import json

import numpy as np
import pytest
import torch

from hand_scope.agents import random_agent
from hand_scope.baselines import resolve
from hand_scope.decks import DRAGAPULT_DECK
from hand_scope.engine import Game, supports_seed
from hand_scope.rl import features as F
from hand_scope.rl import model as M
from hand_scope.rl.play import GameSpec, Neural, Scripted, play_games, trajectories_to_arrays
from hand_scope.rl.ppo import gae
from hand_scope.rl.train import TrainConfig, Trainer

SMALL = M.ModelConfig(d=32, layers=1, heads=2, ff=64, events=F.N_EVENTS)


def random_observations(n_games: int = 3):
    """Every observation from a few random games, with the picks a random agent made."""
    agents = [random_agent(seed=0), random_agent(seed=1)]
    for _ in range(n_games):
        with Game(DRAGAPULT_DECK, DRAGAPULT_DECK) as g:
            while not g.done:
                obs = g.obs
                choice = agents[g.to_move](obs)
                yield obs, choice
                g.select(choice)


def random_encodings(n_games: int = 1) -> list[F.Encoded]:
    """Every decision of a few random games, encoded with each seat's event history."""
    agents = [random_agent(seed=0), random_agent(seed=1)]
    encs = []
    for _ in range(n_games):
        hist = [F.History(), F.History()]
        with Game(DRAGAPULT_DECK, DRAGAPULT_DECK) as g:
            while not g.done:
                obs, s = g.obs, g.to_move
                hist[s].observe(obs)
                encs.append(F.encode(obs, history=hist[s]))
                g.select(agents[s](obs))
    return encs


def test_encode_options_match_choices():
    for obs, choice in random_observations():
        sel = obs["select"]
        for k in range(len(choice) + 1):
            picks = choice[:k]
            if len(picks) >= sel["maxCount"]:
                break
            enc = F.encode(obs, picks)
            assert len(enc.choices) == len(enc.opt_num) == len(enc.opt_cat)
            assert set(enc.choices) - {-1} == set(range(len(sel["option"]))) - set(picks)
            assert (-1 in enc.choices) == (len(picks) >= sel["minCount"])
            assert enc.glob_num.shape == (F.GLOBAL_DIM,) and np.isfinite(enc.glob_num).all()
            assert np.isfinite(enc.board_num).all() and np.isfinite(enc.opt_num).all()
            assert (enc.opt_cat >= 0).all() and (enc.opt_cat[:, 1:3] < F.N_CARDS).all()


def test_padding_and_board_compaction():
    encs = random_encodings(1)
    flat = F.Flat.stack(encs)
    b = flat.padded()
    width = b["opt_mask"].sum(1)
    assert (width == [len(e.choices) for e in encs]).all()
    # Occupied slots come first, with their original slot ids.
    for i, e in enumerate(encs):
        kept = b["board_slot"][i][b["board_mask"][i]]
        assert list(kept) == list(np.flatnonzero(e.board_mask))
    logits, value, h = M.PolicyNet(SMALL)(M.to_torch(b))
    assert torch.isinf(logits[~torch.from_numpy(b["opt_mask"])]).all()
    assert torch.isfinite(logits[torch.from_numpy(b["opt_mask"])]).all()
    assert ((value > -1) & (value < 1)).all() and h.shape == (len(encs), SMALL.d)


def test_selfplay_records_both_seats():
    torch.manual_seed(0)
    model = M.PolicyNet(SMALL).eval()
    specs = [GameSpec((Neural("m", record=True), Neural("m", record=True))) for _ in range(4)]
    for r in play_games(specs, {"m": model}, generator=torch.Generator().manual_seed(0)):
        assert r.result in (0, 1, 2)
        assert set(r.trajs) == {0, 1}
        rewards = sorted(t.reward for t in r.trajs.values())
        assert rewards == ([0.0, 0.0] if r.result == 2 else [-1.0, 1.0])
        for t in r.trajs.values():
            assert all(lp <= 1e-6 for lp in t.logps)
            assert all(0 <= a < len(e.choices) for a, e in zip(t.actions, t.encs))
    data = trajectories_to_arrays([t for r in play_games(specs[:1], {"m": model}) for t in r.trajs.values()])
    assert data["dones"].sum() == 2 and len(data["actions"]) == len(data["obs"])


def test_neural_vs_scripted():
    model = M.PolicyNet(SMALL).eval()
    specs = [GameSpec((Neural("m"), Scripted(random_agent(seed=i))) if i % 2 == 0
                      else (Scripted(random_agent(seed=i)), Neural("m"))) for i in range(4)]
    assert all(r.result in (0, 1, 2) and not r.trajs for r in play_games(specs, {"m": model}, greedy=True))


def test_gae_terminal_only_reward():
    rewards = np.array([0, 0, 1, 0, -1], np.float32)
    values = np.zeros(5, np.float32)
    dones = np.array([0, 0, 1, 0, 1], bool)
    adv, ret = gae(rewards, values, dones, gamma=1.0, lam=1.0)
    assert ret.tolist() == [1, 1, 1, -1, -1]
    adv, _ = gae(rewards, values, dones, gamma=0.5, lam=1.0)
    assert adv.tolist() == [0.25, 0.5, 1.0, -0.5, -1.0]


def test_checkpoint_plays_in_arena(tmp_path):
    path = tmp_path / "ckpt.pt"
    M.save(path, M.PolicyNet(SMALL), deck=DRAGAPULT_DECK)
    factory, deck = resolve(f"ppo:{path}")
    assert deck == DRAGAPULT_DECK
    agents = (factory(deck, seed=0), random_agent(seed=1))
    with Game(deck, deck) as g:
        while not g.done:
            g.select(agents[g.to_move](g.obs))
        assert g.result in (0, 1, 2)


@pytest.mark.parametrize("overlap", [True, False])
def test_trainer_iterations_and_resume(tmp_path, overlap):
    cfg = TrainConfig(run=str(tmp_path / "run"), iterations=2, workers=2, games_per_worker=2,
                      snapshot_every=1, eval_every=2, eval_games=4, eval_opponents=["random"],
                      overlap=overlap, device="cpu", model=SMALL)
    Trainer(cfg, log=lambda *_: None).run()
    rows = [json.loads(line) for line in (tmp_path / "run" / "metrics.jsonl").read_text().splitlines()]
    assert [r["iteration"] for r in rows] == [1, 2, 2]
    assert "eval/random" in rows[-1] and "deckout/random" in rows[-1] and rows[0]["iter_steps"] > 0
    assert len(list((tmp_path / "run" / "pool").glob("*.pt"))) == 3

    cfg.iterations = 3
    t = Trainer(cfg, resume=True, log=lambda *_: None)
    assert t.iteration == 2 and len(t.pool) == 3
    t.run()
    assert t.iteration == 3


def test_deck_out_detection():
    from hand_scope.competency import lost_by_deck_out, play_range

    assert lost_by_deck_out(result=1, seat=0, deck_left=0)
    assert not lost_by_deck_out(result=0, seat=0, deck_left=0)   # won
    assert not lost_by_deck_out(result=2, seat=0, deck_left=0)   # draw
    assert not lost_by_deck_out(result=1, seat=0, deck_left=12)  # lost on prizes
    games = play_range("random", "random", 0, 4, base_seed=None)
    assert len(games) == 4 and all(g.score in (0.0, 0.5, 1.0) for g in games)


def test_update_survives_single_sample_remainder():
    # n % minibatch == 1 left a one-sample minibatch whose advantage std is NaN,
    # which turned every weight into NaN at arm1-s1 iteration 1359.
    from hand_scope.rl.ppo import PPOConfig, update

    encs = random_encodings(1)[:17]
    flat = F.Flat.stack(encs)
    rng = np.random.default_rng(0)
    model = M.PolicyNet(SMALL)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    actions = np.array([rng.integers(len(e.choices)) for e in encs])
    stats = update(model, opt, flat, actions, np.full(17, -1.0, np.float32), rng.normal(size=17).astype(np.float32),
                   rng.normal(size=17).astype(np.float32), PPOConfig(minibatch=16, epochs=2, target_kl=0),
                   torch.device("cpu"), rng)
    assert all(torch.isfinite(p).all() for p in model.parameters())
    assert np.isfinite(stats["policy_loss"]) and stats["skipped_minibatches"] == 0


def test_recorded_game_for_viewer():
    import json
    from pathlib import Path

    from hand_scope.replay import pick_variety, play

    if not supports_seed():
        pytest.skip("recording needs the source-built engine")
    g = play("heuristic_v5", "random", 3)
    json.dumps(g)  # plain JSON for the viewer
    assert g["winner"] in ("a", "b", "draw") and g["tags"]
    assert g["frames"][-1]["actor"] is None and g["decisions"] == len(g["frames"]) - 1
    decisions = [f for f in g["frames"] if f["actor"] is not None]
    assert all(f["action"] and f["prompt"] for f in decisions)
    assert any(f["action"].startswith("Attack") for f in decisions)
    assert any(e for f in g["frames"] for e in f["events"])
    assert g["prizes_taken"]["a"] == 6 - g["frames"][-1]["prizes_left"][g["seat_a"]]
    # Same game number, same game.
    assert play("heuristic_v5", "random", 3)["frames"][-1] == g["frames"][-1]
    assert pick_variety([g])
    template = (
        Path(__file__).resolve().parents[1]
        / "viewer" / "viewer.html"
    ).read_text(encoding="utf-8")
    assert '<script id="embedded-games" type="application/json">null</script>' in template


def test_recorded_game_has_value_estimates():
    from hand_scope.replay import play

    if not supports_seed():
        pytest.skip("recording needs the source-built engine")
    g = play("ppo:results/arm1-ptr-s0/final.pt", "random", 3)
    assert g["value_model"] == "arm1-ptr-s0/final"
    values = [f["value"] for f in g["frames"]]
    assert all(v is not None and 0 <= v <= 1 for v in values)
    assert values[-1] == {"a": 1.0, "b": 0.0, "draw": 0.5}[g["winner"]]
    decisions = [f for f in g["frames"] if f["actor"] is not None]
    assert all(0 <= f["policy"]["p_top"] <= 1 and f["policy"]["p_chosen"] <= f["policy"]["p_top"] + 1e-6
               for f in decisions if f["policy"]["p_chosen"] is not None)
    # The trained agent plays greedily: its own moves are its policy's top pick.
    own = [f for f in decisions if f["actor"] == g["seat_a"] and f["options"] > 1]
    assert own and all(abs(f["policy"]["p_chosen"] - f["policy"]["p_top"]) < 1e-6 for f in own)
    assert "value" not in play("ppo:results/arm1-ptr-s0/final.pt", "random", 3, value_model=None)["frames"][5]


def test_history_is_each_seats_public_log():
    """Each seat's history is the full event log as that seat received it: every event once,
    the opponent's draws without card ids, newest last with age 0."""
    agents = [random_agent(seed=0), random_agent(seed=1)]
    for _ in range(3):
        hist = [F.History(n=10_000), F.History(n=10_000)]
        with Game(DRAGAPULT_DECK, DRAGAPULT_DECK) as g:
            while not g.done:
                hist[g.to_move].observe(g.obs)
                g.select(agents[g.to_move](g.obs))
            hist[g.to_move].observe(g.obs)
            full = sum(len(fr.get("logs") or []) for fr in g.replay())
        for s, h in enumerate(hist):
            num, cat, mask = h.arrays()
            k = int(mask.sum())
            assert k <= full and (s == g.to_move and k == full or k >= full - 60)
            assert list(cat[:k, 7]) == list(range(k - 1, -1, -1))
            opp_draws = cat[:k][(cat[:k, 0] == 5)]  # type 5: the opponent drew
            assert len(opp_draws) and (opp_draws[:, 1] == 2).all() and (opp_draws[:, 2] == 0).all()
            own_draws = cat[:k][(cat[:k, 0] == 4)]  # type 4: we drew, card known
            assert (own_draws[:, 1] == 1).all() and (own_draws[:, 2] > 1).all()


def test_history_window_and_new_game_reset():
    h = F.History(n=4)
    obs = lambda turn, rnd, logs: {"current": {"turn": turn, "round": rnd, "yourIndex": 0}, "logs": logs}
    h.observe(obs(1, 1, [{"type": 2, "playerIndex": 0}] * 3))
    h.observe(obs(2, 1, [{"type": 10, "playerIndex": 1, "cardId": DRAGAPULT_DECK[0]}] * 3))
    num, cat, mask = h.arrays()
    assert mask.all() and list(cat[:, 0]) == [2, 10, 10, 10] and list(cat[:, 1]) == [1, 2, 2, 2]
    h.observe(obs(0, 2, [{"type": 0, "playerIndex": 0}]))  # next game of the match
    assert h.arrays()[2].sum() == 1


def test_model_reads_events_and_legacy_models_ignore_them():
    encs = random_encodings(1)[40:72]
    b = F.Flat.stack(encs).padded()
    assert b["ev_mask"].any(1).all()
    torch.manual_seed(0)
    model = M.PolicyNet(SMALL).eval()
    torch.nn.init.normal_(model.policy[-1].weight)
    changed = dict(b, ev_cat=b["ev_cat"].copy())
    changed["ev_cat"][..., 2] = 0  # forget every event's card
    with torch.no_grad():
        l1, v1, _ = model(M.to_torch(b))
        l2, v2, _ = model(M.to_torch(changed))
    assert not torch.allclose(v1, v2)
    legacy = M.PolicyNet(M.ModelConfig(d=32, layers=1, heads=2, ff=64, events=0)).eval()
    with torch.no_grad():
        assert torch.equal(legacy(M.to_torch(b))[1], legacy(M.to_torch(changed))[1])
    assert M.ModelConfig().events == 0  # new runs give the history to the belief net, not the policy
    assert M.ModelConfig.from_dict({"d": 128, "layers": 3, "heads": 4, "ff": 256}).events == 0


def test_policy_agent_reads_each_observation_once():
    """One history update per call (per observation), however many picks the selection takes."""
    from hand_scope.rl import play as P

    model = M.PolicyNet(SMALL).eval()
    observed = []
    orig = F.History.observe
    F.History.observe = lambda self, obs: (observed.append(1), orig(self, obs))[1]
    try:
        agent, calls, multi = P.policy_agent(model), 0, 0
        with Game(DRAGAPULT_DECK, DRAGAPULT_DECK) as g:
            while not g.done:
                obs = g.obs
                if g.to_move == 0:
                    calls += 1
                    choice = agent(obs)
                    multi += len(choice) > 1
                else:
                    choice = random_agent(seed=1)(obs)
                g.select(choice)
    finally:
        F.History.observe = orig
    assert calls and len(observed) == calls and multi > 0


def test_prize_potential_and_shaping_telescopes():
    """Each recorded step carries both sides' prizes left; Phi is (opp - own) / 6, and with the
    terminal potential 0 the shaping over a game sums to -Phi(first step) at gamma = 1 (0 here)."""
    import numpy as np
    from hand_scope.rl.play import prize_potential
    assert prize_potential((6, 6)) == 0 and prize_potential((3, 6)) == 0.5 and prize_potential((6, 0)) == -1
    model = M.PolicyNet(M.ModelConfig(d=32, layers=1, heads=2, ff=64)).eval()
    specs = [GameSpec((Neural("m", record=True), Neural("m", record=True)), seed=90 + i) for i in range(3)]
    results = play_games(specs, {"m": model})
    for r in results:
        for seat, t in r.trajs.items():
            assert len(t.prizes) == len(t.encs) and all(0 <= a <= 6 and 0 <= b <= 6 for a, b in t.prizes)
    data = trajectories_to_arrays([t for r in results for t in r.trajs.values()])
    assert data["phi"].shape == data["phi_next"].shape == data["rewards"].shape
    ends = np.flatnonzero(data["dones"])
    start = 0
    for end in ends:
        seg = slice(start, end + 1)
        shaped = (data["phi_next"][seg] - data["phi"][seg]).sum()
        assert abs(shaped + data["phi"][start]) < 1e-5 and data["phi_next"][end] == 0
        start = end + 1
    assert any(data["phi"] != 0)  # prizes do change hands
