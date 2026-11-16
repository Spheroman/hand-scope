import json

import numpy as np
import pytest
import torch

from hand_scope.agents import random_agent
from hand_scope.baselines import resolve
from hand_scope.decks import DRAGAPULT_DECK
from hand_scope.engine import Game
from hand_scope.rl import belief as B
from hand_scope.rl import features as F
from hand_scope.rl import model as M
from hand_scope.rl.play import GameSpec, Neural, play_games, trajectories_to_arrays
from hand_scope.rl.ppo import PPOConfig, update
from hand_scope.rl.train import TrainConfig, Trainer

SMALL = dict(d=32, layers=1, heads=2, ff=64)
# Positions of the opponent's hand size and prize count in the global vector (features.encode).
_OPP = 10 + 6 + len(F.STATUS)
OPP_HAND, OPP_PRIZES = _OPP + 1, _OPP + 2


def random_replays(n_games: int = 4):
    agents = [random_agent(seed=0), random_agent(seed=1)]
    for _ in range(n_games):
        with Game(DRAGAPULT_DECK, DRAGAPULT_DECK) as g:
            while not g.done:
                g.select(agents[g.to_move](g.obs))
            yield g.replay()


def test_labels_and_card_counter_agree_with_the_hidden_zones():
    for frames in random_replays():
        for f in frames:
            for seat in (0, 1):
                opp = f["current"]["players"][1 - seat]
                y, p = B.labels(f, seat), B.counter_prior(f, seat)
                assert y.shape == p.shape == (B.N_BELIEF,)
                hand, prizes = y[:B.N_TYPES], y[B.N_TYPES:]
                assert hand.sum() == len({c["id"] for c in opp["hand"] if c})
                assert prizes.sum() == len({c["id"] for c in opp["prize"] if c})
                # The counter's bookkeeping never rules out a card that is really there.
                assert ((p >= 0) & (p <= 1)).all() and (p[y == 1] > 0).all()
                hidden = B.Counter(c["id"] for z in ("hand", "prize", "deck") for c in opp[z] or () if c)
                assert not hidden - B.public_unseen(f, seat)
                if opp["handCount"] == 0:
                    assert p[:B.N_TYPES].sum() == 0


def test_counter_probability():
    assert B._p_any(10, 0, 5) == 0 and B._p_any(10, 3, 0) == 0
    assert B._p_any(10, 1, 10) == 1.0 and B._p_any(10, 8, 3) == 1.0
    assert B._p_any(10, 1, 3) == pytest.approx(0.3)
    assert B._p_any(4, 2, 2) == pytest.approx(1 - (2 / 4) * (1 / 3))
    y = np.array([1, 0], np.uint8)
    assert B.bce(np.array([0.5, 0.5]), y) == pytest.approx(np.log(2))


def test_rollouts_carry_labels_from_the_right_decision():
    torch.manual_seed(0)
    model = M.PolicyNet(M.ModelConfig(**SMALL, belief="aux")).eval()
    specs = [GameSpec((Neural("m", record=True), Neural("m", record=True))) for _ in range(4)]
    results = play_games(specs, {"m": model}, generator=torch.Generator().manual_seed(0), labels=True)
    trajs = [t for r in results for t in r.trajs.values()]
    for t in trajs:
        assert t.belief.shape == t.belief_prior.shape == (len(t.encs), B.N_BELIEF)
        for e, y in zip(t.encs, t.belief):
            # Labels describe the opponent at the moment of this decision: never more card
            # types than cards in its hand / prizes as the observation showed them.
            assert y[:B.N_TYPES].sum() <= round(e.glob_num[OPP_HAND] * 10)
            assert y[B.N_TYPES:].sum() <= round(e.glob_num[OPP_PRIZES] * 6)
    hand_sizes = [round(e.glob_num[OPP_HAND] * 10) for t in trajs for e in t.encs]
    assert len(set(hand_sizes)) > 3  # the check above saw varied hands
    assert all(t.belief_prior_hist.shape == t.belief_prior.shape for t in trajs)
    data = trajectories_to_arrays(trajs)
    assert data["belief"].shape == (len(data["actions"]), B.N_BELIEF) and data["belief"].dtype == np.uint8
    assert trajectories_to_arrays([t for r in play_games(specs[:1], {"m": model}) for t in r.trajs.values()])["belief"] is None


def _batch():
    encs = []
    agents = [random_agent(seed=0), random_agent(seed=1)]
    hist = [F.History(), F.History()]
    with Game(DRAGAPULT_DECK, DRAGAPULT_DECK) as g:
        while not g.done and len(encs) < 64:
            hist[g.to_move].observe(g.obs)
            encs.append(F.encode(g.obs, history=hist[g.to_move]))
            g.select(agents[g.to_move](g.obs))
    return F.Flat.stack(encs)


@pytest.mark.parametrize("mode", ["aux", "input"])
def test_policy_gradient_never_reaches_the_belief_head(mode):
    torch.manual_seed(0)
    model = M.PolicyNet(M.ModelConfig(**SMALL, belief=mode))
    b = M.to_torch(_batch().padded())
    logits, value, h = model(b)
    (logits.masked_fill(~b["opt_mask"], 0).sum() + value.sum()).backward()
    assert all(p.grad is None or not p.grad.any() for p in model.belief_head.parameters())
    assert model.belief_head(h).shape == (len(h), B.N_BELIEF)


def test_input_mode_policy_reads_the_belief():
    torch.manual_seed(0)
    model = M.PolicyNet(M.ModelConfig(**SMALL, belief="input")).eval()
    torch.nn.init.normal_(model.policy[-1].weight)
    b = M.to_torch(_batch().padded())
    before = model(b)[0]
    with torch.no_grad():
        model.belief_head[-1].bias.add_(5.0)
    after = model(b)[0]
    mask = b["opt_mask"]
    assert not torch.allclose(before[mask], after[mask])


def test_belief_config_defaults_and_validation():
    assert M.ModelConfig().belief == "none"
    assert M.ModelConfig.from_dict({"d": 128, "layers": 3, "heads": 4, "ff": 256, "pointer": True}).belief == "none"
    assert not hasattr(M.PolicyNet(M.ModelConfig(**SMALL)), "belief_head")
    with pytest.raises(ValueError):
        M.ModelConfig(belief="sideways")


def test_update_trains_the_belief_head():
    torch.manual_seed(0)
    flat = _batch()
    n = len(flat)
    rng = np.random.default_rng(0)
    model = M.PolicyNet(M.ModelConfig(**SMALL, belief="aux"))
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    labels = (rng.random((n, B.N_BELIEF)) < 0.2).astype(np.uint8)
    labels[:, :5] = 1  # learnable: always present
    cfg = PPOConfig(minibatch=64, epochs=1, target_kl=0, belief_coef=1.0)
    zeros = np.zeros(n, np.float32)
    losses = [update(model, opt, flat, np.zeros(n, np.int64), zeros, zeros, zeros, cfg, torch.device("cpu"), rng,
                     belief=labels)["belief_loss"] for _ in range(40)]
    assert np.isfinite(losses).all() and losses[-1] < 0.7 * losses[0]  # floor ~0.45: 45 of 50 columns are coin flips


def test_trainer_with_belief_head(tmp_path):
    cfg = TrainConfig(run=str(tmp_path / "run"), iterations=2, workers=2, games_per_worker=2,
                      snapshot_every=1, eval_every=2, eval_games=4, eval_opponents=["random"],
                      device="cpu", model=M.ModelConfig(**SMALL, belief="aux"))
    Trainer(cfg, log=lambda *_: None).run()
    rows = [json.loads(line) for line in (tmp_path / "run" / "metrics.jsonl").read_text().splitlines()]
    steps = [r for r in rows if "policy_loss" in r]
    assert all(r["belief_loss"] > 0 and 0 < r["belief_prior_hist_loss"] <= r["belief_prior_loss"] + 1e-9 < 1
               for r in steps)
    assert json.loads((tmp_path / "run" / "config.json").read_text())["model"]["belief"] == "aux"
    # Checkpoints with a belief head play in the arena.
    factory, deck = resolve(f"ppo:{tmp_path / 'run' / 'latest.pt'}")
    agents = (factory(deck, seed=0), random_agent(seed=1))
    with Game(deck, deck) as g:
        while not g.done:
            g.select(agents[g.to_move](g.obs))
    cfg.iterations = 3
    t = Trainer(cfg, resume=True, log=lambda *_: None)
    t.run()
    assert t.iteration == 3


@pytest.mark.parametrize("agent", ["heuristic_v5", "random"])
def test_hand_tracker_never_claims_a_card_the_hand_lacks(agent):
    """Against the replay's true hands: the known set is always a subset, it is often
    non-empty, and the counter that uses it scores better than the one without memory."""
    factory, deck = resolve(agent)
    nonempty = n = 0
    bce_plain, bce_hist = [], []
    for game in range(12):
        agents = (factory(deck, seed=2 * game), factory(deck, seed=2 * game + 1))
        trackers, snaps = [B.HandTracker(), B.HandTracker()], []
        with Game(deck, deck) as g:
            while not g.done:
                s = g.to_move
                trackers[s].observe(g.obs)
                snaps.append((s, trackers[s].vector()))
                g.select(agents[s](g.obs))
            frames = g.replay()
        for k, (s, known) in enumerate(snaps):
            hand = B.Counter(c["id"] for c in frames[k]["current"]["players"][1 - s]["hand"] if c)
            assert all(hand[cid] >= known[B._POS[cid]] for cid in B.CARD_IDS)
            n += 1
            nonempty += known.any()
            y = B.labels(frames[k], s)
            with_known = B.counter_prior(frames[k], s, known=known)
            assert (with_known[:B.N_TYPES][known > 0] == 1).all() and (with_known[y == 1] > 0).all()
            bce_plain.append(B.bce(B.counter_prior(frames[k], s), y))
            bce_hist.append(B.bce(with_known, y))
    assert nonempty > 0.1 * n
    assert np.mean(bce_hist) < np.mean(bce_plain)


def _batch_with(view_model):
    """Decisions of a random game encoded through a SeatView (history, counter) for `view_model`."""
    from hand_scope.rl.play import SeatView

    agents = [random_agent(seed=0), random_agent(seed=1)]
    views = [SeatView(view_model), SeatView(view_model)]
    encs = []
    with Game(DRAGAPULT_DECK, DRAGAPULT_DECK) as g:
        while not g.done and len(encs) < 64:
            s = g.to_move
            views[s].observe(g.obs)
            kind, enc = views[s].pending(g.obs, [], DRAGAPULT_DECK, DRAGAPULT_DECK)
            if kind == "choose":
                encs.append(enc)
            g.select(agents[s](g.obs))
    return F.Flat.stack(encs)


def test_belief_net_reads_history_and_policy_loss_never_reaches_it():
    torch.manual_seed(0)
    model = M.PolicyNet(M.ModelConfig(**SMALL, belief="net", belief_d=32, belief_layers=1))
    assert model.cfg.events == 0 and model.history_len == F.N_EVENTS
    b = M.to_torch(_batch_with(model).padded())
    assert "ev_cat" in b
    logits, value, h = model(b)
    (logits.masked_fill(~b["opt_mask"], 0).sum() + value.sum()).backward()
    assert all(p.grad is None or not p.grad.any() for p in model.belief_net.parameters())
    assert any(p.grad is not None and p.grad.any() for p in model.belief_in.parameters())
    model.zero_grad()
    model(b)
    model.belief_logits(h).sum().backward()
    assert any(p.grad is not None and p.grad.any() for p in model.belief_net.parameters())
    # The belief net's output reaches the value head.
    with torch.no_grad():
        v1 = model(b)[1]
        model.belief_net.out[-1].bias.add_(3.0)
        assert not torch.allclose(v1, model(b)[1])


def test_counter_input_model_reads_the_card_counter():
    torch.manual_seed(0)
    model = M.PolicyNet(M.ModelConfig(**SMALL, belief="counter")).eval()
    flat = _batch_with(model)
    assert flat.belief_input is not None and flat.belief_input.shape == (len(flat), B.N_BELIEF)
    assert ((flat.belief_input >= 0) & (flat.belief_input <= 1)).all() and flat.belief_input.any()
    b = flat.padded()
    with torch.no_grad():
        v1 = model(M.to_torch(b))[1]
        v2 = model(M.to_torch(dict(b, belief_input=np.zeros_like(b["belief_input"]))))[1]
    assert not torch.allclose(v1, v2)
    assert not hasattr(model, "belief_head") and not hasattr(model, "belief_net")


@pytest.mark.parametrize("mode", ["net", "counter"])
def test_trainer_and_arena_with_belief_input(tmp_path, mode):
    cfg = TrainConfig(run=str(tmp_path / "run"), iterations=2, workers=2, games_per_worker=2,
                      snapshot_every=1, eval_every=2, eval_games=4, eval_opponents=["random"],
                      device="cpu", model=M.ModelConfig(**SMALL, belief=mode, belief_d=32, belief_layers=1))
    Trainer(cfg, log=lambda *_: None).run()
    steps = [r for r in map(json.loads, (tmp_path / "run" / "metrics.jsonl").read_text().splitlines()) if "policy_loss" in r]
    if mode == "net":
        assert all(r["belief_loss"] > 0 and r["belief_prior_hist_loss"] > 0 for r in steps)
    else:
        assert all("belief_loss" not in r for r in steps)
    factory, deck = resolve(f"ppo:{tmp_path / 'run' / 'latest.pt'}")
    agents = (factory(deck, seed=0), random_agent(seed=1))
    with Game(deck, deck) as g:
        while not g.done:
            g.select(agents[g.to_move](g.obs))


def test_viewer_value_model_with_belief_input(tmp_path):
    from hand_scope.engine import supports_seed
    from hand_scope.replay import play

    if not supports_seed():
        pytest.skip("recording needs the source-built engine")
    path = tmp_path / "net.pt"
    M.save(path, M.PolicyNet(M.ModelConfig(**SMALL, belief="net", belief_d=32, belief_layers=1)), deck=DRAGAPULT_DECK)
    g = play(f"ppo:{path}", "random", 3)
    assert all(0 <= f["value"] <= 1 for f in g["frames"])


def test_current_frame_is_the_pending_decision():
    agents = [random_agent(seed=0), random_agent(seed=1)]
    with Game(DRAGAPULT_DECK, DRAGAPULT_DECK) as g:
        frames = []
        while not g.done:
            frames.append(g.current_frame())
            g.select(agents[g.to_move](g.obs))
        full = g.replay()
    assert frames == full[:len(frames)]


def _oracle_rollout(mode):
    torch.manual_seed(0)
    model = M.PolicyNet(M.ModelConfig(**SMALL, belief=mode)).eval()
    specs = [GameSpec((Neural("m", record=True), Neural("m", record=True))) for _ in range(2)]
    results = play_games(specs, {"m": model}, generator=torch.Generator().manual_seed(0), labels=True)
    return model, [t for r in results for t in r.trajs.values()]


@pytest.mark.parametrize("mode", ["oracle", "oracle_value"])
def test_oracle_models_see_the_true_facts(mode):
    model, trajs = _oracle_rollout(mode)
    for t in trajs:
        # Each decision's input is exactly its belief label: the opponent's real hand and prizes.
        assert np.array_equal(np.stack([e.belief_input for e in t.encs]), t.belief.astype(np.float32))
    b = F.Flat.stack([e for t in trajs for e in t.encs][:64]).padded()
    flipped = dict(b, belief_input=1 - b["belief_input"])
    torch.nn.init.normal_(model.policy[-1].weight)
    with torch.no_grad():
        (l1, v1, _), (l2, v2, _) = model(M.to_torch(b)), model(M.to_torch(flipped))
    mask = torch.from_numpy(b["opt_mask"])
    assert not torch.allclose(v1, v2)
    if mode == "oracle":
        assert not torch.allclose(l1[mask], l2[mask])
    else:  # asymmetric actor-critic: the policy never sees the oracle
        assert torch.equal(l1[mask], l2[mask])


def test_oracle_value_model_plays_without_an_oracle_and_oracle_model_refuses(tmp_path):
    from hand_scope.rl.play import policy_agent

    for mode in ("oracle_value", "oracle"):
        model = M.PolicyNet(M.ModelConfig(**SMALL, belief=mode)).eval()
        if mode == "oracle":
            with pytest.raises(ValueError):
                policy_agent(model)
            continue
        agents = (policy_agent(model), random_agent(seed=1))
        with Game(DRAGAPULT_DECK, DRAGAPULT_DECK) as g:
            while not g.done:
                g.select(agents[g.to_move](g.obs))


@pytest.mark.parametrize("mode", ["oracle", "oracle_value"])
def test_trainer_with_oracle(tmp_path, mode):
    cfg = TrainConfig(run=str(tmp_path / "run"), iterations=2, workers=2, games_per_worker=2,
                      snapshot_every=1, eval_every=2, eval_games=4, eval_opponents=["random"],
                      device="cpu", model=M.ModelConfig(**SMALL, belief=mode))
    Trainer(cfg, log=lambda *_: None).run()
    rows = [json.loads(line) for line in (tmp_path / "run" / "metrics.jsonl").read_text().splitlines()]
    assert rows[-1]["iteration"] == 2 and "eval/random" in rows[-1]


@pytest.mark.parametrize("mode", ["oracle", "counter", "net"])
def test_belief_to_options_feeds_the_option_tokens(mode):
    """With the flag, the belief reaches the logits even with the global-token path cut; without
    it, it does not. A flag model whose option projection is zero is the old model exactly."""
    torch.manual_seed(0)
    extra = dict(belief_d=32, belief_layers=1) if mode == "net" else {}
    old = M.PolicyNet(M.ModelConfig(**SMALL, belief=mode, **extra)).eval()
    new = M.PolicyNet(M.ModelConfig(**SMALL, belief=mode, belief_to_options=True, **extra)).eval()
    assert not hasattr(old, "belief_opt")
    assert set(new.state_dict()) - set(old.state_dict()) == {"belief_opt.weight", "belief_opt.bias"}
    missing, unexpected = new.load_state_dict(old.state_dict(), strict=False)
    assert set(missing) == {"belief_opt.weight", "belief_opt.bias"} and not unexpected
    for m in (old, new):
        torch.nn.init.normal_(m.policy[-1].weight, std=0.5)  # the policy head starts at zero
    new.policy.load_state_dict(old.policy.state_dict())

    b = M.to_torch(_batch_with(old).padded())
    rng = np.random.default_rng(0)
    other = dict(b)
    if mode == "net":
        assert "belief_input" not in b
    else:
        if mode == "oracle":  # the true facts come from the engine frame; any [0, 1] vector does here
            b["belief_input"] = torch.from_numpy(rng.random((len(b["opt_mask"]), B.N_BELIEF), dtype=np.float32))
            other = dict(b)
        assert b["belief_input"].shape == (len(b["opt_mask"]), B.N_BELIEF)
        other["belief_input"] = torch.from_numpy(rng.random(b["belief_input"].shape, dtype=np.float32))

    def run(m, batch, bias=0.0):
        with torch.no_grad():
            if mode == "net":
                m.belief_net.out[-1].bias.add_(bias)
            out = m(batch)
            if mode == "net":
                m.belief_net.out[-1].bias.sub_(bias)
        return out

    swap = 3.0 if mode == "net" else 0.0
    with torch.no_grad():
        torch.nn.init.zeros_(new.belief_opt.weight)
        torch.nn.init.zeros_(new.belief_opt.bias)
    lo, vo, _ = run(old, b)
    ln, vn, _ = run(new, b)
    assert ln.shape == lo.shape == b["opt_mask"].shape and vn.shape == (len(lo),)
    assert torch.equal(lo, ln) and torch.equal(vo, vn)

    # Cut the global-token path: only the option tokens can carry the belief now.
    with torch.no_grad():
        for m in (old, new):
            torch.nn.init.zeros_(m.belief_in.weight)
        torch.nn.init.normal_(new.belief_opt.weight, std=0.5)
    fin = b["opt_mask"]
    assert torch.allclose(run(old, b)[0][fin], run(old, other, swap)[0][fin])
    l1, l2 = run(new, b)[0], run(new, other, swap)[0]
    assert torch.isfinite(l1[fin]).all() and torch.isinf(l1[~fin]).all()
    assert not torch.allclose(l1[fin], l2[fin])


def test_belief_to_options_config():
    assert not M.ModelConfig().belief_to_options
    assert not M.ModelConfig.from_dict({"d": 128, "belief": "oracle"}).belief_to_options
    for mode in ("none", "aux", "input", "oracle_value"):
        with pytest.raises(ValueError):
            M.ModelConfig(belief=mode, belief_to_options=True)


def test_old_oracle_checkpoint_unchanged():
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "results" / "arm5a-s0" / "final.pt"
    if not path.exists():
        pytest.skip("no committed arm 5a checkpoint")
    model = M.load(path)
    assert model.cfg.belief == "oracle" and not model.cfg.belief_to_options and not hasattr(model, "belief_opt")
