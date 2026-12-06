"""Game farming (rl/farm.py, scripts/farm/): students start as their source, harvested positions
replay exactly, the imitation loss trains the policy, and a tiny harvest runs end to end."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from hand_scope.agents import random_agent
from hand_scope.decks import DECK as D
from hand_scope.engine import Game, supports_seed
from hand_scope.rl import belief as B
from hand_scope.rl import farm
from hand_scope.rl import features as F
from hand_scope.rl import model as M
from hand_scope.rl.features import Flat
from hand_scope.rl.model import to_torch
from hand_scope.rl.play import SeatView, _pending
from hand_scope.rl.ppo import PPOConfig, update

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "farm"))

seeded = pytest.mark.skipif(not supports_seed(), reason="needs the source-built engine")
SMALL = dict(d=32, layers=1, heads=2, ff=64, events=F.N_EVENTS, pointer=True)


def _tiny(belief="none", seed=0):
    torch.manual_seed(seed)
    m = M.PolicyNet(M.ModelConfig(**SMALL, belief=belief))
    torch.nn.init.normal_(m.policy[-1].weight, std=0.5)  # not the zero init: no ties everywhere
    if hasattr(m, "belief_in"):
        torch.nn.init.normal_(m.belief_in.weight, std=0.5)
    return m.eval()


def _encodings(n=40, seed=0):
    """Choice encodings from a random game, each with a random belief input."""
    rng = np.random.default_rng(seed)
    agents = [random_agent(seed=0), random_agent(seed=1)]
    hist = [F.History(), F.History()]
    encs = []
    with Game(D, D) as g:
        while not g.done and len(encs) < n:
            obs, s = g.obs, g.to_move
            hist[s].observe(obs)
            kind, enc = _pending(obs, [], D, hist[s])
            if kind == "choose":
                enc.belief_input = rng.random(B.N_BELIEF).astype(np.float32)
                encs.append(enc)
            g.select(agents[s](obs))
    return encs


@pytest.mark.parametrize("belief", ["oracle", "counter", "net"])
def test_student_starts_exactly_as_its_source(tmp_path, belief):
    src = _tiny("none")
    path = tmp_path / "src.pt"
    M.save(path, src)
    student = farm.init_student(str(path), M.ModelConfig(belief=belief))
    assert student.cfg.belief == belief and student.cfg.d == src.cfg.d and student.cfg.pointer
    b = to_torch(Flat.stack(_encodings()).padded())
    with torch.no_grad():
        l0, v0, _ = src(b)
        l1, v1, _ = student(b)
    assert torch.equal(l0, l1) and torch.equal(v0, v1)


def test_student_rejects_a_belief_source(tmp_path):
    path = tmp_path / "a5.pt"
    M.save(path, _tiny("oracle"))
    with pytest.raises(ValueError):
        farm.init_student(str(path), M.ModelConfig(belief="counter"))


def test_net_student_takes_a_belief_net(tmp_path):
    a1, a3 = tmp_path / "a1.pt", tmp_path / "a3.pt"
    M.save(a1, _tiny("none"))
    arm3 = M.PolicyNet(M.ModelConfig(**SMALL, belief="net"))
    M.save(a3, arm3)
    student = farm.init_student(str(a1), M.ModelConfig(belief="net"), belief_source=str(a3))
    for k, v in arm3.belief_net.state_dict().items():
        assert torch.equal(student.belief_net.state_dict()[k], v)


def test_imitation_loss_trains_the_policy():
    model = _tiny("none")
    encs = _encodings(60)
    flat = Flat.stack(encs)
    rng = np.random.default_rng(0)
    targets = np.array([int(rng.integers(len(e.choices))) for e in encs], np.int64)

    def ce():
        with torch.no_grad():
            logits = model(to_torch(flat.padded()))[0]
        return float(torch.nn.functional.cross_entropy(logits, torch.from_numpy(targets)))

    before = ce()
    n = len(encs)
    with torch.no_grad():
        logits = model(to_torch(flat.padded()))[0]
    old = torch.log_softmax(logits, -1)[:, 0].numpy()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    cfg = PPOConfig(epochs=1, minibatch=16, amp=False, target_kl=0.0, ent_coef=0.0)
    for _ in range(15):
        stats = update(model, opt, flat, np.zeros(n, np.int64), old, np.zeros(n, np.float32), np.zeros(n, np.float32),
                       cfg, torch.device("cpu"), rng, aux=(flat, targets), aux_coef=1.0, aux_batch=32)
    assert stats["aux_loss"] is not None and ce() < before - 0.1


def _record_game(seed, gen_seat=0):
    """A seeded random game's selections, and its gen_seat main-phase decisions with a choice."""
    agents = [random_agent(seed=seed), random_agent(seed=seed + 1)]
    sels, steps = [], []
    with Game(D, D, seed=seed) as g:
        while not g.done:
            obs = g.obs
            s = obs.get("select")
            if s is not None and g.to_move == gen_seat and s["type"] == 0 and len(s["option"]) > 1:
                steps.append((len(sels), len(s["option"])))
            sel = agents[g.to_move](obs)
            sels.append(list(sel))
            g.select(sel)
    return sels, steps


@seeded
def test_harvested_positions_replay():
    sels, steps = _record_game(123)
    assert steps
    positions = [{"step": i, "true": 0, "none": 1, "mean": [0.2, -0.2], "diff": 0.4, "se": 0.1, "clear": True,
                  "better": n - 1} for i, n in steps[:5]]
    game = {"seed": 123, "gen_seat": 0, "selections": sels, "positions": positions}
    model = _tiny("oracle")
    encs, targets, rows = farm.replay_positions(model, [game])
    assert len(encs) == len(positions)
    # Each replayed encoding is the live one: same options, the true facts as the belief input.
    view = SeatView(model)
    live = {}
    with Game(D, D, seed=123) as g:
        for i, sel in enumerate(sels):
            if g.done:
                break
            obs = g.obs
            if g.to_move == 0 and obs.get("select") is not None:
                view.observe(obs)
                if i in {p["step"] for p in positions}:
                    live[i] = view.pending(obs, [], D, D, g.current_frame())[1]
            g.select(sel)
    for enc, t, row in zip(encs, targets, rows):
        ref = live[row["step"]]
        assert enc.choices == ref.choices and enc.choices[t] == row["better"]
        assert np.array_equal(enc.belief_input, ref.belief_input) and np.array_equal(enc.opt_num, ref.opt_num)


def test_split_is_fixed_and_disjoint():
    games = [{"seed": s, "positions": [{"better": 1, "clear": True}]} for s in range(200)]
    train, test = farm.labelled(games, "train"), farm.labelled(games, "test")
    assert len(train) + len(test) == 200 and 5 <= len(test) <= 40
    assert not {g["seed"] for g in train} & {g["seed"] for g in test}


@seeded
def test_tiny_harvest_runs(tmp_path):
    import harvest
    gen, ref = tmp_path / "gen.pt", tmp_path / "ref.pt"
    M.save(gen, _tiny("oracle", seed=1))
    M.save(ref, _tiny("none", seed=2))
    args = SimpleNamespace(generator=str(gen), opponent=str(ref), referee=str(ref), k=2, z=2.0, warmup=1, verbose=False)
    games = harvest.work(args, [0, 1])
    assert len(games) == 2 and {g["gen_seat"] for g in games} == {0, 1}
    for g in games:
        assert g["result"] in (0, 1, 2) and g["selections"]
        for p in g["positions"]:
            assert p["true"] != p["none"] and 0 <= p["step"] < len(g["selections"])
            if "mean" in p:
                assert all(-1.0 <= m <= 1.0 for m in p["mean"]) and (p["better"] is None) == (not p["clear"])
    assert "candidate positions" in harvest.summarize(games)
