import copy
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from hand_scope.agents import heuristic_agent, random_agent
from hand_scope.decks import DRAGAPULT_DECK
from hand_scope.engine import Game
from hand_scope.rl import features as F
from hand_scope.rl import model as M

ROOT = Path(__file__).resolve().parents[1]
SMALL = dict(d=32, layers=2, heads=2, ff=64)
AREA_BENCH = 5


def bench_position(min_bench: int = 3) -> dict:
    """A main-phase observation with a few benched Pokemon and an attach option onto the bench."""
    agents = (heuristic_agent(seed=0), random_agent(seed=1))
    for seed in range(50):
        with Game(DRAGAPULT_DECK, DRAGAPULT_DECK, seed=seed if _seeded() else None) as g:
            while not g.done:
                obs = g.obs
                me = obs["current"]["players"][obs["current"]["yourIndex"]]
                opts = obs["select"]["option"]
                if (obs["select"]["type"] == 0 and len(me.get("bench") or []) >= min_bench
                        and any(o["type"] == 8 and o.get("inPlayArea") == AREA_BENCH for o in opts)):
                    return copy.deepcopy(obs)
                g.select(agents[g.to_move](obs))
    raise AssertionError("no suitable position found")


def _seeded() -> bool:
    from hand_scope.engine import supports_seed

    return supports_seed()


def reverse_bench(obs: dict) -> dict:
    """The same position with the acting player's bench in reverse order, options renumbered to match."""
    obs = copy.deepcopy(obs)
    me = obs["current"]["yourIndex"]
    bench = obs["current"]["players"][me]["bench"]
    n = len(bench)
    bench.reverse()
    for o in obs["select"]["option"]:
        if o.get("area") == AREA_BENCH and o.get("playerIndex", me) == me:
            o["index"] = n - 1 - o["index"]
        if o.get("inPlayArea") == AREA_BENCH:
            o["inPlayIndex"] = n - 1 - o["inPlayIndex"]
    return obs


def forward(model: M.PolicyNet, obs: dict) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        logits, value, _ = model(M.to_torch(F.Flat.stack([F.encode(obs, history=F.History())]).padded()))
    return logits[0], value[0]


def random_heads(model: M.PolicyNet) -> M.PolicyNet:
    # The policy head starts at zero (uniform policy), which would make any comparison trivial.
    torch.manual_seed(1)
    torch.nn.init.normal_(model.policy[-1].weight, std=0.5)
    return model.eval()


def test_pointer_model_ignores_bench_order():
    obs = bench_position()
    flipped = reverse_bench(obs)
    torch.manual_seed(0)
    model = random_heads(M.PolicyNet(M.ModelConfig(**SMALL)))
    (l1, v1), (l2, v2) = forward(model, obs), forward(model, flipped)
    assert torch.allclose(l1, l2, atol=1e-5) and torch.allclose(v1, v2, atol=1e-5)

    # The slot-embedding model does depend on it: that is what the pointer model removes.
    torch.manual_seed(0)
    legacy = random_heads(M.PolicyNet(M.ModelConfig(**SMALL, pointer=False)))
    assert not torch.allclose(forward(legacy, obs)[0], forward(legacy, flipped)[0], atol=1e-5)


def test_option_pointers_land_on_their_pokemon():
    obs = bench_position()
    b = F.Flat.stack([F.encode(obs)]).padded()
    slots, oc = b["board_slot"][0], b["opt_cat"][0]
    for col, pos in ((3, b["opt_src_pos"][0]), (4, b["opt_tgt_pos"][0])):
        for slot1, p in zip(oc[:, col], pos):
            if slot1 > 0:
                assert p >= 0 and slots[p] == slot1 - 1 and b["board_mask"][0, p]
            else:
                assert p == -1
    assert (b["opt_tgt_pos"][0] >= 0).any()  # the attach options onto the bench


def test_config_defaults_and_legacy():
    assert M.ModelConfig().pointer
    assert not M.ModelConfig.from_dict({"d": 128, "layers": 3, "heads": 4, "ff": 256}).pointer
    assert M.ModelConfig.from_dict(asdict(M.ModelConfig())).pointer


@pytest.mark.parametrize("run", ["arm1-slot-s0", "arm1-slot-s1"])
def test_committed_checkpoints_still_load(run, tmp_path):
    path = ROOT / "results" / "legacy" / run / "final.pt"
    model = M.load(path)
    assert not model.cfg.pointer
    obs = bench_position()
    logits, value = forward(model, obs)
    n = len(F.encode(obs).choices)  # the rest is padding, masked to -inf
    assert torch.isfinite(logits[:n]).all() and torch.isinf(logits[n:]).all() and -1 < value < 1

    # And a new-style checkpoint round-trips as a pointer model.
    new = tmp_path / "new.pt"
    M.save(new, M.PolicyNet(M.ModelConfig(**SMALL)))
    assert M.load(new).cfg.pointer


def test_pointer_model_trains_and_plays(tmp_path):
    from hand_scope.rl.play import GameSpec, Neural, play_games, trajectories_to_arrays
    from hand_scope.rl.ppo import PPOConfig, gae, update

    torch.manual_seed(0)
    model = M.PolicyNet(M.ModelConfig(**SMALL)).eval()
    results = play_games([GameSpec((Neural("m", record=True), Neural("m", record=True))) for _ in range(2)], {"m": model},
                         generator=torch.Generator().manual_seed(0))
    data = trajectories_to_arrays([t for r in results for t in r.trajs.values()])
    adv, ret = gae(data["rewards"], data["values"], data["dones"], 0.995, 0.95)
    stats = update(model, torch.optim.Adam(model.parameters(), 1e-3), data["obs"], data["actions"], data["logps"], adv, ret,
                   PPOConfig(minibatch=256, epochs=1), torch.device("cpu"), np.random.default_rng(0))
    assert np.isfinite(stats["policy_loss"]) and all(torch.isfinite(p).all() for p in model.parameters())
