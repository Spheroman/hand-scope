import copy
import os
import random

import pytest

from hand_scope.human import HumanGame

CKPT = "results/arm1-ptr-s0/final.pt"


def _play_out(h: HumanGame, rng: random.Random) -> list[dict]:
    states = []
    while not h.g.done:
        s = h.state()
        states.append(s)
        p = s["prompt"]
        k = rng.randint(p["min"], min(p["max"], len(p["options"])))
        h.choose(rng.sample(range(len(p["options"])), k))
    states.append(h.state())
    return states


@pytest.mark.parametrize("seat", [0, 1])
def test_human_game_hides_the_bot_until_the_end(seat):
    rng = random.Random(seat)
    for i in range(5):
        h = HumanGame("heuristic", human_seat=seat, seed=i)
        states = _play_out(h, rng)
        for s in states[:-1]:
            for st in s["steps"]:  # the bot's moves, played back one at a time
                assert st["board"]["bot"]["hand"] is None and not st["board"]["looking"]
                assert all(c is None for c in st["board"]["bot"]["prizes"] + st["board"]["you"]["prizes"])
                assert st["log_end"] <= len(s["log"])
            assert s["board"]["bot"]["hand"] is None
            assert all(c is None for c in s["board"]["bot"]["prizes"] + s["board"]["you"]["prizes"])
            assert all(o["label"] for o in s["prompt"]["options"])
        final = states[-1]
        assert final["done"] and final["result"] in ("win", "loss", "draw")
        assert len(final["board"]["bot"]["hand"]) == final["board"]["bot"]["hand_count"]
        h.close()


def test_human_game_rejects_bad_picks():
    h = HumanGame("random", human_seat=0, seed=0)
    n = len(h.state()["prompt"]["options"])
    with pytest.raises(ValueError):
        h.choose([n])
    with pytest.raises(ValueError):
        h.choose([])
    h.close()


@pytest.mark.skipif(not os.path.exists(CKPT), reason="no arm 1 checkpoint")
def test_lookahead_bot_plays():
    h = HumanGame(f"search:{CKPT}", human_seat=1, seed=0)
    final = _play_out(h, random.Random(0))[-1]
    assert final["done"] and final["bot_label"] == "arm1-ptr-s0/final + lookahead"
    assert h.bot.agent.searched > 0 and h.bot.agent.failed == 0
    h.close()


def test_undo_returns_to_the_previous_decision():
    from hand_scope.engine import supports_seed

    if not supports_seed():
        pytest.skip("undo needs the source-built engine")
    rng = random.Random(3)
    h = HumanGame("heuristic", human_seat=0, seed=4)
    for _ in range(6):
        p = h.state()["prompt"]
        h.choose([rng.randrange(len(p["options"]))] if p["min"] == p["max"] == 1 else list(range(p["min"])))
    before = copy.deepcopy(h.state())
    p = before["prompt"]
    h.choose([0] if p["min"] <= 1 else list(range(p["min"])))
    h.undo()
    after = h.state()
    for k in ("board", "prompt", "log", "turn"):
        assert after[k] == before[k]
    h.close()


def test_saved_game_replays(tmp_path):
    from hand_scope.engine import Game, supports_seed
    from hand_scope.human import load

    if not supports_seed():
        pytest.skip("replaying a saved game needs the source-built engine")
    h = HumanGame("heuristic", human_seat=1, seed=11)
    rng = random.Random(0)
    for _ in range(5):
        p = h.state()["prompt"]
        h.choose([rng.randrange(len(p["options"]))] if p["min"] == p["max"] == 1 else list(range(p["min"])))
    h.choose([0] if h.state()["prompt"]["min"] <= 1 else list(range(h.state()["prompt"]["min"])))
    h.undo()  # undone moves aren't saved
    _play_out(h, rng)
    path = h.save(tmp_path)
    assert h.save(tmp_path) == path  # one file per game
    rec = load(path)
    assert rec["finished"] and rec["undos"] == 1 and rec["human_seat"] == 1
    assert len(rec["frames"]) == len(rec["decisions"]) + 1
    with Game(rec["deck"], rec["deck"], seed=rec["seed"]) as g:
        for d in rec["decisions"]:
            assert g.to_move == d["seat"] and g.obs == d["obs"]
            assert (d["actor"] == "human") == (d["seat"] == 1)
            g.select(d["picks"])
        assert g.done and g.result == rec["result"]
    h.close()


@pytest.mark.skipif(not os.path.exists(CKPT), reason="no arm 1 checkpoint")
def test_saved_bot_reasoning_and_flags(tmp_path):
    import numpy as np

    from hand_scope.engine import supports_seed
    from hand_scope.human import load

    if not supports_seed():
        pytest.skip("needs the source-built engine")
    h = HumanGame(f"search:{CKPT}", human_seat=0, seed=3)
    rng = random.Random(0)
    for _ in range(25):
        p = h.state()["prompt"]
        opts = [i for i, o in enumerate(p["options"]) if o["type"] != "End"] or [0]
        h.choose([rng.choice(opts)] if p["min"] == p["max"] == 1 else list(range(p["min"])))
        if h.g.done:
            break
    early, late = [i for i, (seat, _) in enumerate(h.history) if seat == 1][::5][:2]
    h.flag(early, "benched Fez for no reason")
    h.flag(h.last_bot_decision(), "the bot's last move")
    rec = load(h.save(tmp_path))
    cfg = rec["bot_config"]
    assert cfg["kind"] == "search" and cfg["checkpoint"] == CKPT
    assert (cfg["mode"], cfg["k"], cfg["top"], cfg["gate"], cfg["coins"], cfg["reply"]) == ("uniform", 4, 3, 2.0, True, None)
    assert cfg["seed"] == h.bot_seed
    searched = 0
    for d in rec["decisions"]:
        assert len(d["labels"]) == len(d["obs"]["select"]["option"]) and d["move"]
        if d["actor"] != "bot":
            assert "bot" not in d
            continue
        b = d["bot"]
        if not b["forced"]:
            assert abs(sum(x["p"] for x in b["policy"]) - 1) < 1e-3 and -1 <= b["value"] <= 1
        if b["search"]["outcome"] == "searched":
            searched += 1
            s = b["search"]
            scores = np.array(s["scores"])
            assert scores.shape == (cfg["k"], len(s["opts"])) and len(s["opts"]) <= cfg["top"]
            assert d["picks"] == [s["opts"][s["picked"]]] == [s["picked_option"]]
            assert s["kept"] == (s["picked"] == 0 and int(scores.mean(0).argmax()) != 0)
            assert s["opts"][0] == b["policy"][0]["option"]  # ranked: the policy's move first
    assert searched > 0
    assert [f["decision"] for f in rec["flags"]] == sorted({early, h.last_bot_decision()})
    # Undo keeps flags and reasoning of the moves before the undone decision, and drops the rest.
    before = [d.get("bot") for d in rec["decisions"]]
    undone = max(i for i, (seat, _) in enumerate(h.history) if seat == 0)
    h.flag(len(h.history) - 1, "on the last move")
    h.undo()
    rec2 = h.record()
    kept = [f["decision"] for f in rec["flags"] if f["decision"] < undone]
    assert [f["decision"] for f in rec2["flags"]] == kept and early in kept
    assert [d.get("bot") for d in rec2["decisions"]] == before[:len(rec2["decisions"])]
    h.close()


def test_absol_mirror_labels_say_what_they_do():
    """Every option label in Absol mirror games names its card, energy or attack (no bare
    engine types such as "EnergyCard", no "attack #id", no unknown Energy types)."""
    from hand_scope.baselines import registry
    from hand_scope.decks import ABSOL_DECK

    raw_types = {"Card", "EnergyCard", "Energy", "Skill", "Ability", "Attack"}
    seen = set()
    for i in range(12):
        h = HumanGame("heuristic_absol", human_seat=i % 2, seed=i)
        me = registry()["heuristic_absol"](ABSOL_DECK, seed=100 + i)
        while not h.g.done:
            p = h.state()["prompt"]
            for o in p["options"]:
                lab = o["label"]
                assert lab not in raw_types and "attack #" not in lab and "{?}" not in lab and not lab.startswith("?"), (p["context"], lab)
                seen.add((p["context"], o["type"], lab.split(" ")[0]))
                if p["context"] == "SwitchEnergyCard":
                    assert lab.startswith("Move ") and " Energy from " in lab
                if p["context"] == "AttachFrom" and p["source"] == "Energy Switch":
                    assert lab.startswith("Move ") and " to " in lab
                if p["context"] == "RemoveDamageCounterCount":
                    assert "damage counter" in lab and " from " in lab
                if o["type"] == "Attack":
                    assert "·" in lab or lab.startswith("Attack: Kaleidowaltz")
            h.choose(me(h.obs))
        h.close()
    assert {("SwitchEnergyCard", "EnergyCard", "Move"), ("Main", "Attack", "Attack:")} <= seen
