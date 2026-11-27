"""Game farming: positions where the opponent's hand matters, harvested from an oracle policy, as
training data for students with other belief inputs.

`scripts/farm/harvest.py` plays seeded games with an oracle-input policy (arm 5). Wherever its move
with the true facts differs from its move with no information (the facts' average), both moves are
played out to the end of the game by a fixed playout policy (arm 1), in K paired worlds that keep the
opponent's real hand. A position is "clear" when the paired win-rate difference beats z standard
errors; its better move is the label.

A harvest file is JSON lines, one game per line:
    {"seed": int, "gen_seat": 0 | 1, "selections": [[...], ...],   # every selection of the game
     "positions": [{"step": i,          # index into selections: the decision before selections[i]
                    "true": o, "none": o,            # the generator's picks (option indices)
                    "mean": [m_true, m_none],        # playout scores in [-1, 1], for gen_seat
                    "diff": d, "se": s, "clear": bool, "better": o | None}, ...]}

Positions are stored as a replay recipe, not as encodings: `replay_positions` replays each game
(same seed, same selections) and encodes the harvested decisions with the student's own view, so
one harvest serves every student whatever its history length or belief input.

`init_student` builds a student from a source checkpoint (arm 1): the source's architecture and
weights, a different belief mode, and a zero-initialised belief projection, so the student starts
out choosing exactly what the source chooses.
"""

from __future__ import annotations

import json
import zlib
from pathlib import Path

import numpy as np
import torch

from hand_scope.decks import DECK
from hand_scope.engine import Game
from hand_scope.rl import model as M
from hand_scope.rl.features import Flat
from hand_scope.rl.play import SeatView

BELIEF_KEYS = ("belief_in", "belief_opt", "belief_net", "belief_head")


def read_harvest(paths) -> list[dict]:
    """Games from one or more harvest files (JSON lines)."""
    games = []
    for p in [paths] if isinstance(paths, (str, Path)) else paths:
        with open(p) as f:
            games += [json.loads(line) for line in f if line.strip()]
    return games


def held_out(seed: int, every: int = 10) -> bool:
    """The fixed held-out split: about 1 game in `every`, by a hash of the game seed."""
    return zlib.crc32(str(seed).encode()) % every == 0


def labelled(games: list[dict], split: str = "train", clear_only: bool = True, every: int = 10) -> list[dict]:
    """The games of a split ("train", "test" or "all"), keeping only labelled positions."""
    out = []
    for g in games:
        if split != "all" and held_out(g["seed"], every) != (split == "test"):
            continue
        pos = [p for p in g["positions"] if p.get("better") is not None and (p["clear"] or not clear_only)]
        if pos:
            out.append({**g, "positions": pos})
    return out


def replay_positions(model: M.PolicyNet, games: list[dict], deck: list[int] = DECK):
    """Replay `games` and encode each harvested decision as `model` sees it.

    Returns (encodings, targets, rows): one Encoded per position (with the model's belief input:
    the true facts for an oracle model, the counter for a counter model), the index of the
    position's better move among `enc.choices`, and the position records. Positions whose better
    move isn't among the encoding's choices are skipped."""
    encs, targets, rows = [], [], []
    for g in games:
        want = {p["step"]: p for p in g["positions"]}
        last = max(want)
        view = SeatView(model)
        with Game(deck, deck, seed=g["seed"]) as game:
            for i, sel in enumerate(g["selections"]):
                if i > last or game.done:
                    break
                obs = game.obs
                if game.to_move == g["gen_seat"] and obs.get("select") is not None:
                    view.observe(obs)
                    if i in want:
                        frame = game.current_frame() if view.oracle else None
                        kind, enc = view.pending(obs, [], deck, deck, frame)
                        p = want[i]
                        if kind == "choose" and p["better"] in enc.choices:
                            encs.append(enc)
                            targets.append(enc.choices.index(p["better"]))
                            rows.append({"seed": g["seed"], **p})
                game.select(sel)
    return encs, np.asarray(targets, np.int64), rows


def init_student(source: str, cfg: M.ModelConfig, belief_source: str | None = None) -> M.PolicyNet:
    """A student with `cfg`'s belief mode on `source`'s architecture and weights.

    Everything but the belief settings comes from the source checkpoint's config. The belief
    projections (`belief_in`, `belief_opt`) start at zero, so the student's logits and values equal
    the source's exactly. A belief net ("net") starts from `belief_source`'s belief net when given
    (e.g. arm 3's), else at random; either way its output reaches the policy only through the zeroed
    projection."""
    ck = torch.load(source, map_location="cpu", weights_only=False)
    base = M.ModelConfig.from_dict(ck["config"])
    if base.belief != "none":
        raise ValueError(f"{source} is a belief model ({base.belief!r}): start students from a no-belief model (arm 1)")
    belief_fields = {k: getattr(cfg, k) for k in ("belief", "belief_d", "belief_layers", "belief_events", "belief_to_options")}
    scfg = M.ModelConfig(**{**{k: getattr(base, k) for k in base.__dataclass_fields__}, **belief_fields})
    model = M.PolicyNet(scfg)
    missing, unexpected = model.load_state_dict(ck["model"], strict=False)
    bad = [k for k in list(missing) + list(unexpected) if not k.startswith(BELIEF_KEYS)]
    if bad:
        raise ValueError(f"{source}: weights don't fit the student beyond its belief modules: {bad[:5]}")
    with torch.no_grad():
        for name in ("belief_in", "belief_opt"):
            if hasattr(model, name):
                torch.nn.init.zeros_(getattr(model, name).weight)
                torch.nn.init.zeros_(getattr(model, name).bias)
    if belief_source and scfg.belief == "net":
        bk = torch.load(belief_source, map_location="cpu", weights_only=False)
        net = {k.removeprefix("belief_net."): v for k, v in bk["model"].items() if k.startswith("belief_net.")}
        if not net:
            raise ValueError(f"{belief_source} has no belief net")
        model.belief_net.load_state_dict(net)
    return model.eval()


def aux_batch(encs: list, targets: np.ndarray) -> tuple[Flat, np.ndarray]:
    """The positions as one Flat (padded per minibatch by the caller) and their targets."""
    return Flat.stack(encs), targets
