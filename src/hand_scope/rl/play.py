"""Playing games with the network: batched across many games, one pick at a time.

A selection asks for between `minCount` and `maxCount` options. The policy
picks one option per forward pass; once `minCount` picks are in, a STOP choice
is offered as well. Picks with only one legal choice are made without the
network and are not recorded.

With `labels`, each recorded decision also gets belief targets for the belief
head (`rl/belief.py`): after the game, the engine's full-information replay is
read, and the frame of each recorded decision gives the opponent's hidden hand
and prizes at that moment, along with the card counter's estimates of them:
without memory, and with the cards the seat's public log shows going into the
opponent's hand (`belief.HandTracker`, kept per seat during play).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Hashable
from dataclasses import dataclass, field

import numpy as np
import torch

from hand_scope.agents import Agent
from hand_scope.decks import DRAGAPULT_DECK
from hand_scope.engine import Game
from hand_scope.rl import belief as B
from hand_scope.rl.features import Encoded, Flat, History, encode
from hand_scope.rl.model import PolicyNet, to_torch

# Safety net against a game that never ends; scored as a draw.
MAX_DECISIONS = 3000


def _pending(obs: dict, picks: list[int], deck: list[int], history: History | None = None) -> tuple[str, object]:
    """What a neural seat must do next: ("submit", picks) when the selection is
    complete, ("forced", option) for a single legal pick, else ("choose", enc)."""
    sel = obs["select"]
    n = len(sel["option"])
    if len(picks) >= min(sel["maxCount"], n):
        return "submit", picks
    if n - len(picks) == 1 and len(picks) < sel["minCount"]:
        return "forced", next(i for i in range(n) if i not in picks)
    return "choose", encode(obs, picks, deck, history)


@dataclass
class Neural:
    """A seat played by a network. `key` groups seats sharing one model for batching."""

    key: Hashable
    record: bool = False


@dataclass
class Scripted:
    agent: Agent


Seat = Neural | Scripted


@dataclass
class Trajectory:
    """Recorded decisions of one neural seat in one game."""

    encs: list[Encoded] = field(default_factory=list)
    actions: list[int] = field(default_factory=list)
    logps: list[float] = field(default_factory=list)
    values: list[float] = field(default_factory=list)
    frames: list[int] = field(default_factory=list)  # engine decision (replay frame) of each step
    known: list[np.ndarray] = field(default_factory=list)  # HandTracker vector at each step (with `labels`)
    reward: float = 0.0
    belief: np.ndarray | None = None        # [T, N_BELIEF] uint8 labels (with `labels`)
    belief_prior: np.ndarray | None = None  # [T, N_BELIEF] float32 card counter, no memory
    belief_prior_hist: np.ndarray | None = None  # [T, N_BELIEF] float32 card counter with HandTracker


@dataclass
class _Live:
    game: Game
    seats: tuple[Seat, Seat]
    decks: tuple[list[int], list[int]]
    picks: list[int] = field(default_factory=list)
    enc: Encoded | None = None
    decisions: int = 0
    trajs: dict[int, Trajectory] = field(default_factory=dict)
    histories: dict[int, History] = field(default_factory=dict)  # neural seats whose model reads events
    trackers: dict[int, B.HandTracker] = field(default_factory=dict)  # recorded seats, with `labels`
    observed: dict[int, int] = field(default_factory=dict)  # seat -> last decision fed to its history

    def advance(self) -> None:
        """Play until a neural seat needs the network, or the game ends."""
        g = self.game
        while not g.done and self.decisions < MAX_DECISIONS:
            seat = self.seats[g.to_move]
            if isinstance(seat, Scripted):
                g.select(seat.agent(g.obs))
                self.decisions += 1
                continue
            hist = self.histories.get(g.to_move)
            if self.observed.get(g.to_move) != self.decisions:  # once per observation, not per pick
                if hist is not None:
                    hist.observe(g.obs)
                if g.to_move in self.trackers:
                    self.trackers[g.to_move].observe(g.obs)
                self.observed[g.to_move] = self.decisions
            kind, what = _pending(g.obs, self.picks, self.decks[g.to_move], hist)
            if kind == "submit":
                g.select(list(what))
                self.picks = []
                self.decisions += 1
            elif kind == "forced":
                self.picks.append(what)
            else:
                self.enc = what
                return
        self.enc = None

    @property
    def finished(self) -> bool:
        return self.enc is None


@dataclass
class GameSpec:
    seats: tuple[Seat, Seat]
    seed: int | None = None
    decks: tuple[list[int], list[int]] = (DRAGAPULT_DECK, DRAGAPULT_DECK)


@dataclass
class GameResult:
    result: int                     # winning seat, 2 = draw (also for the decision cap)
    trajs: dict[int, Trajectory]    # seat -> recorded trajectory
    decisions: int
    deck_counts: tuple[int, int]    # cards left in each seat's deck at the end


@torch.no_grad()
def play_games(
    specs: list[GameSpec],
    models: dict[Hashable, PolicyNet],
    greedy: bool | Callable[[Hashable], bool] = False,
    generator: torch.Generator | None = None,
    labels: bool = False,
) -> list[GameResult]:
    """Play all games concurrently; every network forward covers all games
    currently waiting on that network. With `labels`, recorded trajectories get
    belief targets (see the module docstring)."""
    is_greedy = greedy if callable(greedy) else (lambda _k: greedy)
    live = []
    for spec in specs:
        lv = _Live(Game(*spec.decks, seed=spec.seed), spec.seats, spec.decks)
        for s, seat in enumerate(spec.seats):
            if isinstance(seat, Neural) and seat.record:
                lv.trajs[s] = Trajectory()
            if isinstance(seat, Neural) and models[seat.key].cfg.events:
                lv.histories[s] = History(models[seat.key].cfg.events)
            if labels and s in lv.trajs:
                lv.trackers[s] = B.HandTracker()
        lv.advance()
        live.append(lv)

    waiting = [lv for lv in live if not lv.finished]
    while waiting:
        groups: dict[Hashable, list[_Live]] = defaultdict(list)
        for lv in waiting:
            groups[lv.seats[lv.game.to_move].key].append(lv)
        for key, group in groups.items():
            encs = [lv.enc for lv in group]
            logits, values, _ = models[key](to_torch(Flat.stack(encs).padded()))
            if is_greedy(key):
                acts = logits.argmax(-1)
            else:
                acts = torch.multinomial(torch.softmax(logits, -1), 1, generator=generator).squeeze(-1)
            logps = torch.log_softmax(logits, -1).gather(1, acts[:, None]).squeeze(-1)
            for lv, enc, a, lp, v in zip(group, encs, acts.tolist(), logps.tolist(), values.tolist()):
                seat = lv.game.to_move
                tr = lv.trajs.get(seat)
                if tr is not None:
                    tr.encs.append(enc)
                    tr.actions.append(a)
                    tr.logps.append(lp)
                    tr.values.append(v)
                    tr.frames.append(lv.decisions)
                    if seat in lv.trackers:
                        tr.known.append(lv.trackers[seat].vector())
                choice = enc.choices[a]
                if choice < 0:  # STOP
                    lv.game.select(lv.picks)
                    lv.picks = []
                    lv.decisions += 1
                else:
                    lv.picks.append(choice)
                lv.advance()
        waiting = [lv for lv in waiting if not lv.finished]

    out = []
    for lv in live:
        result = lv.game.result if lv.game.done else 2
        for s, tr in lv.trajs.items():
            tr.reward = 0.0 if result == 2 else (1.0 if result == s else -1.0)
        if labels and any(tr.encs for tr in lv.trajs.values()):
            _label(lv)
        deck_counts = tuple(p["deckCount"] for p in lv.game.obs["current"]["players"])
        out.append(GameResult(result, lv.trajs, lv.decisions, deck_counts))
        lv.game.close()
    return out


def _label(lv: _Live) -> None:
    frames = lv.game.replay()
    for s, tr in lv.trajs.items():
        if not tr.encs:
            continue
        rows = [frames[k] for k in tr.frames]
        assert all(f["current"]["yourIndex"] == s for f in rows), "replay frames out of step with decisions"
        tr.belief = np.stack([B.labels(f, s) for f in rows])
        tr.belief_prior = np.stack([B.counter_prior(f, s, lv.decks[1 - s]) for f in rows])
        tr.belief_prior_hist = np.stack([B.counter_prior(f, s, lv.decks[1 - s], known=k)
                                         for f, k in zip(rows, tr.known)])


def policy_agent(model: PolicyNet, deck: list[int] = DRAGAPULT_DECK, greedy: bool = True, seed: int | None = None) -> Agent:
    """Kaggle-signature agent around a network (one forward per pick, batch of 1)."""
    gen = torch.Generator().manual_seed(seed or 0)
    history = History(model.cfg.events) if model.cfg.events else None

    @torch.no_grad()
    def act(obs: dict) -> list[int]:
        if obs["select"] is None:
            return deck
        if history is not None:
            history.observe(obs)
        picks: list[int] = []
        while True:
            kind, what = _pending(obs, picks, deck, history)
            if kind == "submit":
                return list(what)
            if kind == "forced":
                picks.append(what)
                continue
            logits, _, _ = model(to_torch(Flat.stack([what]).padded()))
            if greedy:
                a = int(logits.argmax(-1))
            else:
                a = int(torch.multinomial(torch.softmax(logits, -1), 1, generator=gen))
            choice = what.choices[a]
            if choice < 0:
                return picks
            picks.append(choice)

    return act


def trajectories_to_arrays(trajs: list[Trajectory]) -> dict[str, np.ndarray | Flat]:
    """Pack trajectories for the learner: features plus per-step action, logp,
    value, and the episode's reward placed on its last step."""
    trajs = [t for t in trajs if t.encs]
    encs = [e for t in trajs for e in t.encs]
    rewards, dones = [], []
    for t in trajs:
        r = np.zeros(len(t.encs), np.float32)
        r[-1] = t.reward
        d = np.zeros(len(t.encs), bool)
        d[-1] = True
        rewards.append(r)
        dones.append(d)
    cat = lambda xs, dt: np.concatenate(xs).astype(dt) if xs else np.zeros(0, dt)
    labelled = bool(trajs) and all(t.belief is not None for t in trajs)
    return {
        "belief": np.concatenate([t.belief for t in trajs]) if labelled else None,
        "belief_prior": np.concatenate([t.belief_prior for t in trajs]) if labelled else None,
        "belief_prior_hist": np.concatenate([t.belief_prior_hist for t in trajs]) if labelled else None,
        "obs": Flat.stack(encs) if encs else None,
        "actions": cat([t.actions for t in trajs], np.int64),
        "logps": cat([t.logps for t in trajs], np.float32),
        "values": cat([t.values for t in trajs], np.float32),
        "rewards": cat(rewards, np.float32),
        "dones": cat(dones, bool),
    }
