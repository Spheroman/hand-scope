"""Playing games with the network: batched across many games, one pick at a time.

A selection asks for between `minCount` and `maxCount` options. The policy
picks one option per forward pass; once `minCount` picks are in, a STOP choice
is offered as well. Picks with only one legal choice are made without the
network and are not recorded.

With `labels`, each recorded decision also gets belief targets for the belief
head (`rl/belief.py`): after the game, the engine's full-information replay is
read, and the frame of each recorded decision gives the opponent's hidden hand
and prizes at that moment. Each recorded decision also gets the card counter's
estimates of them, from the live observation: without memory, and with the
cards the seat's public log shows going into the opponent's hand
(`belief.HandTracker`).

`SeatView` is everything a network seat remembers between observations: its
event history (when the model reads events) and its hand tracker (for the
counter-input model, arm 4, and for the logged counter estimates). Oracle
models (arm 5) also get the true facts of each decision, from the engine's
full-information state (`Game.zone`, or `Game.current_frame` on the JSON
path); only play_games, which holds the Game, can provide that.

With a source-built engine (`engine.supports_native`), play_games runs every
game natively: no observation JSON is built or parsed for network seats
(`SeatView.observe_game` / `pending_game` read the engine state), labels come
from the live state at each decision instead of the replay, and only scripted
seats get an `obs` dict, built on demand. The JSON path (`observe` / `pending`)
is kept for the shipped library and for callers holding observation dicts.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Hashable
from dataclasses import dataclass, field

import numpy as np
import torch

from hand_scope.agents import Agent
from hand_scope.decks import DECK
from hand_scope.engine import Game, Info, Search
from hand_scope.rl import belief as B
from hand_scope.rl.features import Encoded, Flat, History, encode
from hand_scope.rl.model import PolicyNet, to_torch

# Safety net against a game that never ends; scored as a draw.
MAX_DECISIONS = 3000


def _decide(n: int, min_count: int, max_count: int, picks: list[int]) -> tuple[str, object]:
    if len(picks) >= min(max_count, n):
        return "submit", picks
    if n - len(picks) == 1 and len(picks) < min_count:
        return "forced", next(i for i in range(n) if i not in picks)
    return "choose", None


def _pending(obs: dict, picks: list[int], deck: list[int], history: History | None = None) -> tuple[str, object]:
    """What a neural seat must do next: ("submit", picks) when the selection is
    complete, ("forced", option) for a single legal pick, else ("choose", enc)."""
    sel = obs["select"]
    kind, what = _decide(len(sel["option"]), sel["minCount"], sel["maxCount"], picks)
    return (kind, what) if kind != "choose" else (kind, encode(obs, picks, deck, history))


def pending_native(g: Game, picks: list[int], deck: list[int], history: History | None = None) -> tuple[str, object]:
    """`_pending` for a native Game, without its observation JSON."""
    i = g.info
    kind, what = _decide(i.n_options, i.min_count, i.max_count, picks)
    return (kind, what) if kind != "choose" else (kind, g.encode(picks, deck, history))


def search_pending(search: Search, sid: int, picks: list[int], deck: list[int], info: Info | None = None,
                   history: History | None = None) -> tuple[str, object]:
    """`_pending` for a stored search state (no JSON). `info`: the state's scalars if at hand
    (`search.last` right after `step_id`), else they are read from the engine."""
    i = info if info is not None else search.info(sid)
    kind, what = _decide(i.n_options, i.min_count, i.max_count, picks)
    return (kind, what) if kind != "choose" else (kind, search.encode(sid, picks, deck, history))


class SeatView:
    """Per-seat memory for a network seat: fed once per observation, then used to encode
    each pick of that observation."""

    def __init__(self, model: PolicyNet, tracker: bool = False):
        n = model.history_len
        self.history = History(n) if n else None
        self.counter = model.cfg.belief == "counter"
        self.oracle = model.cfg.belief in ("oracle", "oracle_value")
        self.tracker = B.HandTracker() if (tracker or self.counter) else None

    def observe(self, obs: dict) -> None:
        if self.history is not None:
            self.history.observe(obs)
        if self.tracker is not None:
            self.tracker.observe(obs)

    def pending(
        self,
        obs: dict,
        picks: list[int],
        deck: list[int],
        opp_deck: list[int],
        frame: dict | None = None,
        truth: np.ndarray | None = None,
    ) -> tuple[str, object]:

        kind, what = _pending(obs, picks, deck, self.history)

        if kind == "choose" and self.counter:
            what.belief_input = B.counter_prior(
                obs,
                obs["current"]["yourIndex"],
                opp_deck,
                known=self.tracker.vector(),
            )

        if kind == "choose" and self.oracle:
            if truth is not None:
                what.belief_input = truth.astype(np.float32)

            elif frame is not None:
                what.belief_input = B.labels(
                    frame,
                    obs["current"]["yourIndex"],
                ).astype(np.float32)

        return kind, what

    def priors(self, obs: dict, opp_deck: list[int]) -> tuple[np.ndarray, np.ndarray]:
        """The card counter's estimates for this observation: without and with memory."""
        seat = obs["current"]["yourIndex"]
        return (B.counter_prior(obs, seat, opp_deck),
                B.counter_prior(obs, seat, opp_deck, known=self.tracker.vector()))

    # ---- the same on a native Game (no observation JSON) ----

    def observe_game(self, g: Game) -> None:
        if self.history is None and self.tracker is None:
            return
        raw, num, cat = g.events()
        if self.history is not None:
            self.history.observe_rows(g.info.turn, num, cat)
        if self.tracker is not None:
            self.tracker.observe_raw(g.info.turn, g.info.your_index, raw)

    def pending_game(self, g: Game, picks: list[int], deck: list[int], opp_deck: list[int],
                     truth: np.ndarray | None = None) -> tuple[str, object]:
        """`pending` on a native Game. `truth`: the decision's true belief facts
        (`game_labels`), required for oracle models as `frame` is for `pending`."""
        kind, what = pending_native(g, picks, deck, self.history)
        if kind == "choose" and self.counter:
            what.belief_input = B.game_counter_prior(g, g.to_move, opp_deck, known=self.tracker.vector())
        if kind == "choose" and self.oracle and truth is not None:
            what.belief_input = truth.astype(np.float32)
        return kind, what

    def priors_game(self, g: Game, opp_deck: list[int]) -> tuple[np.ndarray, np.ndarray]:
        seat = g.to_move
        return (B.game_counter_prior(g, seat, opp_deck),
                B.game_counter_prior(g, seat, opp_deck, known=self.tracker.vector()))


def game_labels(g: Game, seat: int) -> np.ndarray:
    """`belief.labels` of the pending decision, read from a native Game's full state."""
    return B.labels_from_ids(g.zone(1 - seat, "hand"), g.zone(1 - seat, "prize"))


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
    priors: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list)  # counter estimates (with `labels`)
    truths: list[np.ndarray] = field(default_factory=list)  # live labels per step (native games with `labels`)
    prizes: list[tuple[int, int]] = field(default_factory=list)  # (own, opponent's) prizes left at each step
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
    views: dict[int, SeatView] = field(default_factory=dict)  # neural seats
    observed: dict[int, int] = field(default_factory=dict)  # seat -> last decision fed to its view
    frame: dict | None = None  # full-information frame of the pending decision (oracle seats, JSON path)
    truth: np.ndarray | None = None  # its true belief facts (oracle seats, native path)

    def advance(self) -> None:
        """Play until a neural seat needs the network, or the game ends."""

        g = self.game

        while not g.done and self.decisions < MAX_DECISIONS:

            seat = self.seats[g.to_move]

            if isinstance(seat, Scripted):
                g.select(seat.agent(g.obs))
                self.decisions += 1
                continue

            view = self.views[g.to_move]

            # Observe once per engine decision.
            if self.observed.get(g.to_move) != self.decisions:

                self.observed[g.to_move] = self.decisions

                # Never reuse another decision's hidden information.
                self.frame = None
                self.truth = None

                if g.native:
                    view.observe_game(g)

                    if view.oracle:
                        self.truth = game_labels(g, g.to_move)

                else:
                    view.observe(g.obs)

                    if view.oracle:

                        # ScenarioGame with live hidden-state access.
                        if getattr(g, "supports_hidden_state", False):
                            self.truth = game_labels(g, g.to_move)

                        # Original full-game JSON path.
                        else:
                            self.frame = g.current_frame()

                            assert (
                                self.frame["current"]["yourIndex"]
                                == g.to_move
                            ), "frame out of step with the game"

            if g.native:
                kind, what = view.pending_game(
                    g,
                    self.picks,
                    self.decks[g.to_move],
                    self.decks[1 - g.to_move],
                    self.truth,
                )

            else:
                kind, what = view.pending(
                    g.obs,
                    self.picks,
                    self.decks[g.to_move],
                    self.decks[1 - g.to_move],
                    frame=self.frame,
                    truth=self.truth,
                )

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
    decks: tuple[list[int], list[int]] = (DECK, DECK)
    scenario_path: str | None = None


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
    native: bool | None = None,
) -> list[GameResult]:
    """Play all games concurrently; every network forward covers all games
    currently waiting on that network. With `labels`, recorded trajectories get
    belief targets (see the module docstring). `native`: run the games without
    observation JSON (default: whenever the engine library supports it)."""
    is_greedy = greedy if callable(greedy) else (lambda _k: greedy)
    live = []
    for spec in specs:
        scenario = None

        if spec.scenario_path is not None:
            if labels:
                raise NotImplementedError(
                    "Scenario training does not support belief labels yet"
                )

            from hand_scope.scenario import (
                ScenarioGame,
                load_data,
            )

            scenario = load_data(spec.scenario_path)

            decks = tuple(scenario["decks"])

            if any(sorted(d) != sorted(DECK) for d in decks):
                raise ValueError(
                    f"Scenario deck mismatch: {spec.scenario_path}"
                )

            game = ScenarioGame(scenario)

            requires_oracle = any(
                isinstance(seat, Neural)
                and models[seat.key].cfg.belief in (
                    "oracle",
                    "oracle_value",
                )
                for seat in spec.seats
            )

            if requires_oracle and not game.supports_hidden_state:
                game.close()

                raise RuntimeError(
                    "Oracle scenario evaluation requires "
                    "native hidden-state access"
            )

        else:
            decks = spec.decks

            game = Game(
                *decks,
                seed=spec.seed,
                native=native,
            )

        lv = _Live(game, spec.seats, decks)

        for s, seat in enumerate(spec.seats):
            if isinstance(seat, Neural):

                if seat.record:
                    lv.trajs[s] = Trajectory()

                lv.views[s] = SeatView(
                    models[seat.key],
                    tracker=labels and seat.record,
                )

                if scenario is not None:
                    for obs in scenario["history"][s]:
                        lv.views[s].observe(obs)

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
                    tr.prizes.append(_prizes_left(lv.game, seat))
                    if labels and lv.game.native:
                        tr.priors.append(lv.views[seat].priors_game(lv.game, lv.decks[1 - seat]))
                        tr.truths.append(game_labels(lv.game, seat))
                    elif labels:
                        tr.priors.append(lv.views[seat].priors(lv.game.obs, lv.decks[1 - seat]))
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
        if lv.game.native:
            deck_counts = tuple(lv.game.info.deck_count)
        else:
            deck_counts = tuple(p["deckCount"] for p in lv.game.obs["current"]["players"])
        out.append(GameResult(result, lv.trajs, lv.decisions, deck_counts))
        lv.game.close()
    return out


def _label(lv: _Live) -> None:
    frames = None if lv.game.native else lv.game.replay()
    for s, tr in lv.trajs.items():
        if not tr.encs:
            continue
        if frames is None:  # read live at each decision: the same facts as its replay frame
            tr.belief = np.stack(tr.truths)
        else:
            rows = [frames[k] for k in tr.frames]
            assert all(f["current"]["yourIndex"] == s for f in rows), "replay frames out of step with decisions"
            tr.belief = np.stack([B.labels(f, s) for f in rows])
        tr.belief_prior = np.stack([p for p, _ in tr.priors])
        tr.belief_prior_hist = np.stack([q for _, q in tr.priors])


def policy_agent(model: PolicyNet, deck: list[int] = DECK, greedy: bool = True, seed: int | None = None) -> Agent:
    """Kaggle-signature agent around a network (one forward per pick, batch of 1)."""
    if model.cfg.belief == "oracle":
        raise ValueError("an oracle model (arm 5a) needs the engine's hidden state; play it with play_games")
    gen = torch.Generator().manual_seed(seed or 0)
    view = SeatView(model)

    @torch.no_grad()
    def act(obs: dict) -> list[int]:
        if obs["select"] is None:
            return deck
        view.observe(obs)
        picks: list[int] = []
        while True:
            kind, what = view.pending(obs, picks, deck, deck)  # the mirror match: same list both sides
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


def _prizes_left(game: Game, seat: int) -> tuple[int, int]:
    """(own, opponent's) prize cards left for `seat`."""
    if game.native:
        pc = game.info.prize_count
        return int(pc[seat]), int(pc[1 - seat])
    players = game.obs["current"]["players"]
    return len(players[seat].get("prize") or []), len(players[1 - seat].get("prize") or [])


def prize_potential(prizes: tuple[int, int]) -> float:
    """Phi for prize shaping: (opponent's prizes left - own prizes left) / 6, so +1 means taking all
    six without giving any up. 0 before the prizes are set out."""
    own, opp = prizes
    return (opp - own) / 6.0


def trajectories_to_arrays(trajs: list[Trajectory]) -> dict[str, np.ndarray | Flat]:
    """Pack trajectories for the learner: features plus per-step action, logp,
    value, and the episode's reward placed on its last step."""
    trajs = [t for t in trajs if t.encs]
    encs = [e for t in trajs for e in t.encs]
    rewards, dones, phi, phi_next = [], [], [], []
    for t in trajs:
        r = np.zeros(len(t.encs), np.float32)
        r[-1] = t.reward
        d = np.zeros(len(t.encs), bool)
        d[-1] = True
        rewards.append(r)
        dones.append(d)
        # Prize potentials per step and at the next step (0 after the last: the terminal potential
        # is 0, which keeps the shaping potential-based, so it can't change the optimal policy).
        p = np.array([prize_potential(x) for x in t.prizes], np.float32) if len(t.prizes) == len(t.encs) \
            else np.zeros(len(t.encs), np.float32)
        phi.append(p)
        phi_next.append(np.append(p[1:], np.float32(0.0)))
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
        "phi": cat(phi, np.float32),
        "phi_next": cat(phi_next, np.float32),
    }
